"""How the blend functions handle the dtypes of their inputs, across all six implementations."""
import numpy as np
import pytest
import torch

from pietorch import blend, blend_wide, blend_dst, blend_numpy, blend_wide_numpy, blend_dst_numpy

from helpers import make_blend_inputs

TORCH_FUNCTIONS = [blend, blend_wide, blend_dst]
NUMPY_FUNCTIONS = [blend_numpy, blend_wide_numpy, blend_dst_numpy]
ALL_FUNCTIONS = TORCH_FUNCTIONS + NUMPY_FUNCTIONS
FUNCTION_IDS = lambda f: f.__name__

TORCH_DTYPES = {np.float32: torch.float32, np.float64: torch.float64, np.uint8: torch.uint8, np.int64: torch.int64,
                bool: torch.bool}


def numpy_inputs(scale=1.0, offset=0.0):
    """Inputs as NumPy float64 arrays, with the images mapped to `value * scale + offset`."""
    target, source, mask, corner = make_blend_inputs(0)
    return (target.double().numpy() * scale + offset, (source.double().numpy() + 0.5) * scale + offset,
            mask.double().numpy(), corner.tolist())


def call(blend_fn, target, source, mask, corner, device='cpu'):
    """Call `blend_fn` with NumPy inputs, converted to tensors (keeping their dtype) for the torch functions."""
    if blend_fn in TORCH_FUNCTIONS:
        target, source, mask = (torch.from_numpy(np.ascontiguousarray(x)).to(device) for x in (target, source, mask))
        return blend_fn(target, source, mask, corner, False, 0).cpu().numpy()
    return blend_fn(target, source, mask, np.array(corner), False, 0)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=FUNCTION_IDS)
@pytest.mark.parametrize('target_dtype, source_dtype', [(np.float32, np.float32), (np.float64, np.float64),
                                                        (np.float64, np.float32), (np.float32, np.float64)])
def test_float_result_has_target_dtype(blend_fn, target_dtype, source_dtype):
    target, source, mask, corner = numpy_inputs()

    result = call(blend_fn, target.astype(target_dtype), source.astype(source_dtype), mask.astype(np.float32), corner)

    assert result.dtype == target_dtype


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=FUNCTION_IDS)
@pytest.mark.parametrize('mask_dtype', [np.uint8, np.float64, bool])
def test_mask_dtype_does_not_change_result(blend_fn, mask_dtype):
    """A 0/1 mask should give the same result whatever its dtype. Regression test: a bool mask crashed `blend`."""
    target, source, mask, corner = (x.astype(np.float32) if isinstance(x, np.ndarray) else x for x in numpy_inputs())
    expected = call(blend_fn, target, source, mask, corner)

    result = call(blend_fn, target, source, mask.astype(mask_dtype), corner)

    assert np.allclose(expected, result, atol=1e-6)


def check_integer_result(blend_fn, dtype, scale, offset, device='cpu', float_error=1e-3):
    """Integer images should be blended in floating point, then rounded and clipped to the dtype's range."""
    target, source, mask, corner = numpy_inputs(scale, offset)
    target, source = np.round(target).astype(dtype), np.round(source).astype(dtype)
    exact = call(blend_fn, target.astype(np.float64), source.astype(np.float64), mask, corner)
    info = np.iinfo(dtype)
    assert exact.min() < info.min or exact.max() > info.max or dtype != np.uint8, 'inputs should need clipping'

    result = call(blend_fn, target, source, mask, corner, device)

    assert result.dtype == dtype
    # Within 0.5 of the exact value means it was rounded, not truncated; `float_error` allows for float32 error.
    assert np.abs(result - np.clip(exact, info.min, info.max)).max() <= 0.5 + float_error


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=FUNCTION_IDS)
def test_uint8_images(blend_fn):
    """Regression test: `blend` raised, and the NumPy functions wrapped out-of-range values (so -1 became 255)."""
    check_integer_result(blend_fn, np.uint8, 255, 0)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=FUNCTION_IDS)
def test_int64_images(blend_fn):
    """Regression test: integer results were truncated rather than rounded."""
    check_integer_result(blend_fn, np.int64, 1000, -500)


@pytest.mark.gpu
@pytest.mark.parametrize('blend_fn', TORCH_FUNCTIONS, ids=FUNCTION_IDS)
def test_uint8_images_gpu(blend_fn):
    # Same allowance as `test_blend_wide_gpu_matches_cpu` (1e-4 on a 0-1 scale), as the float32 Green function's
    # error is larger with cuFFT.
    check_integer_result(blend_fn, np.uint8, 255, 0, device='cuda', float_error=255 * 1e-4)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=FUNCTION_IDS)
@pytest.mark.parametrize('corner_type', [float, np.float64, np.int32])
def test_integral_corner_of_any_numeric_type(blend_fn, corner_type):
    """Regression test: a float corner such as `[20.0, 20.0]` crashed the NumPy functions."""
    target, source, mask, corner = (x.astype(np.float32) if isinstance(x, np.ndarray) else x for x in numpy_inputs())
    expected = call(blend_fn, target, source, mask, corner)

    result = call(blend_fn, target, source, mask, [corner_type(c) for c in corner])

    assert np.array_equal(expected, result)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=FUNCTION_IDS)
def test_fractional_corner_raises(blend_fn):
    """A corner such as `[20.5, 20]` is ambiguous. `blend` used to truncate it, and the NumPy functions crashed."""
    target, source, mask, corner = (x.astype(np.float32) if isinstance(x, np.ndarray) else x for x in numpy_inputs())

    with pytest.raises(ValueError, match='corner_coord'):
        call(blend_fn, target, source, mask, [20.5, 20])
