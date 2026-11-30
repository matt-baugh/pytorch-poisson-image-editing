import numpy as np
import pytest

from pietorch import blend, blend_numpy, blend_wide, blend_wide_numpy, construct_green_function_numpy

from helpers import make_blend_inputs


def make_blend_inputs_numpy(channels_dim):
    return tuple(x.numpy() for x in make_blend_inputs(channels_dim))


@pytest.mark.parametrize('channels_dim', [None, 0, 2, -1])
@pytest.mark.parametrize('mix_gradients', [False, True])
def test_precomputed_green_function_matches_default_numpy(channels_dim, mix_gradients):
    target, source, mask, corner = make_blend_inputs_numpy(channels_dim)
    green_function = construct_green_function_numpy(source.shape, channels_dim, requires_pad=True)

    default_res = blend_numpy(target, source, mask.copy(), corner, mix_gradients, channels_dim)
    precomputed_res = blend_numpy(target, source, mask.copy(), corner, mix_gradients, channels_dim,
                                  green_function=green_function)

    assert np.allclose(default_res, precomputed_res)


@pytest.mark.parametrize('channels_dim', [-1, -3])
def test_construct_green_function_numpy_negative_channels_dim(channels_dim):
    """Regression test: a negative `channels_dim` was not normalised, so every dimension was treated as spatial."""
    shape = (3, 24, 24) if channels_dim == -3 else (24, 24, 3)
    expected = construct_green_function_numpy(shape, channels_dim % len(shape), requires_pad=True)

    result = construct_green_function_numpy(shape, channels_dim, requires_pad=True)

    assert result.shape == expected.shape
    assert np.array_equal(expected, result)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
@pytest.mark.parametrize('mix_gradients', [False, True])
def test_blend_numpy_matches_torch_blend(channels_dim, mix_gradients):
    """The NumPy and PyTorch implementations should agree (up to float32 Green-function precision)."""
    target, source, mask, corner = make_blend_inputs(channels_dim)

    torch_res = blend(target, source, mask.clone(), corner, mix_gradients, channels_dim).numpy()
    numpy_res = blend_numpy(target.numpy(), source.numpy(), mask.numpy().copy(), corner.numpy(), mix_gradients,
                            channels_dim)

    assert np.allclose(torch_res, numpy_res, atol=1e-5)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
@pytest.mark.parametrize('mix_gradients', [False, True])
def test_blend_wide_numpy_full_size_source_matches_blend_numpy(channels_dim, mix_gradients):
    """With a source covering the whole target, `blend_wide_numpy` should reduce to a plain `blend_numpy` call.

    Regression test: `blend_wide_numpy` unpacked `range(...)` into two names, so every call raised a TypeError.
    """
    target, _, _, _ = make_blend_inputs_numpy(channels_dim)
    spatial_shape = target.shape if channels_dim is None else tuple(
        s for d, s in enumerate(target.shape) if d != channels_dim % target.ndim)
    source = np.flip(target, axis=-1).copy()
    mask = np.zeros(spatial_shape)
    mask[16:48, 16:48] = 1
    corner = [0, 0]

    expected = blend_numpy(target, source, mask.copy(), corner, mix_gradients, channels_dim)
    result = blend_wide_numpy(target, source, mask.copy(), corner, mix_gradients, channels_dim)

    assert np.array_equal(expected, result)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
def test_blend_wide_numpy_matches_torch_blend_wide(channels_dim):
    target, source, mask, corner = make_blend_inputs(channels_dim)

    torch_res = blend_wide(target, source, mask.clone(), corner, False, channels_dim).numpy()
    numpy_res = blend_wide_numpy(target.numpy(), source.numpy(), mask.numpy().copy(), corner.numpy(), False,
                                 channels_dim)

    assert numpy_res.shape == target.shape
    assert numpy_res.dtype == target.numpy().dtype
    assert np.allclose(torch_res, numpy_res, atol=1e-5)
