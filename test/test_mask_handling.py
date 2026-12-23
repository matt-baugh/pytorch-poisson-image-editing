"""How the blend functions treat the `mask` argument, checked across all six implementations."""
import numpy as np
import pytest
import torch

from pietorch import blend, blend_wide, blend_dst, blend_numpy, blend_wide_numpy, blend_dst_numpy

from helpers import make_blend_inputs

TORCH_FUNCTIONS = [blend, blend_wide, blend_dst]
NUMPY_FUNCTIONS = [blend_numpy, blend_wide_numpy, blend_dst_numpy]
ALL_FUNCTIONS = TORCH_FUNCTIONS + NUMPY_FUNCTIONS


def inputs_for(blend_fn, channels_dim):
    target, source, mask, corner = make_blend_inputs(channels_dim)
    if blend_fn in NUMPY_FUNCTIONS:
        return target.numpy(), source.numpy(), mask.numpy(), corner.numpy()
    return target, source, mask, corner


def copy_of(array):
    return array.clone() if isinstance(array, torch.Tensor) else array.copy()


def assert_same(a, b):
    if isinstance(a, torch.Tensor):
        assert torch.equal(a, b)
    else:
        assert np.array_equal(a, b)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0, -1])
def test_mask_border_is_ignored(blend_fn, channels_dim):
    """The mask's outermost border is always treated as 0, so setting it to 1 must not change the result."""
    target, source, mask, corner = inputs_for(blend_fn, channels_dim)
    mask[:] = 0
    mask[2:-2, 2:-2] = 1
    border_set = copy_of(mask)
    border_set[[0, -1], :] = 1
    border_set[:, [0, -1]] = 1

    expected = blend_fn(target, source, copy_of(mask), corner, False, channels_dim)
    result = blend_fn(target, source, copy_of(border_set), corner, False, channels_dim)

    assert_same(expected, result)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0, -1])
def test_mask_is_not_modified(blend_fn, channels_dim):
    """Regression test: the edge-zeroing step wrote into the caller's mask, setting its border to 0."""
    target, source, mask, corner = inputs_for(blend_fn, channels_dim)
    mask[:] = 1
    original = copy_of(mask)

    blend_fn(target, source, mask, corner, False, channels_dim)

    assert_same(mask, original)


@pytest.mark.parametrize('blend_fn', TORCH_FUNCTIONS, ids=lambda f: f.__name__)
def test_mask_requiring_grad_is_accepted(blend_fn):
    """Regression test: writing into a mask that requires grad raised an in-place leaf-variable RuntimeError."""
    target, source, mask, corner = make_blend_inputs(None)
    mask = mask.clone().requires_grad_()

    blend_fn(target, source, mask, corner, False).sum().backward()

    assert mask.grad is not None
    assert mask.grad.abs().sum() > 0
