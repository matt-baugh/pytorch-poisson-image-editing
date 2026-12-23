"""Known answers from the discrete Poisson equation (eq. 7 of Perez et al. 2003), across all six implementations."""
import numpy as np
import pytest
import torch

from pietorch import blend, blend_wide, blend_dst, blend_numpy, blend_wide_numpy, blend_dst_numpy

from helpers import make_blend_inputs

TORCH_FUNCTIONS = [blend, blend_wide, blend_dst]
NUMPY_FUNCTIONS = [blend_numpy, blend_wide_numpy, blend_dst_numpy]
ALL_FUNCTIONS = TORCH_FUNCTIONS + NUMPY_FUNCTIONS


def inputs(channels_dim):
    """A float64 target, its own 24x24 patch at the corner as the source, and a full mask."""
    target, _, _, corner = (x.double() for x in make_blend_inputs(channels_dim))
    spatial = [slice(20, 44), slice(20, 44)]
    if channels_dim is not None:
        spatial.insert(channels_dim, slice(None))
    return target, target[tuple(spatial)], torch.ones(24, 24, dtype=torch.float64), corner


def call(blend_fn, target, source, mask, corner, mix_gradients, channels_dim):
    if blend_fn in NUMPY_FUNCTIONS:
        target, source, mask, corner = target.numpy(), source.numpy(), mask.numpy(), corner.numpy()
    return np.asarray(blend_fn(target, source, mask, corner, mix_gradients, channels_dim))


@pytest.mark.parametrize('blend_fn', [blend_dst, blend_dst_numpy], ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0])
@pytest.mark.parametrize('mix_gradients', [False, True], ids=['source', 'mixed'])
def test_adding_a_ramp_to_the_source_changes_nothing(blend_fn, channels_dim, mix_gradients):
    """A ramp has a constant gradient, so it adds nothing to the guidance field's divergence inside the mask. With a
    full mask and the border fixed to the target, the result is then the target.

    Only the DST implementations fix the border. The FFT implementations solve for it too, so the ramp's gradient
    changes the result there, and they are not expected to pass.

    Regression test: pairs of pixels crossing the mask's top and left edges used the target's gradient, while those
    crossing the bottom and right edges used the source's, so the ramp showed up along the top and left edges.
    """
    target, patch, mask, corner = inputs(channels_dim)
    yy, xx = torch.meshgrid(torch.arange(24.0), torch.arange(24.0), indexing='ij')
    ramp = (0.01 * yy + 0.02 * xx).double()
    if channels_dim is not None:
        ramp = ramp.unsqueeze(channels_dim)

    # With mixed gradients, the source's gradients are the stronger ones (the ramp outweighs the target's).
    result = call(blend_fn, target, patch + 3 * ramp if mix_gradients else patch + ramp, mask, corner, mix_gradients,
                  channels_dim)

    assert np.abs(result - target.numpy()).max() < 1e-4


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0])
def test_empty_mask_gives_target(blend_fn, channels_dim):
    """Regression test: the FFT implementations computed the Laplacian from two central differences, which the Green
    function does not invert exactly, so they blurred the target."""
    target, patch, mask, corner = inputs(channels_dim)

    result = call(blend_fn, target, -patch, torch.zeros_like(mask), corner, False, channels_dim)

    assert np.abs(result - target.numpy()).max() < 1e-4
