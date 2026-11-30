"""Known answers for `blend_dst_numpy`, from the discrete Poisson equation (eq. 7 of Perez et al. 2003)."""
import numpy as np
import pytest

from pietorch import blend_dst_numpy

from helpers import make_blend_inputs


def inputs(channels_dim):
    target, _, _, corner = (x.double().numpy() for x in make_blend_inputs(channels_dim))
    spatial = [slice(20, 44), slice(20, 44)]
    if channels_dim is not None:
        spatial.insert(channels_dim, slice(None))
    return target, target[tuple(spatial)], np.ones((24, 24)), corner


@pytest.mark.parametrize('channels_dim', [None, 0])
@pytest.mark.parametrize('mix_gradients', [False, True], ids=['source', 'mixed'])
def test_adding_a_ramp_to_the_source_changes_nothing(channels_dim, mix_gradients):
    """A ramp has a constant gradient, so it adds nothing to the guidance field's divergence. With a full mask the
    result is then the target, up to every edge of the mask.

    Regression test: pairs of pixels crossing the mask's top and left edges used the target's gradient, while those
    crossing the bottom and right edges used the source's, so the ramp showed up along the top and left edges.
    """
    target, patch, mask, corner = inputs(channels_dim)
    yy, xx = np.meshgrid(np.arange(24), np.arange(24), indexing='ij')
    ramp = 0.01 * yy + 0.02 * xx
    if channels_dim is not None:
        ramp = np.expand_dims(ramp, channels_dim)

    # With mixed gradients, the source's gradients are the stronger ones (the ramp outweighs the target's).
    result = blend_dst_numpy(target, patch + 3 * ramp if mix_gradients else patch + ramp, mask, corner,
                             mix_gradients, channels_dim)

    assert np.abs(result - target).max() < 1e-9


@pytest.mark.parametrize('channels_dim', [None, 0])
def test_empty_mask_gives_target(channels_dim):
    target, patch, mask, corner = inputs(channels_dim)

    result = blend_dst_numpy(target, -patch, np.zeros_like(mask), corner, False, channels_dim)

    assert np.abs(result - target).max() < 1e-9
