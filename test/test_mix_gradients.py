"""How `mix_gradients=True` chooses between source and target gradients, across all six implementations.

The rule follows eq. 13 of Perez et al. 2003, "Poisson Image Editing": for each pair of neighbouring pixels, the target
gradient is used if it is strictly stronger than the source gradient, and the source gradient otherwise.
"""
import numpy as np
import pytest
import torch

from pietorch import blend, blend_wide, blend_dst, blend_numpy, blend_wide_numpy, blend_dst_numpy

from helpers import make_blend_inputs

TORCH_FUNCTIONS = [blend, blend_wide, blend_dst]
NUMPY_FUNCTIONS = [blend_numpy, blend_wide_numpy, blend_dst_numpy]
ALL_FUNCTIONS = TORCH_FUNCTIONS + NUMPY_FUNCTIONS


def blend_with_source(blend_fn, make_source, mix_gradients, channels_dim):
    """Blend a source built from the target's own patch, so the two have related gradients everywhere."""
    target, _, mask, corner = make_blend_inputs(channels_dim)
    spatial = [slice(20, 44), slice(20, 44)]
    if channels_dim is not None:
        spatial.insert(channels_dim % target.dim(), slice(None))
    source = make_source(target[tuple(spatial)])
    if blend_fn in NUMPY_FUNCTIONS:
        target, source, mask, corner = target.numpy(), source.numpy(), mask.numpy(), corner.numpy()
    return blend_fn(target, source, mask, corner, mix_gradients, channels_dim)


def assert_close(a, b):
    assert np.allclose(np.asarray(a), np.asarray(b), atol=1e-6)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0])
def test_stronger_source_gradients_are_used(blend_fn, channels_dim):
    """A source with 3x the target's gradients wins everywhere, so mixing changes nothing."""
    unmixed = blend_with_source(blend_fn, lambda patch: 3 * patch, False, channels_dim)
    mixed = blend_with_source(blend_fn, lambda patch: 3 * patch, True, channels_dim)

    assert_close(unmixed, mixed)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0])
def test_stronger_target_gradients_are_used(blend_fn, channels_dim):
    """A source with 1/3 of the target's gradients loses everywhere, so mixing gives back the target."""
    target_gradients = blend_with_source(blend_fn, lambda patch: patch, False, channels_dim)
    mixed = blend_with_source(blend_fn, lambda patch: patch / 3, True, channels_dim)

    assert_close(target_gradients, mixed)


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0])
def test_tied_gradients_use_source(blend_fn, channels_dim):
    """A negated source has gradients of equal strength everywhere. Eq. 13 then uses the source's.

    Regression test: ties used to go to the target, which gave back the target unchanged.
    """
    unmixed = blend_with_source(blend_fn, lambda patch: -patch, False, channels_dim)
    mixed = blend_with_source(blend_fn, lambda patch: -patch, True, channels_dim)

    assert_close(unmixed, mixed)
