"""Blending should not depend on which way round the images are, across all six implementations.

Flipping the target, source and mask along a spatial dimension (and moving the corner to match), then flipping the
result back, should give the same result as blending the originals.

The FFT implementations (`blend`, `blend_numpy` and their wide versions) take the integration constant from one corner
of the padded image, so flipping shifts their result by a small constant (about 1e-4 here, different for each
channel). These tests ignore that constant, and check that the result is otherwise unchanged.
"""
import numpy as np
import pytest

from pietorch import blend, blend_wide, blend_dst, blend_numpy, blend_wide_numpy, blend_dst_numpy

from helpers import make_blend_inputs

TORCH_FUNCTIONS = [blend, blend_wide, blend_dst]
NUMPY_FUNCTIONS = [blend_numpy, blend_wide_numpy, blend_dst_numpy]
ALL_FUNCTIONS = TORCH_FUNCTIONS + NUMPY_FUNCTIONS


def flip(x, dims):
    return x.flip(dims) if hasattr(x, 'flip') else np.flip(x, dims).copy()


def blend_flipped(blend_fn, flip_spatial_dims, channels_dim, mix_gradients):
    """Blend the inputs flipped along `flip_spatial_dims` (indices into the spatial dimensions), then flip back.

    Uses float64, so float error doesn't hide small differences.
    """
    target, source, mask, corner = (x.double() for x in make_blend_inputs(channels_dim))
    if blend_fn in NUMPY_FUNCTIONS:
        target, source, mask, corner = target.numpy(), source.numpy(), mask.numpy(), corner.numpy()
    spatial_dims = [d for d in range(target.ndim) if d != channels_dim]
    image_dims = [spatial_dims[i] for i in flip_spatial_dims]

    corner = [target.shape[d] - c - source.shape[d] if i in flip_spatial_dims else c
              for i, (d, c) in enumerate(zip(spatial_dims, corner.tolist()))]
    result = blend_fn(flip(target, image_dims), flip(source, image_dims), flip(mask, list(flip_spatial_dims)),
                      corner, mix_gradients, channels_dim)
    return np.asarray(flip(result, image_dims))


def blended_region(blend_fn, shape, channels_dim):
    """Where `blend_fn` changes the target: inside the source's 1px border, or the whole target's for `*_wide`."""
    if blend_fn in (blend_wide, blend_wide_numpy):
        region = [slice(1, -1), slice(1, -1)]
    else:
        region = [slice(21, 43), slice(21, 43)]
    if channels_dim is not None:
        region.insert(channels_dim, slice(None))
    inside = np.zeros(shape, dtype=bool)
    inside[tuple(region)] = True
    return inside


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('flip_spatial_dims', [(0,), (1,), (0, 1)], ids=['flip_0', 'flip_1', 'flip_both'])
@pytest.mark.parametrize('channels_dim', [None, 0])
@pytest.mark.parametrize('mix_gradients', [False, True], ids=['source', 'mixed'])
def test_flipping_inputs_flips_result(blend_fn, flip_spatial_dims, channels_dim, mix_gradients):
    expected = blend_flipped(blend_fn, (), channels_dim, mix_gradients)

    result = blend_flipped(blend_fn, flip_spatial_dims, channels_dim, mix_gradients)

    inside = blended_region(blend_fn, expected.shape, channels_dim)
    assert np.array_equal(expected[~inside], result[~inside])
    difference = np.where(inside, expected - result, np.nan)
    spatial_dims = tuple(d for d in range(expected.ndim) if d != channels_dim)
    offset = np.nanmean(difference, axis=spatial_dims, keepdims=True)
    # 1e-5 allows for the float32 Green function in the torch versions.
    assert np.nanmax(np.abs(difference - offset)) < 1e-5
