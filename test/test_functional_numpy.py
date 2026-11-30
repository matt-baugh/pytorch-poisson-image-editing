import numpy as np
import pytest

from pietorch import blend_numpy, construct_green_function_numpy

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
