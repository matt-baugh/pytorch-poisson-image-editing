"""Properties of the Green functions built by `construct_green_function` and `construct_green_function_numpy`."""
import numpy as np
import pytest
import torch

from pietorch import blend, blend_numpy, construct_green_function, construct_green_function_numpy
from pietorch.utils import construct_dirac_laplacian

from helpers import make_blend_inputs

SHAPES = [((24, 24), None), ((3, 24, 24), 0), ((24, 24, 3), -1), ((10, 12, 14), None)]


def build(library, shape, channels_dim, device='cpu'):
    if library == 'numpy':
        return construct_green_function_numpy(shape, channels_dim, requires_pad=True)
    return construct_green_function(shape, channels_dim, requires_pad=True, device=device).cpu().numpy()


def kernel_ffts(shape, channels_dim):
    channels_dim = None if channels_dim is None else channels_dim % len(shape)
    axes = [d for d in range(len(shape)) if d != channels_dim]
    dirac, laplace = construct_dirac_laplacian(np, shape, channels_dim, requires_pad=True)
    return np.fft.fftn(dirac, axes=axes), np.fft.fftn(laplace, axes=axes)


def dc_index(green_function):
    return (0,) * green_function.ndim


LIBRARIES = ['torch', 'numpy', pytest.param('cuda', marks=pytest.mark.gpu)]


def build_for(library, shape, channels_dim):
    if library == 'cuda':
        return build('torch', shape, channels_dim, device='cuda')
    return build(library, shape, channels_dim)


@pytest.mark.parametrize('library', LIBRARIES)
@pytest.mark.parametrize('shape, channels_dim', SHAPES)
def test_green_function_inverts_laplacian_away_from_dc(library, shape, channels_dim):
    """At every frequency except DC, the Green function times the Laplacian kernel gives back the (negated) Dirac."""
    green_function = build_for(library, shape, channels_dim)
    dirac_fft, laplace_fft = kernel_ffts(shape, channels_dim)

    product = green_function * laplace_fft
    away_from_dc = np.ones(green_function.shape, dtype=bool)
    away_from_dc[dc_index(green_function)] = False

    assert np.allclose(product[away_from_dc], -dirac_fft[away_from_dc], atol=1e-5)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
def test_dc_term_does_not_affect_blend(channels_dim):
    """The DC term only shifts the result by a constant, which the integration constant removes."""
    target, source, mask, corner = make_blend_inputs(channels_dim)
    green_function = construct_green_function(source.shape, channels_dim, requires_pad=True)
    zero_dc = green_function.clone()
    zero_dc[dc_index(zero_dc)] = 0

    expected = blend(target, source, mask, corner, False, channels_dim, green_function=green_function)
    result = blend(target, source, mask, corner, False, channels_dim, green_function=zero_dc)

    assert torch.allclose(expected, result, atol=1e-6)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
def test_dc_term_does_not_affect_blend_numpy(channels_dim):
    target, source, mask, corner = (x.numpy() for x in make_blend_inputs(channels_dim))
    green_function = construct_green_function_numpy(source.shape, channels_dim, requires_pad=True)
    zero_dc = green_function.copy()
    zero_dc[dc_index(zero_dc)] = 0

    expected = blend_numpy(target, source, mask, corner, False, channels_dim, green_function=green_function)
    result = blend_numpy(target, source, mask, corner, False, channels_dim, green_function=zero_dc)

    assert np.allclose(expected, result, atol=1e-6)


@pytest.mark.parametrize('library', LIBRARIES)
@pytest.mark.parametrize('shape, channels_dim', SHAPES)
def test_dc_term_is_zero(library, shape, channels_dim):
    """The Laplacian kernel is 0 at DC, so its inverse is undefined there. It used to be -1 / 1e-8 = -1e8."""
    green_function = build_for(library, shape, channels_dim)

    assert green_function[dc_index(green_function)] == 0
    assert np.abs(green_function).max() < 1e3
