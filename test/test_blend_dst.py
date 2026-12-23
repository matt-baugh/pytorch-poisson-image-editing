"""`blend_dst`, the torch version of `blend_dst_numpy`: agreement with it, and what only the torch version can do (keep
the input's dtype and device, and pass gradients back).

Checks shared with the other blend functions (input validation, dtypes, masks, known answers, orientation, the sparse
reference) are in their own files.
"""
import numpy as np
import pytest
import scipy.fft
import torch

from pietorch import blend_dst, blend_dst_numpy
from pietorch.functional import _dst1

from helpers import make_blend_inputs


def numpy_result(target, source, mask, corner, mix_gradients, channels_dim):
    return blend_dst_numpy(target.cpu().numpy(), source.cpu().numpy(), mask.cpu().numpy(), corner.cpu().numpy(),
                           mix_gradients, channels_dim)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
@pytest.mark.parametrize('mix_gradients', [False, True], ids=['source', 'mixed'])
def test_matches_blend_dst_numpy(channels_dim, mix_gradients):
    target, source, mask, corner = (x.double() for x in make_blend_inputs(channels_dim))

    result = blend_dst(target, source, mask, corner, mix_gradients, channels_dim)

    expected = numpy_result(target, source, mask, corner, mix_gradients, channels_dim)
    assert np.abs(result.numpy() - expected).max() < 1e-10


def test_float32_stays_float32():
    """Computes in the input's dtype, so float32 inputs don't cost float64's memory."""
    target, source, mask, corner = make_blend_inputs(0)

    result = blend_dst(target, source, mask, corner, False, 0)

    assert result.dtype == torch.float32
    expected = numpy_result(target.double(), source.double(), mask.double(), corner, False, 0)
    assert np.abs(result.numpy() - expected).max() < 1e-5


@pytest.mark.parametrize('argument', ['source', 'mask'])
def test_mismatched_device_raises(argument):
    """The 'meta' device lets us check this without a GPU."""
    target, source, mask, corner = make_blend_inputs(None)
    kwargs = {'source': source, 'mask': mask}
    kwargs[argument] = kwargs[argument].to('meta')

    with pytest.raises(ValueError, match=argument):
        blend_dst(target, kwargs['source'], kwargs['mask'], corner, False)


@pytest.mark.gpu
@pytest.mark.parametrize('channels_dim', [None, 0])
@pytest.mark.parametrize('mix_gradients', [False, True], ids=['source', 'mixed'])
def test_gpu_matches_cpu(channels_dim, mix_gradients):
    target, source, mask, corner = (x.double() for x in make_blend_inputs(channels_dim))
    expected = blend_dst(target, source, mask, corner, mix_gradients, channels_dim)

    result = blend_dst(target.cuda(), source.cuda(), mask.cuda(), corner.cuda(), mix_gradients, channels_dim)

    assert result.device.type == 'cuda'
    assert (result.cpu() - expected).abs().max() < 1e-10


def test_gradients_match_finite_differences():
    """The result is a linear function of the target and source (with mix_gradients=False), so torch's gradcheck
    should agree exactly, up to float64 rounding."""
    generator = torch.Generator().manual_seed(0)
    target = torch.rand(10, 11, dtype=torch.float64, generator=generator, requires_grad=True)
    source = torch.rand(7, 8, dtype=torch.float64, generator=generator, requires_grad=True)
    mask = (torch.rand(7, 8, generator=generator) > 0.4).double()

    assert torch.autograd.gradcheck(lambda t, s: blend_dst(t, s, mask, [2, 1], False), (target, source))


@pytest.mark.parametrize('length', [1, 2, 3, 4, 5, 8, 17, 64, 99])
@pytest.mark.parametrize('dim', [0, 1, 2])
def test_dst1_matches_scipy(length, dim):
    """The DST-I helper against SciPy, for odd and even lengths (its output interleaves two halves) and each dim."""
    shape = [3, 4, 5]
    shape[dim] = length
    x = np.random.default_rng(length).uniform(-1, 1, size=shape)

    result = _dst1(torch.from_numpy(x), dim).numpy()

    expected = scipy.fft.dst(x, type=1, axis=dim)
    assert np.abs(result - expected).max() < 1e-12 * max(1, length)
