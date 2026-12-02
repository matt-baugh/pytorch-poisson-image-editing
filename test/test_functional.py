import numpy as np
import pytest
import torch

from pietorch import blend, blend_wide, construct_green_function

from helpers import make_blend_inputs


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
@pytest.mark.parametrize('mix_gradients', [False, True])
def test_precomputed_green_function_matches_default(channels_dim, mix_gradients):
    """Passing a precomputed Green function must give the same result as letting `blend` build one.

    Regression test: a truthiness check on the `green_function` tensor made every call that passed one raise.
    """
    target, source, mask, corner = make_blend_inputs(channels_dim)
    green_function = construct_green_function(source.shape, channels_dim, requires_pad=True)

    default_res = blend(target, source, mask.clone(), corner, mix_gradients, channels_dim)
    precomputed_res = blend(target, source, mask.clone(), corner, mix_gradients, channels_dim,
                            green_function=green_function)

    assert torch.allclose(default_res, precomputed_res)


# The 'meta' device lets us exercise the device checks without needing a GPU.
@pytest.mark.parametrize('argument', ['source', 'mask', 'green_function'])
def test_mismatched_device_raises(argument):
    target, source, mask, corner = make_blend_inputs(None)
    kwargs = {'source': source, 'mask': mask,
              'green_function': construct_green_function(source.shape, None, requires_pad=True)}
    kwargs[argument] = kwargs[argument].to('meta')

    with pytest.raises(ValueError, match=argument):
        blend(target, kwargs['source'], kwargs['mask'], corner, False, green_function=kwargs['green_function'])


@pytest.mark.parametrize('corner_type', [list, tuple, np.array])
def test_corner_coord_types(corner_type):
    """`corner_coord` is an index, so any sequence of ints should work, not just a CPU tensor."""
    target, source, mask, corner = make_blend_inputs(0)

    expected = blend(target, source, mask.clone(), corner, False, channels_dim=0)
    result = blend(target, source, mask.clone(), corner_type(corner.tolist()), False, channels_dim=0)

    assert torch.equal(expected, result)


@pytest.mark.gpu
def test_blend_gpu_corner_on_gpu():
    """Regression test: `corner_coord.numpy()` raised a TypeError for CUDA tensors."""
    target, source, mask, corner = make_blend_inputs(0)
    cpu_res = blend(target, source, mask.clone(), corner, False, channels_dim=0)

    gpu_res = blend(target.cuda(), source.cuda(), mask.cuda(), corner.cuda(), False, channels_dim=0)

    assert gpu_res.is_cuda
    assert torch.allclose(cpu_res, gpu_res.cpu(), atol=1e-5)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
@pytest.mark.parametrize('mix_gradients', [False, True])
def test_blend_wide_full_size_source_matches_blend(channels_dim, mix_gradients):
    """With a source covering the whole target, `blend_wide` should reduce to a plain `blend` call."""
    target, _, _, _ = make_blend_inputs(channels_dim)
    spatial_shape = target.shape if channels_dim is None else tuple(
        s for d, s in enumerate(target.shape) if d != channels_dim % target.dim())
    source = torch.flip(target, dims=[-1])
    mask = torch.zeros(spatial_shape)
    mask[16:48, 16:48] = 1
    corner = [0, 0]

    expected = blend(target, source, mask.clone(), corner, mix_gradients, channels_dim)
    result = blend_wide(target, source, mask.clone(), corner, mix_gradients, channels_dim)

    assert torch.equal(expected, result)


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
def test_blend_wide_output_matches_target(channels_dim):
    target, source, mask, corner = make_blend_inputs(channels_dim)

    result = blend_wide(target, source, mask.clone(), corner, False, channels_dim)

    assert result.shape == target.shape
    assert result.dtype == target.dtype
    assert result.device == target.device
    assert torch.isfinite(result).all()


@pytest.mark.parametrize('corner_type', [list, tuple, np.array])
def test_blend_wide_corner_coord_types(corner_type):
    target, source, mask, corner = make_blend_inputs(0)

    expected = blend_wide(target, source, mask.clone(), corner, False, channels_dim=0)
    result = blend_wide(target, source, mask.clone(), corner_type(corner.tolist()), False, channels_dim=0)

    assert torch.equal(expected, result)


@pytest.mark.gpu
@pytest.mark.parametrize('channels_dim', [None, 0])
def test_blend_wide_gpu_matches_cpu(channels_dim):
    """Regression test: `blend_wide` built its padded mask on the CPU, so GPU inputs raised a ValueError."""
    target, source, mask, corner = make_blend_inputs(channels_dim)
    cpu_res = blend_wide(target, source, mask.clone(), corner, False, channels_dim)

    gpu_res = blend_wide(target.cuda(), source.cuda(), mask.cuda(), corner, False, channels_dim)

    assert gpu_res.is_cuda
    # Looser than the `blend` GPU test: the Green function is built in float32, and its low-frequency terms amplify
    # FFT rounding error, which is larger with cuFFT on this bigger (72x72) grid. Observed CPU/GPU gap is ~3e-5.
    assert torch.allclose(cpu_res, gpu_res.cpu(), atol=1e-4)


@pytest.mark.parametrize('channels_dim', [-1, -3])
def test_construct_green_function_negative_channels_dim(channels_dim):
    """Regression test: a negative `channels_dim` was not normalised, so every dimension was treated as spatial."""
    shape = (3, 24, 24) if channels_dim == -3 else (24, 24, 3)
    expected = construct_green_function(shape, channels_dim % len(shape), requires_pad=True)

    result = construct_green_function(shape, channels_dim, requires_pad=True)

    assert torch.equal(expected, result)
