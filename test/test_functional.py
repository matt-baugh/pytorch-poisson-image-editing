import numpy as np
import pytest
import torch

from pietorch import blend, construct_green_function

from helpers import make_blend_inputs


@pytest.mark.parametrize('channels_dim', [None, 0, -1])
@pytest.mark.parametrize('mix_gradients', [False, True])
def test_precomputed_green_function_matches_default(channels_dim, mix_gradients):
    """Passing a precomputed Green function must give the same result as letting `blend` build one.

    Regression test: a truthiness check on the `green_function` tensor made every call that passed one raise.
    """
    target, source, mask, corner = make_blend_inputs(channels_dim)
    norm_channels_dim = None if channels_dim is None else channels_dim % source.dim()
    green_function = construct_green_function(source.shape, norm_channels_dim, requires_pad=True)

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
