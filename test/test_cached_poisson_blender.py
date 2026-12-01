from typing import Tuple

import pytest
import numpy as np
import torch
from torch import Tensor

import pietorch.cached_poisson_blender
import pietorch.functional
from pietorch import blend, CachedPoissonBlender

from helpers import make_blend_inputs


@pytest.fixture
def setup_blend_objects() -> Tuple[Tensor, Tensor, Tensor, Tensor]:
    """A large target, with a ring-shaped source of radius 50 in the centre of a 500x500 patch."""
    target = torch.ones(1000, 1000)

    yy, xx = np.mgrid[-250:250, -250:250]
    distance = np.sqrt(yy ** 2 + xx ** 2)
    inside = distance <= 50
    source = torch.from_numpy(np.where(inside, np.sin(distance * np.pi / 5) / 4, 0)).float()
    mask = torch.from_numpy(inside).float()

    corner = torch.tensor([250, 250])
    return target, source, mask, corner


def test_cache_results_same(setup_blend_objects):

    func_res = blend(*setup_blend_objects, True)

    cache_res = CachedPoissonBlender().blend(*setup_blend_objects, True)

    assert torch.allclose(func_res, cache_res)


@pytest.fixture
def green_function_builds(monkeypatch):
    """Counts the Green functions built, whether by the cache or by `blend` itself (when it isn't given one)."""
    builds = []

    def counting(wrapped):
        def construct(*args, **kwargs):
            builds.append(args[0])
            return wrapped(*args, **kwargs)
        return construct

    monkeypatch.setattr(pietorch.cached_poisson_blender, 'construct_green_function',
                        counting(pietorch.cached_poisson_blender.construct_green_function))
    monkeypatch.setattr(pietorch.functional, 'construct_green_function',
                        counting(pietorch.functional.construct_green_function))
    return builds


# The cache saves time by building each Green function once, so these check that directly, rather than timing it.

def test_automatic_cache_builds_green_function_once(setup_blend_objects, green_function_builds):
    cache = CachedPoissonBlender()

    res_1 = cache.blend(*setup_blend_objects, True)
    res_2 = cache.blend(*setup_blend_objects, True)

    assert len(green_function_builds) == 1
    assert torch.equal(res_1, res_2)


@pytest.mark.parametrize('precompute', ['init_to_cache', 'add_to_cache'])
def test_precomputed_green_function_is_not_rebuilt(setup_blend_objects, green_function_builds, precompute):
    _, source, _, _ = setup_blend_objects
    if precompute == 'init_to_cache':
        cache = CachedPoissonBlender([(source.shape, None)])
    else:
        cache = CachedPoissonBlender()
        cache.add_to_cache(source.shape, None)
    assert len(green_function_builds) == 1

    res = cache.blend(*setup_blend_objects, True)

    assert len(green_function_builds) == 1, 'The Green function was built again.'
    assert torch.allclose(res, blend(*setup_blend_objects, True))


def test_clear_cache(setup_blend_objects):

    cache = CachedPoissonBlender()
    assert len(cache.green_function_cache) == 0, 'Cache should initially be empty.'

    _, source, _, _ = setup_blend_objects
    cache.add_to_cache(source.shape, None)
    assert len(cache.green_function_cache) == 1, 'Green function has not been added to cache.'

    cache.clear_cache()
    assert len(cache.green_function_cache) == 0, 'Cache has not been cleared.'


def test_double_add_no_cache_increase(setup_blend_objects):

    cache = CachedPoissonBlender()
    assert len(cache.green_function_cache) == 0, 'Cache should initially be empty.'

    _, source, _, _ = setup_blend_objects
    cache.add_to_cache(source.shape, None)
    assert len(cache.green_function_cache) == 1, 'Green function has not been added to cache.'

    cache.add_to_cache(source.shape, None)
    assert len(cache.green_function_cache) == 1, 'Duplicate key was added to cache.'


# Fast, timing-independent checks on small inputs.

@pytest.mark.parametrize('precompute', ['init_to_cache', 'add_to_cache'])
@pytest.mark.parametrize('shape_type', [torch.Size, tuple])
def test_precomputed_entry_is_reused(precompute, shape_type):
    """`blend` must reuse a precomputed Green function rather than build a second cache entry."""
    target, source, mask, corner = make_blend_inputs(None)
    shape = shape_type(source.shape)

    if precompute == 'init_to_cache':
        cache = CachedPoissonBlender([(shape, None)])
    else:
        cache = CachedPoissonBlender()
        cache.add_to_cache(shape, None)
    assert len(cache.green_function_cache) == 1

    cache_res = cache.blend(target, source, mask.clone(), corner, False)

    assert len(cache.green_function_cache) == 1, 'Precomputed Green function was not reused.'
    assert torch.allclose(cache_res, blend(target, source, mask.clone(), corner, False))


@pytest.mark.parametrize('mix_gradients', [False, True])
def test_cache_matches_blend_with_channels(mix_gradients):
    target, source, mask, corner = make_blend_inputs(0)

    cache_res = CachedPoissonBlender().blend(target, source, mask.clone(), corner, mix_gradients, channels_dim=0)
    func_res = blend(target, source, mask.clone(), corner, mix_gradients, channels_dim=0)

    assert torch.allclose(cache_res, func_res)


def test_repeated_blend_uses_one_entry():
    target, source, mask, corner = make_blend_inputs(None)
    cache = CachedPoissonBlender()

    res_1 = cache.blend(target, source, mask.clone(), corner, False)
    res_2 = cache.blend(target, source, mask.clone(), corner, False)

    assert len(cache.green_function_cache) == 1
    assert torch.equal(res_1, res_2)


def test_list_shape_is_accepted():
    """Shapes given as lists used to raise `TypeError: unhashable type: 'list'`."""
    target, source, mask, corner = make_blend_inputs(None)
    cache = CachedPoissonBlender([(list(source.shape), None)])

    cache.blend(target, source, mask.clone(), corner, False)

    assert len(cache.green_function_cache) == 1


def test_add_to_cache_returns_cached_green_function():
    _, source, _, _ = make_blend_inputs(None)
    cache = CachedPoissonBlender()

    green_function = cache.add_to_cache(source.shape, None)

    assert isinstance(green_function, Tensor)
    assert cache.add_to_cache(source.shape, None) is green_function


@pytest.mark.gpu
def test_cache_on_gpu_matches_cpu():
    """Regression test: the cache always built Green functions on the CPU, so GPU inputs raised a ValueError."""
    target, source, mask, corner = make_blend_inputs(0)
    cpu_res = blend(target, source, mask.clone(), corner, False, channels_dim=0)

    gpu_res = CachedPoissonBlender().blend(target.cuda(), source.cuda(), mask.cuda(), corner, False, channels_dim=0)

    assert gpu_res.is_cuda
    assert torch.allclose(cpu_res, gpu_res.cpu(), atol=1e-5)


@pytest.mark.gpu
def test_cache_keeps_separate_entries_per_device():
    target, source, mask, corner = make_blend_inputs(None)
    cache = CachedPoissonBlender()

    cache.blend(target, source, mask.clone(), corner, False)
    cache.blend(target.cuda(), source.cuda(), mask.cuda(), corner, False)

    assert len(cache.green_function_cache) == 2
    assert {g.device.type for g in cache.green_function_cache.values()} == {'cpu', 'cuda'}


@pytest.mark.gpu
def test_init_to_cache_on_gpu_is_reused():
    """`device='cuda'` must resolve to the same key as `target.device` (cuda:0), so `blend` reuses the entry."""
    target, source, mask, corner = make_blend_inputs(None)
    cache = CachedPoissonBlender([(source.shape, None)], device='cuda')

    cache.blend(target.cuda(), source.cuda(), mask.cuda(), corner, False)

    assert len(cache.green_function_cache) == 1


def test_init_to_cache_with_channels_is_reused():
    target, source, mask, corner = make_blend_inputs(0)
    cache = CachedPoissonBlender([(source.shape, 0)])

    cache_res = cache.blend(target, source, mask.clone(), corner, False, channels_dim=0)

    assert len(cache.green_function_cache) == 1
    assert torch.allclose(cache_res, blend(target, source, mask.clone(), corner, False, channels_dim=0))


@pytest.mark.parametrize('mix_gradients', [False, True])
def test_cache_negative_channels_dim_matches_blend(mix_gradients):
    """Regression test: the cache built the Green function with the raw negative `channels_dim`, which raised."""
    target, source, mask, corner = make_blend_inputs(-1)

    cache_res = CachedPoissonBlender().blend(target, source, mask.clone(), corner, mix_gradients, channels_dim=-1)
    func_res = blend(target, source, mask.clone(), corner, mix_gradients, channels_dim=-1)

    assert torch.allclose(cache_res, func_res)


def test_cache_negative_and_positive_channels_dim_share_entry():
    target, source, mask, corner = make_blend_inputs(-1)
    cache = CachedPoissonBlender([(source.shape, -1)])

    cache.blend(target, source, mask.clone(), corner, False, channels_dim=2)

    assert len(cache.green_function_cache) == 1

