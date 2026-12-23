"""The DST blends (`blend_dst` and `blend_dst_numpy`) against a direct sparse solve of the discrete Poisson equation
(eq. 7 of Perez et al. 2003).

The reference shares no code with either and uses no Fourier transforms: it writes out one equation per
unknown pixel and solves the system with a sparse LU decomposition.
"""
import itertools

import numpy as np
import pytest
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve

import torch

from pietorch import blend_dst, blend_dst_numpy


def guidance(t_diff, s_diff, pair_mask, mix_gradients):
    """The guidance gradient for one pair of neighbouring pixels."""
    if mix_gradients and abs(t_diff) > abs(s_diff):
        s_diff = t_diff
    return (1 - pair_mask) * t_diff + pair_mask * s_diff


def reference_blend(target, source, mask, corner, mix_gradients):
    """Solve eq. 7 inside the source's rectangle, with its 1px border fixed to the target. Single channel, any number
    of dimensions. A pair of neighbouring pixels takes the source's gradient if either is in the mask (or the larger
    of the two, for a soft mask), and the target's otherwise. Like the DST blends, the mask's border is ignored."""
    region = tuple(slice(c, c + s) for c, s in zip(corner, source.shape))
    t = target[region].astype(np.float64)
    s = source.astype(np.float64)
    m = np.zeros(mask.shape)
    m[tuple(slice(1, -1) for _ in mask.shape)] = mask[tuple(slice(1, -1) for _ in mask.shape)]

    interior = list(itertools.product(*[range(1, n - 1) for n in s.shape]))
    index = {p: i for i, p in enumerate(interior)}
    steps = [tuple(sign if d == dim else 0 for d in range(s.ndim)) for dim in range(s.ndim) for sign in (-1, 1)]

    a = lil_matrix((len(interior), len(interior)))
    b = np.zeros(len(interior))
    for p, i in index.items():
        a[i, i] = len(steps)
        for step in steps:
            q = tuple(pi + si for pi, si in zip(p, step))
            b[i] += guidance(t[p] - t[q], s[p] - s[q], max(m[p], m[q]), mix_gradients)
            if q in index:
                a[i, index[q]] = -1
            else:
                b[i] += t[q]  # q is on the border, so fixed to the target

    result = target.astype(np.float64)
    blended = t.copy()
    blended[tuple(slice(1, -1) for _ in s.shape)] = spsolve(a.tocsr(), b).reshape([n - 2 for n in s.shape])
    result[region] = blended
    return result


CASES = {
    '2d': ((20, 22), (12, 14), (3, 5)),
    '3d': ((10, 11, 12), (7, 8, 9), (1, 2, 3)),
    'source_fills_target': ((12, 14), (12, 14), (0, 0)),
}


DST_FUNCTIONS = [blend_dst, blend_dst_numpy]


def call(blend_fn, target, source, mask, corner, mix_gradients, channels_dim=None):
    """Call `blend_fn` with float64 NumPy inputs, converted to tensors for `blend_dst`."""
    if blend_fn is blend_dst:
        target, source, mask = (torch.from_numpy(np.ascontiguousarray(x)) for x in (target, source, mask))
        return blend_fn(target, source, mask, corner, mix_gradients, channels_dim).numpy()
    return blend_fn(target, source, mask, np.array(corner), mix_gradients, channels_dim)


def make_inputs(case, mask_kind, seed=0):
    target_shape, source_shape, corner = CASES[case]
    rng = np.random.default_rng(seed)
    target = rng.uniform(size=target_shape)
    source = rng.uniform(size=source_shape)
    if mask_kind == 'full':
        mask = np.ones(source_shape)
    elif mask_kind == 'random':
        mask = (rng.uniform(size=source_shape) > 0.4).astype(np.float64)
    else:
        mask = rng.uniform(size=source_shape)
    return target, source, mask, corner


@pytest.mark.parametrize('blend_fn', DST_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('case', CASES)
@pytest.mark.parametrize('mask_kind', ['full', 'random', 'soft'])
@pytest.mark.parametrize('mix_gradients', [False, True], ids=['source', 'mixed'])
def test_matches_sparse_reference(blend_fn, case, mask_kind, mix_gradients):
    target, source, mask, corner = make_inputs(case, mask_kind)
    expected = reference_blend(target, source, mask, corner, mix_gradients)

    result = call(blend_fn, target, source, mask, corner, mix_gradients)

    assert np.abs(result - expected).max() < 1e-10


@pytest.mark.parametrize('blend_fn', DST_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [0, -1])
@pytest.mark.parametrize('mix_gradients', [False, True], ids=['source', 'mixed'])
def test_channels_match_sparse_reference(blend_fn, channels_dim, mix_gradients):
    """Each channel is solved on its own, as in the paper."""
    target, source, mask, corner = make_inputs('2d', 'random')
    rng = np.random.default_rng(1)
    targets = [target, rng.uniform(size=target.shape), rng.uniform(size=target.shape)]
    sources = [source, rng.uniform(size=source.shape), rng.uniform(size=source.shape)]
    expected = np.stack([reference_blend(t, s, mask, corner, mix_gradients) for t, s in zip(targets, sources)],
                        axis=channels_dim)

    result = call(blend_fn, np.stack(targets, axis=channels_dim), np.stack(sources, axis=channels_dim), mask, corner,
                  mix_gradients, channels_dim)

    assert np.abs(result - expected).max() < 1e-10
