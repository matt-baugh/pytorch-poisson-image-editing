"""Checks on the shapes and placement of the blend inputs, across all six implementations."""
import numpy as np
import pytest
import torch

from pietorch import (blend, blend_wide, blend_dst, blend_numpy, blend_wide_numpy, blend_dst_numpy,
                      construct_green_function, construct_green_function_numpy)

from helpers import make_blend_inputs

TORCH_FUNCTIONS = [blend, blend_wide, blend_dst]
NUMPY_FUNCTIONS = [blend_numpy, blend_wide_numpy, blend_dst_numpy]
ALL_FUNCTIONS = TORCH_FUNCTIONS + NUMPY_FUNCTIONS
GREEN_FUNCTION_FUNCTIONS = [blend, blend_wide, blend_numpy, blend_wide_numpy]


def to_library(blend_fn, target, source, mask):
    if blend_fn in NUMPY_FUNCTIONS:
        return target.numpy(), source.numpy(), mask.numpy()
    return target, source, mask


def call(blend_fn, target, source, mask, corner, channels_dim=None, **kwargs):
    target, source, mask = to_library(blend_fn, target, source, mask)
    return blend_fn(target, source, mask, corner, False, channels_dim, **kwargs)


# Target is 64x64 and source is 24x24, so valid corners run from 0 to 40 in each spatial dimension.
@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('channels_dim', [None, 0, -1])
@pytest.mark.parametrize('corner', [[0, 0], [40, 40], [0, 40], [40, 0]])
def test_source_touching_target_edge_is_accepted(blend_fn, channels_dim, corner):
    target, source, mask, _ = make_blend_inputs(channels_dim)

    result = call(blend_fn, target, source, mask, corner, channels_dim)

    assert result.shape == target.shape
    assert np.isfinite(np.asarray(result)).all()


def bad_inputs(case):
    """Return `(channels_dim, target, source, mask, corner, expected message)` for an invalid input case."""
    channels_dim = 0 if case in ('past_edge_with_channels', 'corner_includes_channel', 'channel_count_mismatch',
                                 'mask_includes_channels') else None
    target, source, mask, corner = make_blend_inputs(channels_dim)
    corner = corner.tolist()
    if case == 'past_edge':
        return channels_dim, target, source, mask, [50, 20], 'does not fit'
    if case == 'past_edge_with_channels':
        return channels_dim, target, source, mask, [20, 50], 'does not fit'
    if case == 'partly_negative':
        return channels_dim, target, source, mask, [-5, 20], 'negative'
    if case == 'wrapping_negative':
        # Python's negative indexing used to place this at row 34 without complaint.
        return channels_dim, target, source, mask, [-30, 20], 'negative'
    if case == 'corner_too_short':
        return channels_dim, target, source, mask, [20], 'corner_coord'
    if case == 'corner_too_long':
        return channels_dim, target, source, mask, [20, 20, 20], 'corner_coord'
    if case == 'corner_includes_channel':
        # Used to blend at [0, 20], silently ignoring the last entry.
        return channels_dim, target, source, mask, [0, 20, 20], 'corner_coord'
    if case == 'source_bigger_than_target':
        return channels_dim, source, target, torch.ones(64, 64), [0, 0], 'does not fit'
    if case == 'dimension_mismatch':
        return channels_dim, target, source[None], mask, corner, 'dimensions'
    if case == 'channel_count_mismatch':
        return channels_dim, target, source[:2], mask, corner, 'channels'
    if case == 'mask_wrong_shape':
        return channels_dim, target, source, mask[:20, :20], corner, 'mask'
    if case == 'mask_includes_channels':
        return channels_dim, target, source, mask.expand(3, 24, 24).clone(), corner, 'mask'
    raise KeyError(case)


BAD_INPUT_CASES = ['past_edge', 'past_edge_with_channels', 'partly_negative', 'wrapping_negative', 'corner_too_short',
                   'corner_too_long', 'corner_includes_channel', 'source_bigger_than_target', 'dimension_mismatch',
                   'channel_count_mismatch', 'mask_wrong_shape', 'mask_includes_channels']


@pytest.mark.parametrize('blend_fn', ALL_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('case', BAD_INPUT_CASES)
def test_bad_inputs_raise_clear_value_error(blend_fn, case):
    channels_dim, target, source, mask, corner, message = bad_inputs(case)

    with pytest.raises(ValueError, match=message):
        call(blend_fn, target, source, mask, corner, channels_dim)


@pytest.mark.parametrize('blend_fn', GREEN_FUNCTION_FUNCTIONS, ids=lambda f: f.__name__)
def test_invalid_integration_mode_raises_value_error(blend_fn):
    target, source, mask, corner = make_blend_inputs(None)

    with pytest.raises(ValueError, match='integration mode'):
        call(blend_fn, target, source, mask, corner.tolist(), integration_mode='nope')


@pytest.mark.parametrize('blend_fn', GREEN_FUNCTION_FUNCTIONS, ids=lambda f: f.__name__)
@pytest.mark.parametrize('green_shape', ['too_small', 'channels_not_1', 'missing_dimension'])
def test_wrong_green_function_shape_raises_value_error(blend_fn, green_shape):
    target, source, mask, corner = make_blend_inputs(0)
    spatial_shape = target.shape if blend_fn in (blend_wide, blend_wide_numpy) else source.shape
    construct = construct_green_function_numpy if blend_fn in NUMPY_FUNCTIONS else construct_green_function
    if green_shape == 'too_small':
        green_function = construct((3, 10, 10), 0, requires_pad=True)
    elif green_shape == 'channels_not_1':
        green_function = construct(spatial_shape, None, requires_pad=True)
    else:
        green_function = construct(spatial_shape[1:], None, requires_pad=True)

    with pytest.raises(ValueError, match='green_function'):
        call(blend_fn, target, source, mask, corner.tolist(), 0, green_function=green_function)
