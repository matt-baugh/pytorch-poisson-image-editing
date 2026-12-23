from typing import Tuple, Optional

import numpy as np
import scipy.fft
from scipy.fft import fftn, ifftn
from scipy import ndimage

from .functional import stability_value, INTEGRATION_MODES
from .utils import PAD_AMOUNT, construct_dirac_laplacian, zero_mask_edges, check_blend_inputs, \
    check_green_function_shape


def _is_float(array: np.ndarray) -> bool:
    return np.issubdtype(array.dtype, np.floating)


def _cast_to(values: np.ndarray, dtype) -> np.ndarray:
    """Cast blended values to `dtype`, rounding and clipping to its range if it is an integer type."""
    if not np.issubdtype(dtype, np.integer):
        return values.astype(dtype)
    info = np.iinfo(dtype)
    return np.clip(np.round(values), info.min, info.max).astype(dtype)


def blend_numpy(target: np.ndarray, source: np.ndarray, mask: np.ndarray, corner_coord: np.ndarray, mix_gradients: bool,
                channels_dim: Optional[int] = None, green_function: Optional[np.ndarray] = None,
                integration_mode: str = 'origin') -> np.ndarray:
    """Use Poisson blending to integrate the source image into the target image at the specified location.

    :param target: The image to be blended into.
    :param source: The image to be blended. Must have the same number of dimensions as target.
    :param mask: A mask indicating which regions of the source should be blended (allowing for non-rectangular shapes).
        Must be equal in dimensions to source, excluding the channels dimension if present.
    :param corner_coord: The location in the target for the lower corner of the source to be blended. Is a spatial
        coordinate, so does not include channels dimension.
    :param mix_gradients: Whether the stronger gradient of the two images is used in the blended region. If false, the
        source gradient is always used, like the NORMAL_CLONE flag for OpenCV's seamlessClone. If true, follows the
        mixed-gradients rule of Perez et al. 2003 (eq. 13): separately for each dimension, the target gradient is used
        where it is strictly stronger than the source gradient. This is similar in purpose to MIXED_CLONE, but OpenCV
        uses a different rule to choose between the gradients.
    :param channels_dim: Optional, indicates a channels dimension, which should not be blended over.
    :param green_function: Optional, precomputed Green function to be used.
    :param integration_mode: Method of computing the integration constant. Probably should not be touched.
    :return: The result of blending the source into the target.
    """
    # If green_function is provided, it should match the padded image size
    num_dims = len(target.shape)
    if channels_dim is not None:
        channels_dim %= num_dims
    if integration_mode not in INTEGRATION_MODES:
        raise ValueError(f'Invalid integration mode {integration_mode}, should be one of {INTEGRATION_MODES}')
    check_blend_inputs(target, source, mask, corner_coord, channels_dim)

    # Determine dimensions to operate on
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    corner_dict = dict(zip(chosen_dimensions, [int(c) for c in corner_coord]))

    result = target.copy()
    float_dtype = target.dtype if _is_float(target) else np.float64
    target, source, mask = (x if _is_float(x) else x.astype(float_dtype) for x in (target, source, mask))
    target = target[tuple([slice(corner_dict[i], corner_dict[i] + s_s) if i in chosen_dimensions else slice(None)
                           for i, s_s in enumerate(source.shape)])]

    mask = zero_mask_edges(mask)

    # Pad images in operating dimensions
    pad_amounts = [PAD_AMOUNT if d in chosen_dimensions else 0 for d in range(num_dims)]
    pad = [[p, p] for p in pad_amounts]

    target_pad = np.pad(target, pad)
    source_pad = np.pad(source, pad)

    # Pad with zeroes, as don't blend within padded region
    if channels_dim is not None:
        del pad[channels_dim]
    mask_pad = np.pad(mask, pad)

    # Compute gradients as forward differences, between pixels i and i + 1. The padding is 0, so wrapping round is
    # harmless.
    target_grads = [np.roll(target_pad, -1, d) - target_pad for d in chosen_dimensions]
    source_grads = [np.roll(source_pad, -1, d) - source_pad for d in chosen_dimensions]

    # Blend gradients, MIXING IS DONE AT INDIVIDUAL DIMENSION LEVEL!
    if mix_gradients:
        source_grads = [np.where(np.abs(t_g) > np.abs(s_g), t_g, s_g)
                        for t_g, s_g in zip(target_grads, source_grads)]

    if channels_dim is not None:
        mask_pad = np.expand_dims(mask_pad, channels_dim)

    # A pair of pixels uses the source gradient if either is in the mask, as in eq. 7 of Perez et al. 2003.
    pair_masks = [np.maximum(mask_pad, np.roll(mask_pad, -1, d)) for d in chosen_dimensions]
    blended_grads = [t_g * (1 - m) + s_g * m for t_g, s_g, m in zip(target_grads, source_grads, pair_masks)]

    # Backward differences of the forward differences give the 5-point Laplacian, which the Green function inverts
    # exactly. Central differences would give a wider stencil, which the Green function turns into a blur.
    laplacian = sum(grad - np.roll(grad, 1, d) for grad, d in zip(blended_grads, chosen_dimensions))

    # Compute green function if not provided
    if green_function is None:
        green_function = construct_green_function_numpy(laplacian.shape, channels_dim, requires_pad=False)
    else:
        check_green_function_shape(green_function, laplacian.shape, chosen_dimensions)

    # Apply green function convolution
    init_blended = ifftn(fftn(laplacian, axes=chosen_dimensions) * green_function, axes=chosen_dimensions)

    # Use boundaries to determine integration constant, and extract inner blended image
    if integration_mode == 'origin':
        integration_constant = init_blended[tuple([slice(1) if i in chosen_dimensions else slice(None)
                                                   for i in range(num_dims)])]
    else:
        raise ValueError(f'Invalid integration mode {integration_mode}, should be one of {INTEGRATION_MODES}')

    # Leave out padding + border, to avoid artefacts
    inner_blended = init_blended[tuple([slice(PAD_AMOUNT + 1, -PAD_AMOUNT - 1) if i in chosen_dimensions else slice(None)
                                        for i in range(num_dims)])]

    res_indices = tuple([slice(corner_dict[i] + 1, corner_dict[i] + s_s - 1) if i in chosen_dimensions else slice(None)
                         for i, s_s in enumerate(source.shape)])
    result[res_indices] = _cast_to(np.real(inner_blended - integration_constant), result.dtype)
    return result


def construct_green_function_numpy(shape: Tuple[int], channels_dim: int = None, requires_pad: bool = True) \
        -> np.ndarray:
    """Construct Green function to be used in convolution within Fourier space.

    :param shape: Target shape of Green function.
    :param channels_dim: Optional, indicates if shape includes a channels dimension, which should not be convolved over.
    :param requires_pad: Indicates whether padding must be applied to `shape` prior to Green function construction.
    :return: Green function in the Fourier domain.
    """
    num_dims = len(shape)
    if channels_dim is not None:
        channels_dim %= num_dims
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]

    dirac_kernel, laplace_kernel = construct_dirac_laplacian(np, shape, channels_dim, requires_pad)

    dirac_kernel_fft = fftn(dirac_kernel, axes=chosen_dimensions)
    laplace_kernel_fft = fftn(laplace_kernel, axes=chosen_dimensions)
    green_function = -dirac_kernel_fft / (laplace_kernel_fft + stability_value)
    # The Laplacian kernel is 0 at DC, so the inverse is undefined there. The DC term only adds a constant to the
    # result, which the integration constant removes, so set it to 0 rather than leaving -1 / stability_value.
    green_function[(0,) * num_dims] = 0
    return green_function


def blend_wide_numpy(target: np.ndarray, source: np.ndarray, mask: np.ndarray, corner_coord: np.ndarray,
                     mix_gradients: bool, channels_dim: Optional[int] = None,
                     green_function: Optional[np.ndarray] = None, integration_mode: str = 'origin') -> np.ndarray:
    """Like `blend_numpy`, but solves over the entire target rather than only the source's region.

    See `blend_wide` for details. Takes the same parameters as `blend_numpy`. A precomputed `green_function` must be
    built for the target's shape, not the source's.
    """
    num_dims = len(target.shape)
    if channels_dim is not None:
        channels_dim %= num_dims
    check_blend_inputs(target, source, mask, corner_coord, channels_dim)
    mask = zero_mask_edges(mask)
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    corner_dict = dict(zip(chosen_dimensions, [int(c) for c in corner_coord]))

    indices_to_blend = [slice(corner_dict[i], corner_dict[i] + s_s) if i in chosen_dimensions else slice(None)
                        for i, s_s in enumerate(source.shape)]

    new_source = np.zeros_like(target)
    new_source[tuple(indices_to_blend)] = source

    new_mask = np.zeros([target.shape[d] for d in chosen_dimensions])
    if channels_dim is not None:
        del indices_to_blend[channels_dim]
    new_mask[tuple(indices_to_blend)] = mask

    return blend_numpy(target, new_source, new_mask, np.array([0] * len(chosen_dimensions)), mix_gradients,
                       channels_dim, green_function, integration_mode)


# Source material:
# https://github.com/opencv/opencv/blob/3f4ffe7844cead4e406bfb0067e9dae2ff9247f3/modules/photo/src/seamless_cloning_impl.cpp#L323
# https://web.media.mit.edu/~raskar/photo/code.pdf
def blend_dst_numpy(target: np.ndarray, source: np.ndarray, mask: np.ndarray, corner_coord: np.ndarray,
                    mix_gradients: bool, channels_dim: Optional[int] = None):
    """Use Poisson blending to integrate the source image into the target image, solving with a Discrete Sine Transform.

    Unlike `blend`, this keeps the source region's border fixed to the target's values (Dirichlet boundary conditions),
    which suits images whose boundaries do not match.

    The solver follows OpenCV's seamlessClone. The differences are:

    - At the mask's edges, a pair of neighbouring pixels uses the source gradient if either pixel is in the mask, as
      in eq. 7 of Perez et al. 2003, so the result does not depend on the images' orientation. seamlessClone only
      checks the first pixel of each pair, which moves the top and left edges of the mask by half a pixel compared
      with the bottom and right. The results differ most at the mask's edges.
    - The mask is used as given, to leave the user in control of it; only its outermost border is set to 0.
      seamlessClone also erodes the mask by 3 pixels (3 iterations with a 3x3 kernel) before blending. To match its
      output more closely, erode the mask the same way first.
    - The source is placed by its corner. seamlessClone crops the source to the mask's bounding box and centres it on a
      point.
    - Integer results are rounded to the nearest value, which is more faithful to the solution. seamlessClone truncates.
    - With `mix_gradients=True`, the gradients are chosen by the rule from the original paper (see `mix_gradients`).
      MIXED_CLONE uses a different rule.

    :param target: The image to be blended into.
    :param source: The image to be blended. Must have the same number of dimensions as target.
    :param mask: A mask indicating which regions of the source should be blended (allowing for non-rectangular shapes).
        Must be equal in dimensions to source, excluding the channels dimension if present.
    :param corner_coord: The location in the target for the lower corner of the source to be blended. Is a spatial
        coordinate, so does not include channels dimension.
    :param mix_gradients: Whether the stronger gradient of the two images is used in the blended region. If false, the
        source gradient is always used. If true, follows the mixed-gradients rule of Perez et al. 2003 (eq. 13):
        separately for each dimension, the target gradient is used where it is strictly stronger than the source
        gradient.
    :param channels_dim: Optional, indicates a channels dimension, which should not be blended over.
    :return: The result of blending the source into the target.
    """

    num_dims = len(target.shape)
    if channels_dim is not None:
        channels_dim %= num_dims
    check_blend_inputs(target, source, mask, corner_coord, channels_dim)

    # Determine dimensions to operate on
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    corner_dict = dict(zip(chosen_dimensions, [int(c) for c in corner_coord]))

    result = target.copy()
    float_dtype = target.dtype if _is_float(target) else np.float64
    target, source, mask = (x if _is_float(x) else x.astype(float_dtype) for x in (target, source, mask))
    target = target[tuple([slice(corner_dict[i], corner_dict[i] + s_s) if i in chosen_dimensions else slice(None)
                           for i, s_s in enumerate(source.shape)])]

    mask = zero_mask_edges(mask)

    # Compute gradients
    grad_kernel_1 = np.array([0, -1, 1])
    target_grads = [ndimage.correlate1d(target, grad_kernel_1, axis=d, mode='mirror') for d in chosen_dimensions]
    source_grads = [ndimage.correlate1d(source, grad_kernel_1, axis=d, mode='mirror') for d in chosen_dimensions]

    # Blend gradients, MIXING IS DONE AT INDIVIDUAL DIMENSION LEVEL!
    if mix_gradients:
        source_grads = [np.where(np.abs(t_g) > np.abs(s_g), t_g, s_g)
                        for t_g, s_g in zip(target_grads, source_grads)]

    # Each forward difference spans pixels i and i + 1, and uses the source gradient if either is in the mask, as in
    # eq. 7 of Perez et al. 2003. Taking only pixel i (as OpenCV does) shifts the mask's edges by half a pixel, so the
    # result changes when the images are flipped. The mask's border is 0, so np.roll wrapping round is harmless.
    pair_masks = [np.maximum(mask, np.roll(mask, -1, axis=a)) for a in range(mask.ndim)]
    if channels_dim is not None:
        pair_masks = [np.expand_dims(m, channels_dim) for m in pair_masks]

    blended_grads = [t_g * (1 - m) + s_g * m for t_g, s_g, m in zip(target_grads, source_grads, pair_masks)]

    # Compute laplacian
    grad_kernel_2 = np.array([-1, 1, 0])
    laplacian = sum([ndimage.correlate1d(grad, grad_kernel_2, axis=grad_dim, mode='mirror')
                     for grad, grad_dim in zip(blended_grads, chosen_dimensions)])

    boundary_points = target.copy()
    # Zero all pixels except boundaries
    boundary_points[tuple([slice(1, s - 1) if i in chosen_dimensions else slice(None)
                           for i, s in enumerate(boundary_points.shape)])] = 0
    # Compute laplacian for boundaries
    lap_kernel = np.zeros([3 if i in chosen_dimensions else 1 for i in range(num_dims)])
    k_centre = [1 if i in chosen_dimensions else 0 for i in range(num_dims)]
    lap_kernel[tuple(k_centre)] = -2 * len(chosen_dimensions)
    for c_d in chosen_dimensions:
        for c_c in [0, 2]:
            lap_kernel[tuple([c_c if i == c_d else k for i, k in enumerate(k_centre)])] = 1

    boundary_points = ndimage.correlate(boundary_points, lap_kernel, mode='mirror')
    # boundary_points = sum([np.gradient(g, axis=i)
    #                        for i, g in zip(chosen_dimensions, np.gradient(boundary_points, axis=chosen_dimensions))])

    # Subtract boundary's influence from laplacian
    mod_diff = laplacian - boundary_points
    mod_diff = mod_diff[tuple([slice(1, -1) if i in chosen_dimensions else slice(None)
                               for i, s in enumerate(mod_diff.shape)])]

    # I identified the dst type as both reference implementations implement the DST via a DFFT, and the matlab code
    # implementation of the inverse also matches the inverse formulation for type 1.
    transformed = scipy.fft.dstn(mod_diff, type=1, axes=chosen_dimensions)

    eigenvalues = [2 * np.cos(np.pi * (np.arange(mod_diff.shape[i]) + 1) / (target.shape[i] - 1)) - 2
                   for i in chosen_dimensions]

    denorm = sum([e.reshape(tuple([-1 if j == i else 1 for j in range(num_dims)]))
                  for i, e in zip(chosen_dimensions, eigenvalues)])
    transformed /= denorm

    blended = scipy.fft.idstn(transformed, type=1, axes=chosen_dimensions)

    res_indices = tuple([slice(corner_dict[i] + 1, corner_dict[i] + 1 + s_s) if i in chosen_dimensions else slice(None)
                         for i, s_s in enumerate(blended.shape)])
    result[res_indices] = _cast_to(blended, result.dtype)
    return result
