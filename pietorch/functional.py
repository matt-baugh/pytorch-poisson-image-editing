from itertools import chain
from typing import Tuple, Optional

import torch
import torch.nn.functional as F
from torch import Tensor

from .utils import PAD_AMOUNT, construct_dirac_laplacian, zero_mask_edges, check_blend_inputs, \
    check_green_function_shape

stability_value = 1e-8
INTEGRATION_MODES = ['origin']


def _cast_to(values: Tensor, dtype: torch.dtype) -> Tensor:
    """Cast blended values to `dtype`, rounding and clipping to its range if it is an integer type."""
    if dtype.is_floating_point:
        return values.to(dtype)
    info = torch.iinfo(dtype)
    return values.round().clamp(info.min, info.max).to(dtype)


def blend(target: Tensor, source: Tensor, mask: Tensor, corner_coord: Tensor, mix_gradients: bool,
          channels_dim: Optional[int] = None, green_function: Optional[Tensor] = None,
          integration_mode: str = 'origin') -> Tensor:
    """Use Poisson blending to integrate the source image into the target image at the specified location.

    :param target: The image to be blended into.
    :param source: The image to be blended. Must have the same number of dimensions as target.
    :param mask: A mask indicating which regions of the source should be blended (allowing for non-rectangular shapes).
        Must be equal in dimensions to source, excluding the channels dimension if present.
    :param corner_coord: The location in the target for the lower corner of the source to be blended. Is a spatial
        coordinate, so does not include channels dimension. May be a tensor (on any device), list, tuple or array.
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

    device_check_dict = {'source': source.device, 'mask': mask.device, 'green_function':
        green_function.device if green_function is not None else None}

    target_device = target.device
    for tensor, device in device_check_dict.items():
        if tensor == 'green_function' and device is None:
            continue
        if device != target_device:
            raise ValueError(f"target and {tensor} expected to be on the same device, found {target_device} and {device}!")
    check_blend_inputs(target, source, mask, corner_coord, channels_dim)

    # Determine dimensions to operate on
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    corner_dict = dict(zip(chosen_dimensions, [int(c) for c in corner_coord]))

    result = target.clone()
    float_dtype = target.dtype if target.is_floating_point() else torch.get_default_dtype()
    target, source, mask = (x if x.is_floating_point() else x.to(float_dtype) for x in (target, source, mask))
    target = target[tuple([slice(corner_dict[i], corner_dict[i] + s_s) if i in chosen_dimensions else slice(None)
                           for i, s_s in enumerate(source.shape)])]

    mask = zero_mask_edges(mask)

    # Pad images in operating dimensions
    pad_amounts = [PAD_AMOUNT if d in chosen_dimensions else 0 for d in range(num_dims)]
    pad = tuple(chain(*[[p, p] for p in reversed(pad_amounts)]))

    target_pad = F.pad(target, pad)
    source_pad = F.pad(source, pad)

    # Pad with zeroes, as don't blend within padded region
    if channels_dim is not None:
        del pad_amounts[channels_dim]
        pad = tuple(chain(*[[p, p] for p in reversed(pad_amounts)]))
    mask_pad = F.pad(mask, pad)

    # Compute gradients as forward differences, between pixels i and i + 1. The padding is 0, so wrapping round is
    # harmless.
    target_grads = [torch.roll(target_pad, -1, d) - target_pad for d in chosen_dimensions]
    source_grads = [torch.roll(source_pad, -1, d) - source_pad for d in chosen_dimensions]

    # Blend gradients, MIXING IS DONE AT INDIVIDUAL DIMENSION LEVEL!
    if mix_gradients:
        source_grads = [torch.where(torch.gt(torch.abs(t_g), torch.abs(s_g)), t_g, s_g)
                        for t_g, s_g in zip(target_grads, source_grads)]

    if channels_dim is not None:
        mask_pad = mask_pad.unsqueeze(channels_dim)

    # A pair of pixels uses the source gradient if either is in the mask, as in eq. 7 of Perez et al. 2003.
    pair_masks = [torch.maximum(mask_pad, torch.roll(mask_pad, -1, d)) for d in chosen_dimensions]
    blended_grads = [t_g * (1 - m) + s_g * m for t_g, s_g, m in zip(target_grads, source_grads, pair_masks)]

    # Backward differences of the forward differences give the 5-point Laplacian, which the Green function inverts
    # exactly. Central differences would give a wider stencil, which the Green function turns into a blur.
    laplacian = sum(grad - torch.roll(grad, 1, d) for grad, d in zip(blended_grads, chosen_dimensions))

    # Compute green function if not provided
    if green_function is None:
        green_function = construct_green_function(laplacian.shape, channels_dim, requires_pad=False, device=target_device)
    else:
        check_green_function_shape(green_function, laplacian.shape, chosen_dimensions)

    # Apply green function convolution
    init_blended = torch.fft.ifftn(torch.fft.fftn(laplacian, dim=chosen_dimensions) * green_function,
                                   dim=chosen_dimensions)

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
    result[res_indices] = _cast_to(torch.real(inner_blended - integration_constant), result.dtype)
    return result


def construct_green_function(shape: Tuple[int], channels_dim: int = None, requires_pad: bool = True, device: Optional[torch.device] = None) -> Tensor:
    """Construct Green function to be used in convolution within Fourier space.

    :param shape: Target shape of Green function.
    :param channels_dim: Optional, indicates if shape includes a channels dimension, which should not be convolved over.
    :param requires_pad: Indicates whether padding must be applied to `shape` prior to Green function construction.
    :param device: Optional, indicates the device onto which construct the tensor.
    :return: Green function in the Fourier domain.
    """
    num_dims = len(shape)
    if channels_dim is not None:
        channels_dim %= num_dims
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]

    dirac_kernel, laplace_kernel = construct_dirac_laplacian(torch, shape, channels_dim, requires_pad, device)

    dirac_kernel_fft = torch.fft.fftn(dirac_kernel, dim=chosen_dimensions)
    laplace_kernel_fft = torch.fft.fftn(laplace_kernel, dim=chosen_dimensions)
    green_function = -dirac_kernel_fft / (laplace_kernel_fft + stability_value)
    # The Laplacian kernel is 0 at DC, so the inverse is undefined there. The DC term only adds a constant to the
    # result, which the integration constant removes, so set it to 0 rather than leaving -1 / stability_value.
    green_function[(0,) * num_dims] = 0
    return green_function


def blend_wide(target: Tensor, source: Tensor, mask: Tensor, corner_coord: Tensor, mix_gradients: bool,
               channels_dim: Optional[int] = None, green_function: Optional[Tensor] = None,
               integration_mode: str = 'origin') -> Tensor:
    """Like `blend`, but solves over the entire target rather than only the source's region.

    The source is placed in an image the size of the target, and the mask is extended with zeros, so outside the mask
    the target's own gradients are followed. Changes to the target's values can then spread across the whole image,
    which can integrate the source region more smoothly, at the cost of altering the target away from it. The target's
    outermost border is kept.

    Takes the same parameters as `blend`. A precomputed `green_function` must be built for the target's shape, not the
    source's.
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

    new_source = torch.zeros_like(target)
    new_source[tuple(indices_to_blend)] = source

    new_mask = torch.zeros([target.shape[d] for d in chosen_dimensions], device=target.device)
    if channels_dim is not None:
        del indices_to_blend[channels_dim]
    new_mask[tuple(indices_to_blend)] = mask

    return blend(target, new_source, new_mask, [0] * len(chosen_dimensions), mix_gradients, channels_dim,
                 green_function, integration_mode)


def _dst1(x: Tensor, dim: int) -> Tensor:
    """Unnormalised DST-I along `dim`, as `scipy.fft.dst(x, type=1, axis=dim)`. Torch has no DST, so this takes the FFT
    of the odd extension [0, x, 0, -reversed(x)], whose imaginary part holds the DST-I."""
    zeros = torch.zeros_like(x.narrow(dim, 0, 1))
    odd_extension = torch.cat([zeros, x, zeros, -x.flip(dim)], dim)
    return -torch.fft.rfft(odd_extension, dim=dim).imag.narrow(dim, 1, x.shape[dim])


def blend_dst(target: Tensor, source: Tensor, mask: Tensor, corner_coord: Tensor, mix_gradients: bool,
              channels_dim: Optional[int] = None) -> Tensor:
    """Use Poisson blending to integrate the source image into the target image, solving with a Discrete Sine Transform.

    The torch version of `blend_dst_numpy`, giving the same results (see it for how both differ from OpenCV's
    seamlessClone). Unlike `blend`, this keeps the source region's border fixed to the target's values (Dirichlet
    boundary conditions), which suits images whose boundaries do not match. It runs on the inputs' device, computes in
    the target's floating point dtype (or torch's default for integer images), and gradients flow through it.

    :param target: The image to be blended into.
    :param source: The image to be blended. Must have the same number of dimensions as target.
    :param mask: A mask indicating which regions of the source should be blended (allowing for non-rectangular shapes).
        Must be equal in dimensions to source, excluding the channels dimension if present.
    :param corner_coord: The location in the target for the lower corner of the source to be blended. Is a spatial
        coordinate, so does not include channels dimension. May be a tensor (on any device), list, tuple or array.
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
    for name, tensor in (('source', source), ('mask', mask)):
        if tensor.device != target.device:
            raise ValueError(f'target and {name} expected to be on the same device, found {target.device} and '
                             f'{tensor.device}!')
    check_blend_inputs(target, source, mask, corner_coord, channels_dim)

    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    corner_dict = dict(zip(chosen_dimensions, [int(c) for c in corner_coord]))

    result = target.clone()
    float_dtype = target.dtype if target.is_floating_point() else torch.get_default_dtype()
    target, source, mask = (x if x.is_floating_point() else x.to(float_dtype) for x in (target, source, mask))
    target = target[tuple([slice(corner_dict[i], corner_dict[i] + s_s) if i in chosen_dimensions else slice(None)
                           for i, s_s in enumerate(source.shape)])]

    mask = zero_mask_edges(mask)

    # Forward differences, between pixels i and i + 1. The last one wraps round, but is never used: the interior
    # pixels' Laplacians only need the differences up to the second last pixel.
    target_grads = [torch.roll(target, -1, d) - target for d in chosen_dimensions]
    source_grads = [torch.roll(source, -1, d) - source for d in chosen_dimensions]

    # Blend gradients, MIXING IS DONE AT INDIVIDUAL DIMENSION LEVEL!
    if mix_gradients:
        source_grads = [torch.where(torch.abs(t_g) > torch.abs(s_g), t_g, s_g)
                        for t_g, s_g in zip(target_grads, source_grads)]

    # A pair of pixels uses the source gradient if either is in the mask, as in eq. 7 of Perez et al. 2003. The mask's
    # border is 0, so wrapping round is harmless.
    pair_masks = [torch.maximum(mask, torch.roll(mask, -1, a)) for a in range(mask.ndim)]
    if channels_dim is not None:
        pair_masks = [m.unsqueeze(channels_dim) for m in pair_masks]
    blended_grads = [t_g * (1 - m) + s_g * m for t_g, s_g, m in zip(target_grads, source_grads, pair_masks)]

    # Backward differences of the forward differences give the 5-point Laplacian of the guidance field.
    laplacian = sum(grad - torch.roll(grad, 1, d) for grad, d in zip(blended_grads, chosen_dimensions))

    # The border is fixed to the target, so its values move to the right-hand side of the interior pixels' equations.
    interior = tuple([slice(1, -1) if i in chosen_dimensions else slice(None) for i in range(num_dims)])
    border = target.clone()
    border[interior] = 0
    border_neighbours = sum(torch.roll(border, 1, d) + torch.roll(border, -1, d) for d in chosen_dimensions)
    rhs = (laplacian - border_neighbours)[interior]

    # The DST-I diagonalises the 5-point Laplacian with zero (Dirichlet) boundaries, so divide by its eigenvalues.
    transformed = rhs
    for d in chosen_dimensions:
        transformed = _dst1(transformed, d)
    denorm = 0
    for d in chosen_dimensions:
        n = rhs.shape[d]
        eigenvalues = 2 * torch.cos(torch.pi * torch.arange(1, n + 1, dtype=rhs.dtype, device=rhs.device) / (n + 1)) - 2
        denorm = denorm + eigenvalues.reshape([-1 if j == d else 1 for j in range(num_dims)])
    blended = transformed / denorm
    # The DST-I is its own inverse, up to a factor of 2 (n + 1) per dimension.
    for d in chosen_dimensions:
        blended = _dst1(blended, d) / (2 * (rhs.shape[d] + 1))

    res_indices = tuple([slice(corner_dict[i] + 1, corner_dict[i] + s_s - 1) if i in chosen_dimensions else slice(None)
                         for i, s_s in enumerate(source.shape)])
    result[res_indices] = _cast_to(blended, result.dtype)
    return result
