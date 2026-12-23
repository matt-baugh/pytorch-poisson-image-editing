from typing import Tuple

PAD_AMOUNT = 4


def zero_mask_edges(mask):
    """Return a copy of `mask` with its outermost border set to 0, to avoid artefacts. The input is not modified.

    Works for both PyTorch tensors (copied with `clone`, so gradients still flow) and NumPy arrays.
    """
    mask = mask.clone() if hasattr(mask, 'clone') else mask.copy()
    for d in range(mask.ndim):
        mask[tuple([[0, -1] if i == d else slice(None) for i in range(mask.ndim)])] = 0
    return mask


def check_blend_inputs(target, source, mask, corner_coord, channels_dim):
    """Raise a `ValueError` if the blend inputs have inconsistent shapes, or the source does not fit in the target.

    Works for both PyTorch tensors and NumPy arrays. `channels_dim` must already be normalised to be non-negative.
    """
    num_dims = len(target.shape)
    if len(source.shape) != num_dims:
        raise ValueError(f'source and target must have the same number of dimensions, got {len(source.shape)} and '
                         f'{num_dims}.')
    if channels_dim is not None and source.shape[channels_dim] != target.shape[channels_dim]:
        raise ValueError(f'source and target must have the same number of channels (dimension {channels_dim}), got '
                         f'{source.shape[channels_dim]} and {target.shape[channels_dim]}.')

    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    spatial_shape = tuple(source.shape[d] for d in chosen_dimensions)
    if tuple(mask.shape) != spatial_shape:
        raise ValueError(f'mask must match the spatial shape of source {spatial_shape} (excluding any channels '
                         f'dimension), got {tuple(mask.shape)}.')

    if len(corner_coord) != len(chosen_dimensions):
        raise ValueError(f'corner_coord must have one entry per spatial dimension ({len(chosen_dimensions)}, '
                         f'excluding any channels dimension), got {len(corner_coord)}.')
    for d, c in zip(chosen_dimensions, corner_coord):
        if int(c) != c:
            raise ValueError(f'corner_coord must contain whole numbers, got {float(c)} for dimension {d}.')
        c = int(c)
        if c < 0:
            raise ValueError(f'corner_coord must not be negative, got {c} for dimension {d}.')
        if c + source.shape[d] > target.shape[d]:
            raise ValueError(f'source does not fit in target on dimension {d}: corner {c} + source size '
                             f'{source.shape[d]} exceeds target size {target.shape[d]}.')


def check_green_function_shape(green_function, laplacian_shape, chosen_dimensions):
    """Raise a `ValueError` if a precomputed Green function does not match the padded source it will be applied to."""
    expected = tuple(s if d in chosen_dimensions else 1 for d, s in enumerate(laplacian_shape))
    if tuple(green_function.shape) != expected:
        raise ValueError(f'green_function has shape {tuple(green_function.shape)}, expected {expected}. Build it with '
                         f'the source shape and the same channels_dim, using requires_pad=True.')


def construct_dirac_laplacian(lib, shape: Tuple[int], channels_dim: int = None, requires_pad: bool = True, device=None):
    num_dims = len(shape)
    chosen_dimensions = [d for d in range(num_dims) if d != channels_dim]
    # Aim is to match chosen dimensions of input shape (padding if necessary), but set others to size 1.
    padding = 2 * PAD_AMOUNT if requires_pad else 0
    shape = [(s + padding) if i in chosen_dimensions else 1 for i, s in enumerate(shape)]
    kernel_centre = [1 if d in chosen_dimensions else 0 for d in range(num_dims)]

    dirac_kernel = lib.zeros(shape, device=device)
    dirac_kernel[tuple(kernel_centre)] = 1

    laplace_kernel = lib.zeros(shape, device=device)
    laplace_kernel[tuple(kernel_centre)] = 2 * len(chosen_dimensions)
    for c_d in chosen_dimensions:
        for i in [0, 2]:
            laplace_kernel[tuple([i if d == c_d else k for d, k in enumerate(kernel_centre)])] = -1

    return dirac_kernel, laplace_kernel