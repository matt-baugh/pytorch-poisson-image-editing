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