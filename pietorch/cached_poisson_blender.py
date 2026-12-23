from typing import Optional, Tuple, List, Union

import torch
from torch import Tensor

from .functional import blend, construct_green_function


class CachedPoissonBlender:

    def __init__(self, init_to_cache: Optional[List[Tuple[Tuple, Optional[int]]]] = None,
                 device: Optional[Union[torch.device, str]] = None):
        """Poisson blender which caches Green functions, keyed by source shape, channels dimension and device.

        :param init_to_cache: Optional list of `(shape, channels_dim)` pairs to precompute Green functions for.
        :param device: Optional device to precompute `init_to_cache` on. Defaults to torch's default device.
        """

        self.green_function_cache = {}

        if init_to_cache is not None:
            for s, c_d in init_to_cache:
                self.add_to_cache(s, c_d, device)

    def blend(self, target: Tensor, source: Tensor, mask: Tensor, corner_coord: Tensor, mix_gradients: bool,
              channels_dim: Optional[int] = None, integration_mode: str = 'origin') -> Tensor:

        green_function = self.add_to_cache(source.shape, channels_dim, target.device)

        return blend(target, source, mask, corner_coord, mix_gradients, channels_dim, green_function,
                     integration_mode)

    def add_to_cache(self, shape: Tuple[int], channels_dim: Optional[int] = None,
                     device: Optional[Union[torch.device, str]] = None) -> Tensor:
        """Build (if not already cached) and return the Green function for this shape, channels dimension and device.

        :param shape: Shape of the source image.
        :param channels_dim: Optional, indicates a channels dimension, which should not be blended over.
        :param device: Optional device to build the Green function on. Defaults to torch's default device.
        :return: The cached Green function.
        """
        device = torch.device(device) if device is not None else None
        if device is None or (device.type != 'cpu' and device.index is None):
            # Resolve the default device, or e.g. 'cuda' -> 'cuda:0', so keys match `target.device`.
            device = torch.empty(0, device=device).device

        if channels_dim is not None:
            channels_dim %= len(shape)  # So -1 and ndim - 1 share an entry

        cache_key = (tuple(shape), channels_dim, device)
        if cache_key not in self.green_function_cache:
            self.green_function_cache[cache_key] = construct_green_function(shape, channels_dim, requires_pad=True,
                                                                            device=device)
        return self.green_function_cache[cache_key]

    def clear_cache(self):
        self.green_function_cache = {}
