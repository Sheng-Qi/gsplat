import math
from typing import Optional, Tuple

from torch import Tensor


def prepare_backgrounds(
    backgrounds: Optional[Tensor],
    image_dims: Tuple[int, ...],
    height: int,
    width: int,
    channels: int,
    reference: Tensor,
) -> Optional[Tensor]:
    if backgrounds is None:
        return None
    color_shape = image_dims + (channels,)
    spatial_shape = image_dims + (height, width, channels)
    image_count = math.prod(image_dims)
    if backgrounds.shape in (color_shape, (image_count, channels)):
        backgrounds = backgrounds.reshape(color_shape)
    elif backgrounds.shape in (
        spatial_shape,
        (image_count, height, width, channels),
    ):
        backgrounds = backgrounds.reshape(spatial_shape)
    else:
        raise ValueError(
            f"backgrounds must have shape {color_shape} or {spatial_shape} "
            f"(or flattened image dimensions); got {tuple(backgrounds.shape)}"
        )
    if backgrounds.device != reference.device or backgrounds.dtype != reference.dtype:
        raise ValueError("backgrounds must match the colors' device and dtype")
    return backgrounds.contiguous()
