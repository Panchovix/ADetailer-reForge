import math

import numpy as np


def dynamic_denoise_strength(
    denoise_power: float,
    denoise_strength: float,
    bbox: tuple[int, int, int, int],
    image_size: tuple[int, int],
) -> float:
    assert len(bbox) == 4

    if np.isclose(denoise_power, 0.0) or len(bbox) != 4:
        return denoise_strength

    width, height = image_size

    image_pixels = width * height
    bbox_pixels = (bbox[2] - bbox[0]) * (bbox[3] - bbox[1])

    normalized_area = bbox_pixels / image_pixels
    denoise_modifier = (1.0 - normalized_area) ** denoise_power

    return denoise_strength * denoise_modifier


class OptimalCropSize:

    @staticmethod
    def _round(v: float) -> int:
        return max(64, round(v / 64.0) * 64)

    @staticmethod
    def _bbox_dims(bbox: tuple[int, int, int, int]) -> tuple[float, float] | None:
        assert len(bbox) == 4

        bbox_width = float(bbox[2] - bbox[0])
        bbox_height = float(bbox[3] - bbox[1])
        if bbox_width <= 0 or bbox_height <= 0:
            return None
        return bbox_width, bbox_height

    @staticmethod
    def strict(bbox: tuple[int, int, int, int], target: int = 1024 * 1024) -> tuple[int, int]:
        dims = OptimalCropSize._bbox_dims(bbox)
        target_area = max(64 * 64, int(target))
        if dims is None:
            side = OptimalCropSize._round(math.sqrt(target_area))
            return side, side

        bbox_width, bbox_height = dims
        bbox_aspect_ratio = bbox_width / bbox_height

        w = math.sqrt(target_area * bbox_aspect_ratio)
        h = w / bbox_aspect_ratio

        return OptimalCropSize._round(w), OptimalCropSize._round(h)

    @staticmethod
    def free(
        inpaint_width: int, inpaint_height: int, bbox: tuple[int, int, int, int]
    ) -> tuple[int, int]:
        dims = OptimalCropSize._bbox_dims(bbox)
        if dims is None:
            return OptimalCropSize._round(inpaint_width), OptimalCropSize._round(inpaint_height)

        bbox_width, bbox_height = dims
        bbox_aspect_ratio = bbox_width / bbox_height

        target = max(64 * 64, inpaint_width * inpaint_height)
        w = math.sqrt(target * bbox_aspect_ratio)
        h = w / bbox_aspect_ratio

        return OptimalCropSize._round(w), OptimalCropSize._round(h)
