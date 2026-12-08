"""Select a preset crop in image coordinates using exact overlap comparisons."""

from collections.abc import Iterable

from crop_geometry import CropBox
from crop_presets import PresetSize


def approximate_crop(
    source: CropBox, image_size: tuple[int, int], constrain: bool,
    presets: Iterable[PresetSize],
) -> CropBox | None:
    source_width = source.right - source.left
    source_height = source.bottom - source.top
    if source_width <= 0 or source_height <= 0:
        return None
    source_area = source_width * source_height
    center_x, center_y = source.left + source.right, source.top + source.bottom
    image_width, image_height = image_size
    bounds = CropBox.from_size(0, 0, *image_size)
    best = None
    best_intersection, best_union, best_distance = 0, 1, 0

    for width, height in presets:
        if constrain and (width > image_width or height > image_height):
            continue
        candidate = CropBox.from_size((center_x - width) // 2, (center_y - height) // 2, width, height)
        if constrain:
            candidate = candidate.fit_preserving_size(bounds)

        overlap_width = max(0, min(source.right, candidate.right) - max(source.left, candidate.left))
        overlap_height = max(0, min(source.bottom, candidate.bottom) - max(source.top, candidate.top))
        intersection = overlap_width * overlap_height
        union = source_area + width * height - intersection
        dx = candidate.left + candidate.right - center_x
        dy = candidate.top + candidate.bottom - center_y
        distance = dx * dx + dy * dy
        iou_order = intersection * best_union - best_intersection * union
        if best is None or iou_order > 0 or (iou_order == 0 and distance < best_distance):
            best = candidate
            best_intersection, best_union, best_distance = intersection, union, distance

    return best
