"""Coordinate geometry shared by the Qt adapter and image-space crops."""

from dataclasses import dataclass
from typing import Literal


CropTransform = Literal["flip_h", "flip_v", "rot_left_90", "rot_right_90"]


@dataclass(frozen=True)
class ViewTransform:
    image_size: tuple[int, int]
    scaled_size: tuple[int, int]
    label_origin: tuple[int, int]
    viewport_origin: tuple[int, int]

    def image_to_label(self, x: float, y: float) -> tuple[int, int]:
        width, height = self.image_size
        scaled_width, scaled_height = self.scaled_size
        left, top = self.label_origin
        pan_x, pan_y = self.viewport_origin
        px = float(x) * (scaled_width / float(width))
        py = float(y) * (scaled_height / float(height))
        return round((px - pan_x) + left), round((py - pan_y) + top)

    def label_to_image(self, x: float, y: float) -> tuple[int, int]:
        width, height = self.image_size
        scaled_width, scaled_height = self.scaled_size
        left, top = self.label_origin
        pan_x, pan_y = self.viewport_origin
        px = float(pan_x + (float(x) - left))
        py = float(pan_y + (float(y) - top))
        return round(px * (float(width) / scaled_width)), round(py * (float(height) / scaled_height))


@dataclass(frozen=True)
class CropBox:
    """An image-space box with exclusive right and bottom edges."""

    left: int
    top: int
    right: int
    bottom: int

    @classmethod
    def from_size(cls, x: int, y: int, width: int, height: int) -> "CropBox":
        return cls(x, y, x + width, y + height)

    def clipped_to_image(self, width: int, height: int) -> "CropBox":
        return CropBox(
            max(0, self.left), max(0, self.top),
            min(width, self.right), min(height, self.bottom),
        )

    def fitted_inside(self, bounds: "CropBox") -> tuple["CropBox", bool]:
        """Move an existing selection into bounds, then trim any excess."""
        if self.left == self.right and self.top == self.bottom:
            return self, False
        left, right, clipped_x = _fit_axis(self.left, self.right, bounds.left, bounds.right)
        top, bottom, clipped_y = _fit_axis(self.top, self.bottom, bounds.top, bounds.bottom)
        return CropBox(left, top, right, bottom), clipped_x or clipped_y

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.right, self.bottom

    def fit_preserving_size(self, bounds: "CropBox") -> "CropBox":
        """Keep a fixed crop inside each fitting axis and covering each oversized axis."""
        width = self.right - self.left
        height = self.bottom - self.top
        if width <= 0 or height <= 0:
            return self
        left = _fit_fixed_start(self.left, width, bounds.left, bounds.right)
        top = _fit_fixed_start(self.top, height, bounds.top, bounds.bottom)
        return CropBox.from_size(left, top, width, height)

    def nudge_edge(
        self, side: str, delta: int, image_size: tuple[int, int] | None,
    ) -> tuple["CropBox", int, int] | None:
        """Move one edge and report the old and new boundary pixel for the counter."""
        left, top, right, bottom = self.as_tuple()
        # The inclusive Qt edge rule leaves one pixel between opposing edges.
        # In a half-open box this is a minimum width or height of two.
        if side == "top":
            old = top
            top = min(top + delta, bottom - 2)
            if image_size is not None:
                top = max(0, top)
            new = top
        elif side == "bottom":
            old = bottom - 1
            bottom = max(bottom + delta, top + 2)
            if image_size is not None:
                bottom = min(image_size[1], bottom)
            new = bottom - 1
        elif side == "left":
            old = left
            left = min(left + delta, right - 2)
            if image_size is not None:
                left = max(0, left)
            new = left
        elif side == "right":
            old = right - 1
            right = max(right + delta, left + 2)
            if image_size is not None:
                right = min(image_size[0], right)
            new = right - 1
        else:
            return None
        return CropBox(left, top, right, bottom), old, new

    def transformed(self, operation: CropTransform, image_size: tuple[int, int]) -> "CropBox | None":
        width, height = image_size
        left, top, right, bottom = self.as_tuple()
        if operation in ("rot_left_90", "rot_right_90"):
            # The rotation path normalized QRect before transforming its box.
            left, right = sorted((left, right))
            top, bottom = sorted((top, bottom))
        if left >= right or top >= bottom:
            return None
        if operation == "flip_h":
            return CropBox(width - right, top, width - left, bottom)
        if operation == "flip_v":
            return CropBox(left, height - bottom, right, height - top)
        if operation == "rot_left_90":
            return CropBox(top, width - right, bottom, width - left)
        if operation == "rot_right_90":
            return CropBox(height - bottom, left, height - top, right)
        raise ValueError(f"Unknown crop transform: {operation}")


def _fit_axis(start: int, end: int, lower: int, upper: int) -> tuple[int, int, bool]:
    shift = max(0, lower - start)
    start, end = start + shift, end + shift
    shift = max(0, end - upper)
    start, end = start - shift, end - shift
    fitted_start, fitted_end = max(start, lower), min(end, upper)
    clipped = (fitted_start, fitted_end) != (start, end)
    return fitted_start, max(fitted_end, fitted_start + 1), clipped


def _fit_fixed_start(start: int, size: int, lower: int, upper: int) -> int:
    aligned_end = upper - size
    return min(max(start, min(lower, aligned_end)), max(lower, aligned_end))
