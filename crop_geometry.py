"""Coordinate geometry shared by the Qt adapter and image-space crops."""

from dataclasses import dataclass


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

    def as_tuple(self) -> tuple[int, int, int, int]:
        return self.left, self.top, self.right, self.bottom
