"""QRect compatibility at the boundary of image-space crop state."""

from PyQt6.QtCore import QRect

from crop_geometry import CropBox


def image_box(rect: QRect | None) -> CropBox | None:
    return CropBox.from_size(*rect.getRect()) if rect is not None else None


def image_qrect(box: CropBox | None) -> QRect | None:
    if box is None:
        return None
    return QRect(box.left, box.top, box.right - box.left, box.bottom - box.top)


class CropRectProjection:
    """Project legacy QRect attributes onto the shared crop state."""

    def __init__(self, field: str) -> None:
        self.field = field

    def __get__(self, widget, owner=None):
        if widget is None:
            return self
        return image_qrect(getattr(widget._crop_state.snapshot, self.field))

    def __set__(self, widget, rect: QRect | None) -> None:
        widget._crop_state.restore_projection(self.field, image_box(rect))
