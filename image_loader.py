"""Editable image decoding and provenance independent of the window and cache."""

from collections.abc import Callable
from typing import NamedTuple

from PIL import Image

from image_save import CopySource, SourceGeneration, load_copy_source


class EditableSource(NamedTuple):
    image: Image.Image
    copy_source: CopySource | None
    generation: SourceGeneration | None

    def working_copy(self) -> Image.Image:
        if self.image.mode in ("P", "PA"):
            return self.image.convert("RGBA")
        return self.image.copy()


def read_editable_source(
    path: str,
    *,
    physical: bool,
    open_image: Callable[[str], Image.Image],
) -> EditableSource:
    generation = SourceGeneration.for_physical_path(path) if physical else None
    captured = load_copy_source(path) if physical else None
    image, copy_source = captured if captured is not None else (open_image(path), None)
    return EditableSource(image, copy_source, generation)
