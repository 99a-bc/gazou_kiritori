"""Image-space crop state shared by the main window and its input widget."""

from dataclasses import dataclass, replace

from crop_geometry import CropBox


@dataclass(frozen=True)
class CropSnapshot:
    draft: CropBox | None = None
    confirmed: CropBox | None = None
    fixed: CropBox | None = None
    carry: CropBox | None = None
    fixed_mode: bool = False

    def selection_for_save(self) -> CropBox | None:
        """Fixed selection has priority, followed by the committed free selection."""
        return self.fixed if self.fixed is not None else self.confirmed


class CropState:
    def __init__(self) -> None:
        self._snapshot = CropSnapshot()

    @property
    def snapshot(self) -> CropSnapshot:
        return self._snapshot

    def update(self, **changes) -> None:
        """Publish one transition without mutating previous snapshots."""
        self._snapshot = replace(self._snapshot, **changes)
