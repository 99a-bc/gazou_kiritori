"""Image-space crop state shared by the main window and its input widget."""

from dataclasses import dataclass, replace

from crop_geometry import CropBox, CropTransform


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

    def _publish(self, **changes) -> None:
        """Publish one transition without mutating previous snapshots."""
        self._snapshot = replace(self._snapshot, **changes)

    def restore_projection(self, field: str, value: CropBox | bool | None) -> None:
        """Compatibility for callers initializing an existing QRect projection."""
        self._publish(**{field: value})

    def pin(self, box: CropBox) -> None:
        self._publish(fixed_mode=True, fixed=box, carry=box, confirmed=box)

    def edit_box(
        self, box: CropBox | None, *, fixed: bool = False, confirm: bool = False,
        remember: bool = False,
    ) -> None:
        """Publish an edit candidate and optionally advance the confirmed selection."""
        changes = {"fixed" if fixed else "draft": box}
        if confirm:
            changes["confirmed"] = box
        if remember:
            changes["carry"] = box
        self._publish(**changes)

    def confirm_selection(self, box: CropBox | None) -> None:
        self._publish(confirmed=box)

    def remember_fixed(self) -> None:
        snapshot = self.snapshot
        if snapshot.fixed_mode and snapshot.fixed is not None:
            self._publish(carry=snapshot.fixed)

    def start_fixed(self, box: CropBox) -> None:
        self._publish(fixed_mode=True, fixed=box)

    def enable_fixed_mode(self) -> None:
        self._publish(fixed_mode=True)

    def lock_aspect(self, box: CropBox) -> None:
        self._publish(fixed_mode=True, fixed=box, draft=None, confirmed=box)

    def release_fixed(self, *, keep_selection: bool) -> None:
        if keep_selection:
            box = self.snapshot.fixed
            self._publish(fixed_mode=False, fixed=None, draft=box, confirmed=box)
        else:
            self._publish(fixed_mode=False, fixed=None)

    def clear_fixed(self) -> None:
        self._publish(fixed_mode=False, fixed=None, carry=None)

    def leave_fixed_mode(self) -> None:
        self._publish(fixed_mode=False, fixed=None)

    def cancel(self) -> None:
        self._snapshot = CropSnapshot()

    def restore_selection(self, box: CropBox, *, fixed: bool, remember: bool = False) -> None:
        """Restore a saved image-space selection without applying edit constraints again."""
        if fixed:
            if remember:
                self._publish(fixed_mode=True, fixed=box, carry=box)
            else:
                self._publish(fixed_mode=True, fixed=box)
        else:
            self._publish(draft=box, confirmed=box)

    def cover_new_image(self, box: CropBox) -> None:
        """Cover an image trimmed by a pixel operation while keeping navigation carry."""
        if self.snapshot.fixed_mode:
            self._publish(fixed=box, draft=None, confirmed=box)
        else:
            self._publish(draft=box, fixed=None, confirmed=box)

    def apply_nudge(self, box: CropBox, *, fixed: bool) -> None:
        self.edit_box(box, fixed=fixed, confirm=True)

    def confirm_adjustment(self, box: CropBox, *, fixed: bool) -> None:
        if fixed:
            self._publish(confirmed=box, carry=box)
        else:
            self._publish(confirmed=box)

    def transform_current(self, operation: CropTransform, image_size: tuple[int, int]) -> None:
        """Transform the current selection while preserving the next-image reference."""
        fixed = self.snapshot.fixed
        if fixed is not None:
            fixed = fixed.transformed(operation, image_size)
        if fixed is not None:
            self._publish(fixed=fixed, draft=None, confirmed=fixed)
            return

        draft = self.snapshot.draft
        if draft is not None:
            draft = draft.transformed(operation, image_size)
        confirmed = draft
        if confirmed is None and self.snapshot.confirmed is not None:
            confirmed = self.snapshot.confirmed.transformed(operation, image_size)
        self._publish(fixed=None, draft=draft, confirmed=confirmed)
