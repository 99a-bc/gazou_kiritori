"""Selection rules independent of Qt indexes and view operations."""

from collections.abc import Callable


class FolderHistory:
    def __init__(self) -> None:
        self._entries: list[str] = []
        self._position = -1

    @property
    def position(self) -> int:
        return self._position

    @property
    def current(self) -> str:
        return self._entries[self._position]

    @property
    def can_go_back(self) -> bool:
        return self._position > 0

    @property
    def can_go_forward(self) -> bool:
        return 0 <= self._position < len(self._entries) - 1

    def visit(self, path: str, normalize: Callable[[str], str]) -> bool:
        """Visit one location, discarding any forward entries and contiguous duplicates."""
        if self.can_go_forward:
            del self._entries[self._position + 1:]
        key = normalize(path)
        added = not self._entries or normalize(self._entries[-1]) != key
        if added:
            self._entries.append(path)
        self._position = len(self._entries) - 1
        return added

    def move(self, delta: int) -> bool:
        position = self._position + delta
        if not 0 <= position < len(self._entries):
            return False
        self._position = position
        return True


def adjacent_thumbnail_row(
    current_row: int | None, count: int, delta: int, *, loop: bool,
) -> int | None:
    if count <= 0:
        return None
    row = 0 if current_row is None else current_row
    if row < 0:
        return None

    target = row + delta
    if loop:
        if target < 0:
            return count - 1
        if target >= count:
            return 0
        return target

    target = max(0, min(count - 1, target))
    return None if target == row else target
