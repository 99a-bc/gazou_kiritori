"""Selection rules independent of Qt indexes and view operations."""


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
