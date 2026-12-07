"""Ordered fixed-size presets, independent of the active crop and of Qt."""

from collections.abc import Iterable


PresetSize = tuple[int, int]
DEFAULT_CROP_PRESETS: tuple[PresetSize, ...] = (
    (512, 512), (768, 512), (512, 768),
    (640, 640), (896, 640), (640, 896),
    (768, 768), (1024, 768), (768, 1024),
    (896, 896), (1152, 896), (896, 1152),
    (1024, 1024), (1216, 832), (832, 1216),
    (1536, 1536), (1536, 1024), (1024, 1536),
)
# Leave headroom for zoomed coordinates in Qt's signed integer geometry.
MAX_PRESET_DIMENSION = 32767


def validate_preset_size(size: object) -> PresetSize:
    if not isinstance(size, (tuple, list)) or len(size) != 2:
        raise ValueError("幅と高さを指定してください。")
    width, height = size
    if not all(type(value) is int and 1 <= value <= MAX_PRESET_DIMENSION for value in size):
        raise ValueError(f"幅と高さは1〜{MAX_PRESET_DIMENSION}の整数で指定してください。")
    return width, height


class CropPresets:
    def __init__(self, sizes: Iterable[PresetSize] = DEFAULT_CROP_PRESETS) -> None:
        self._sizes = [validate_preset_size(size) for size in sizes]
        if len(set(self._sizes)) != len(self._sizes):
            raise ValueError("同じ幅と高さのサイズがすでに登録されています。")

    @property
    def sizes(self) -> tuple[PresetSize, ...]:
        return tuple(self._sizes)

    def add(self, size: PresetSize) -> None:
        self._sizes.append(self._validate_unique(size))

    def edit(self, index: int, size: PresetSize) -> None:
        self._sizes[index] = self._validate_unique(size, self._sizes[index])

    def delete(self, index: int) -> None:
        del self._sizes[index]

    def move(self, source: int, destination: int) -> None:
        if not (0 <= source < len(self._sizes) and 0 <= destination < len(self._sizes)):
            raise IndexError("Preset index out of range")
        self._sizes.insert(destination, self._sizes.pop(source))

    def reset(self) -> None:
        self._sizes[:] = DEFAULT_CROP_PRESETS

    def _validate_unique(self, size: PresetSize, previous: PresetSize | None = None) -> PresetSize:
        size = validate_preset_size(size)
        if size != previous and size in self._sizes:
            raise ValueError("同じ幅と高さのサイズがすでに登録されています。")
        return size
