"""Read the startup settings stored in the portable INI."""

from dataclasses import dataclass
import json

from PyQt6.QtCore import QSettings

from crop_presets import CropPresets


CROP_PRESETS_KEY = "crop_presets_v1"
AUTO_APPROXIMATE_CROP_KEY = "auto_approximate_crop"


def read_crop_presets(settings: QSettings) -> CropPresets:
    stored = settings.value(CROP_PRESETS_KEY)
    if isinstance(stored, str):
        try:
            sizes = json.loads(stored)
            if isinstance(sizes, list):
                return CropPresets(sizes)
        except (ValueError, RecursionError):
            pass
    return CropPresets()


def write_crop_presets(settings: QSettings, presets: CropPresets) -> None:
    settings.setValue(CROP_PRESETS_KEY, json.dumps(presets.sizes, separators=(",", ":")))


@dataclass(frozen=True)
class StartupSettings:
    overwrite_mode: bool
    show_save_dialog_on_load: bool
    save_dest_mode: str
    save_custom_dir: str
    thumb_scroll_step: int
    hq_zoom: bool
    thumb_loop_enabled: bool
    constrain_crop_to_image: bool
    alpha_output_format: str
    auto_approximate_crop: bool = False

    @classmethod
    def read(cls, settings: QSettings) -> "StartupSettings":
        alpha_output_format = settings.value("alpha_output_format", "png", type=str).lower()
        if alpha_output_format not in ("png", "webp"):
            alpha_output_format = "png"
        return cls(
            overwrite_mode=settings.value("overwrite_mode", False, type=bool),
            show_save_dialog_on_load=settings.value("show_save_dialog_on_load", False, type=bool),
            save_dest_mode=str(settings.value("save_dest_mode", "same")),
            save_custom_dir=settings.value("save_custom_dir", "", type=str),
            thumb_scroll_step=settings.value("thumb_scroll_step", 50, type=int),
            hq_zoom=settings.value("hq_zoom", False, type=bool),
            thumb_loop_enabled=settings.value("thumb_loop_enabled", False, type=bool),
            constrain_crop_to_image=settings.value("constrain_crop_to_image", False, type=bool),
            alpha_output_format=alpha_output_format,
            auto_approximate_crop=settings.value(AUTO_APPROXIMATE_CROP_KEY, False, type=bool),
        )
