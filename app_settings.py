"""Read the startup settings stored in the portable INI."""

from dataclasses import dataclass

from PyQt6.QtCore import QSettings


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
        )
