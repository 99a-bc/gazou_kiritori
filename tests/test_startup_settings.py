"""Portable INI compatibility and its projection onto the existing widgets."""

import os
import unittest
from unittest.mock import patch

import gazou_kiritori as application
from PyQt6.QtCore import QSettings

from tests.helpers import get_qapplication, temporary_directory


def settings_at(path):
    return QSettings(str(path), QSettings.Format.IniFormat)


class StartupSettingsTests(unittest.TestCase):
    def test_defaults_and_invalid_values_match_legacy_ini_semantics(self):
        with temporary_directory() as root:
            settings = settings_at(root / "settings.ini")
            defaults = application.StartupSettings.read(settings)
            self.assertEqual(defaults, application.StartupSettings(
                False, False, "same", "", 50, False, False, False, "png",
            ))
            settings.setValue("alpha_output_format", "unrecognized")
            settings.setValue("save_dest_mode", "unrecognized")
            settings.sync()
            loaded = application.StartupSettings.read(settings_at(root / "settings.ini"))
            self.assertEqual(loaded.alpha_output_format, "png")
            self.assertEqual(loaded.save_dest_mode, "unrecognized")

    def test_round_trip_restores_effective_destination_and_widget_toggles(self):
        get_qapplication()
        with temporary_directory() as root:
            ini = root / "config" / "settings.ini"
            ini.parent.mkdir()
            custom = root / "出力"
            custom.mkdir()
            settings = settings_at(ini)
            for key, value in {
                "save_dest_mode": "custom",
                "save_custom_dir": str(custom),
                "overwrite_mode": True,
                "alpha_output_format": "WEBP",
                "thumb_loop_enabled": True,
                "constrain_crop_to_image": True,
            }.items():
                settings.setValue(key, value)
            settings.sync()

            with (
                patch.object(application, "__file__", str(root / "gazou_kiritori.py")),
                patch.dict(os.environ, {
                    "HF_HOME": str(root / "hf_home"),
                    "HF_HUB_OFFLINE": "1",
                    "TRANSFORMERS_OFFLINE": "1",
                }),
            ):
                first = application.CropperApp()
                try:
                    self.assertTrue(first.rad_dest_custom_quick.isChecked())
                    self.assertTrue(first.btn_dest_browse_quick.isEnabled())
                    self.assertEqual(first._effective_save_folder(), str(custom))
                    self.assertTrue(first.rad_ow_quick.isChecked())
                    self.assertTrue(first.chk_constrain_crop_quick.isChecked())
                    self.assertTrue(first.btn_nav_loop.isChecked())
                    self.assertEqual(first.alpha_output_format, "webp")

                    first.rad_dest_same_quick.setChecked(True)
                    first.chk_constrain_crop_quick.setChecked(False)
                    first.btn_nav_loop.setChecked(False)
                    first.settings.sync()
                finally:
                    first.close()

                second = application.CropperApp()
                try:
                    self.assertTrue(second.rad_dest_same_quick.isChecked())
                    self.assertFalse(second.btn_dest_browse_quick.isEnabled())
                    self.assertEqual(second.save_folder, "")
                    self.assertEqual(second.save_custom_dir, str(custom))
                    self.assertFalse(second.chk_constrain_crop_quick.isChecked())
                    self.assertFalse(second.btn_nav_loop.isChecked())
                    self.assertTrue(second.rad_ow_quick.isChecked())
                finally:
                    second.close()
