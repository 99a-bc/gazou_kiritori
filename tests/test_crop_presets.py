import unittest
from unittest.mock import patch

import gazou_kiritori as application
from PyQt6.QtCore import QRect, QSettings

from app_settings import AUTO_APPROXIMATE_CROP_KEY, CROP_PRESETS_KEY, StartupSettings
from app_settings import read_crop_presets, write_crop_presets
from crop_presets import DEFAULT_CROP_PRESETS, MAX_PRESET_DIMENSION, CropPresets
from tests.helpers import create_test_image, get_qapplication, temporary_directory


class CropPresetTests(unittest.TestCase):
    def test_defaults_order_and_explicitly_empty_list(self):
        self.assertEqual(CropPresets().sizes, (
            (512, 512), (768, 512), (512, 768),
            (640, 640), (896, 640), (640, 896),
            (768, 768), (1024, 768), (768, 1024),
            (896, 896), (1152, 896), (896, 1152),
            (1024, 1024), (1216, 832), (832, 1216),
            (1536, 1536), (1536, 1024), (1024, 1536),
        ))
        presets = CropPresets(((640, 480), (800, 600)))
        presets.move(0, 1)
        self.assertEqual(presets.sizes, ((800, 600), (640, 480)))
        presets.delete(0)
        presets.delete(0)
        self.assertEqual(presets.sizes, ())
        presets.reset()
        self.assertEqual(presets.sizes, DEFAULT_CROP_PRESETS)

    def test_rejected_changes_are_atomic_and_reverse_dimensions_are_distinct(self):
        presets = CropPresets(((4, 5),))
        presets.add((5, 4))
        presets.edit(1, (5, 4))
        expected = ((4, 5), (5, 4))
        for invalid in ((4, 5), (0, 5), (5, -1), (5, True), (4.0, 5),
                        (MAX_PRESET_DIMENSION + 1, 1), (5,), ('5', 4)):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                presets.add(invalid)
        with self.assertRaises(ValueError):
            presets.edit(1, (4, 5))
        with self.assertRaises(IndexError):
            presets.move(0, 2)
        self.assertEqual(presets.sizes, expected)
        presets.edit(1, (MAX_PRESET_DIMENSION, 1))
        self.assertEqual(presets.sizes[-1], (MAX_PRESET_DIMENSION, 1))

    def test_settings_restore_order_empty_and_auto_preference_without_affecting_other_keys(self):
        with temporary_directory() as root:
            path = str(root / 'settings.ini')
            settings = QSettings(path, QSettings.Format.IniFormat)
            self.assertEqual(read_crop_presets(settings).sizes, DEFAULT_CROP_PRESETS)
            self.assertFalse(settings.contains(CROP_PRESETS_KEY))
            self.assertFalse(StartupSettings.read(settings).auto_approximate_crop)
            settings.setValue(AUTO_APPROXIMATE_CROP_KEY, True)
            settings.setValue('unrelated', 'keep')
            for values in (DEFAULT_CROP_PRESETS[-6:], ((640, 480), (320, 200)), ()):
                write_crop_presets(settings, CropPresets(values))
                settings.sync()
                restored = QSettings(path, QSettings.Format.IniFormat)
                self.assertEqual(read_crop_presets(restored).sizes, values)
                self.assertTrue(StartupSettings.read(restored).auto_approximate_crop)
                self.assertEqual(restored.value('unrelated'), 'keep')

    def test_invalid_settings_fall_back_without_rewriting_the_ini(self):
        with temporary_directory() as root:
            path = root / 'settings.ini'
            settings = QSettings(str(path), QSettings.Format.IniFormat)
            settings.setValue('custom_size', '640x480')  # No such legacy key is read by v1.3.0.
            for invalid in ('!', 'null', '{}', '[[0,2]]', '[[true,2]]', '[[2,2],[2,2]]'):
                settings.setValue(CROP_PRESETS_KEY, invalid)
                settings.sync()
                before = path.read_bytes()
                self.assertEqual(read_crop_presets(settings).sizes, DEFAULT_CROP_PRESETS)
                self.assertEqual(path.read_bytes(), before)

    def test_fixed_operations_and_registry_mutations_do_not_change_each_other(self):
        get_qapplication()
        with temporary_directory() as root:
            photo = create_test_image(root / 'photo.png', size=(12, 10))
            with patch.object(application, '__file__', str(root / 'gazou_kiritori.py')):
                window = application.CropperApp()
            try:
                self.assertTrue(window.open_image_from_path(str(photo)))
                presets = window.crop_presets
                window.label.drag_rect_img = QRect(1, 2, 4, 5)
                window.pin_current_rect()
                window.nudge_edge('right', 1)
                window.unfix_fixed_mode()
                window._on_crop_size_inline_confirmed(1024, 1024)
                self.assertEqual(presets.sizes, DEFAULT_CROP_PRESETS)
                self.assertFalse(window.settings.contains(CROP_PRESETS_KEY))
                snapshot = window._crop_state.snapshot
                presets.edit(0, (9, 7))
                presets.delete(1)
                presets.reset()
                self.assertEqual(window._crop_state.snapshot, snapshot)
            finally:
                window.close()
