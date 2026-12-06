import unittest

from PyQt6 import QtCore, QtTest

from tests.test_crop_preset_panel import shown_window


class CropPanelVisibilityTests(unittest.TestCase):
    def test_preset_button_fits_usable_screen_on_open_and_maximize(self):
        with shown_window() as (window, _):
            available = window.screen().availableGeometry()
            window.move(available.topLeft())
            for maximized in (False, True):
                with self.subTest(maximized=maximized):
                    if maximized:
                        window.showMaximized()
                    else:
                        window.resize(1000, 700)
                    QtTest.QTest.qWait(140)
                    button = window.btn_crop_presets
                    self.assertTrue(available.contains(QtCore.QRect(button.mapToGlobal(QtCore.QPoint()), button.size())))
                    self.assertEqual(button.size(), window.btn_bg_remove.size())

    def test_preview_keeps_its_size_when_scrolling_and_opening_the_overlay(self):
        with shown_window() as (window, _):
            window.resize(1000, 680)
            QtTest.QTest.qWait(140)
            sidebar = window.crop_sidebar
            bar = sidebar.verticalScrollBar()
            self.assertGreater(bar.maximum(), 0)
            self.assertEqual(bar.value(), bar.maximum())
            preview = window.preview_label
            full_size = preview.size()
            self.assertEqual(full_size.width(), full_size.height())

            bar.setValue(bar.minimum())
            self.assertEqual(preview.size(), full_size)
            viewport = sidebar.viewport()
            self.assertTrue(viewport.rect().contains(preview.mapTo(viewport, preview.rect().topLeft())))
            bar.setValue(bar.maximum())
            window.btn_crop_presets.click()
            self.assertEqual(bar.value(), bar.maximum())
            self.assertEqual(preview.size(), full_size)
            self.assertEqual(window.crop_preset_panel.geometry(), window.crop_controls.rect())
