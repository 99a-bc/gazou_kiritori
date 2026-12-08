import unittest

from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from tests.test_crop_preset_panel import shown_window


class CropPanelVisibilityTests(unittest.TestCase):
    def test_preview_and_controls_share_a_fixed_column(self):
        with shown_window() as (window, _):
            window.resize(1920, 1080)
            QtTest.QTest.qWait(140)
            preview = window.preview_label
            parent = preview.parentWidget()
            while parent is not None:
                self.assertNotIsInstance(parent, QtWidgets.QAbstractScrollArea)
                parent = parent.parentWidget()
            self.assertIs(window.preview_area.parentWidget(), window.crop_controls.parentWidget())
            self.assertEqual(preview.width(), preview.height())
            for widget in (preview, window.btn_crop_presets):
                self.assertEqual(widget.visibleRegion().boundingRect(), widget.rect())
            self.assertEqual(window.btn_crop_presets.size(), window.btn_bg_remove.size())
            size = preview.size()
            window.btn_crop_presets.click()
            self.assertEqual(window.crop_preset_panel.geometry(), window.crop_controls.rect())
            self.assertEqual(preview.size(), size)

    def test_wheel_scrolls_preset_list_and_keeps_management_buttons_visible(self):
        with shown_window() as (window, _):
            window.resize(1600, 900)
            QtTest.QTest.qWait(140)
            window.btn_crop_presets.click()
            panel = window.crop_preset_panel
            self.assertEqual(panel.grid.count(), 18)

            def wheel_over_list(delta):
                viewport = panel.grid.viewport()
                global_pos = viewport.mapToGlobal(viewport.rect().center())
                handle = window.windowHandle()
                event = QtGui.QWheelEvent(
                    QtCore.QPointF(handle.mapFromGlobal(global_pos)), QtCore.QPointF(global_pos),
                    QtCore.QPoint(), QtCore.QPoint(0, delta), QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False,
                )
                QtCore.QCoreApplication.sendEvent(handle, event)

            grid_bar = panel.grid.verticalScrollBar()
            self.assertEqual(grid_bar.value(), 0)
            wheel_over_list(-120)
            self.assertGreater(grid_bar.value(), 0)
            grid_bar.setValue(grid_bar.maximum())
            for button in (panel.close_button, panel.add_button, panel.mode_button, panel.reset_button):
                self.assertEqual(button.visibleRegion().boundingRect(), button.rect())

            for size in range(300, 330):
                window.crop_presets.add((size, size))
            panel.close_panel()
            window.btn_crop_presets.click()
            QtTest.QTest.qWait(80)
            panel.grid.scrollToTop()
            self.assertEqual(grid_bar.value(), 0)
            wheel_over_list(-120)
            self.assertGreater(grid_bar.value(), 0)
