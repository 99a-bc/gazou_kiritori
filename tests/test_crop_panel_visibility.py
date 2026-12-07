import unittest

from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from tests.test_crop_preset_panel import shown_window


class CropPanelVisibilityTests(unittest.TestCase):
    def test_open_panel_keeps_sidebar_anchored_and_restores_scrolling_on_close(self):
        with shown_window() as (window, _):
            sidebar = window.crop_sidebar
            bar = sidebar.verticalScrollBar()
            panel = window.crop_preset_panel
            window.resize(1000, 680)
            QtTest.QTest.qWait(140)
            self.assertGreater(bar.maximum(), 0)

            def wheel_up():
                viewport = sidebar.viewport()
                local = viewport.rect().center()
                wheel = QtGui.QWheelEvent(
                    QtCore.QPointF(local), QtCore.QPointF(viewport.mapToGlobal(local)),
                    QtCore.QPoint(), QtCore.QPoint(0, 120), QtCore.Qt.MouseButton.NoButton,
                    QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False,
                )
                QtCore.QCoreApplication.sendEvent(viewport, wheel)

            def assert_controls_visible():
                self.assertEqual(bar.value(), bar.maximum())
                for button in (panel.close_button, panel.add_button, panel.mode_button, panel.reset_button):
                    self.assertEqual(button.visibleRegion().boundingRect(), button.rect())

            window.btn_crop_presets.click()
            assert_controls_visible()
            wheel_up()
            assert_controls_visible()
            self.assertFalse(bar.isEnabled())
            QtTest.QTest.keyClick(sidebar, QtCore.Qt.Key.Key_PageUp)
            bar.triggerAction(QtWidgets.QAbstractSlider.SliderAction.SliderToMinimum)
            assert_controls_visible()
            bar.setValue(0)
            assert_controls_visible()

            window.resize(1000, 360)
            QtTest.QTest.qWait(140)
            assert_controls_visible()
            window.resize(1500, 1200)
            QtTest.QTest.qWait(140)
            self.assertFalse(bar.isVisible())
            assert_controls_visible()
            window.resize(1000, 580)
            QtTest.QTest.qWait(140)
            assert_controls_visible()

            QtTest.QTest.keyClick(panel.close_button, QtCore.Qt.Key.Key_Escape)
            self.assertFalse(panel.isVisible())
            self.assertTrue(bar.isEnabled())
            wheel_up()
            self.assertLess(bar.value(), bar.maximum())
            bar.setValue(0)
            window.btn_crop_presets.click()
            assert_controls_visible()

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
                    self.assertEqual(button.visibleRegion().boundingRect(), button.rect())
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

    def test_sidebar_scrollbar_is_hidden_when_the_column_fits(self):
        with shown_window() as (window, _):
            sidebar = window.crop_sidebar
            bar = sidebar.verticalScrollBar()
            window.resize(1500, 1200)
            QtTest.QTest.qWait(140)
            self.assertEqual(bar.maximum(), 0)
            self.assertFalse(bar.isVisible())
            self.assertEqual(sidebar.minimumWidth(), sidebar.widget().minimumSizeHint().width())
            self.assertEqual(window.preview_label.visibleRegion().boundingRect(), window.preview_label.rect())
            self.assertEqual(window.btn_crop_presets.visibleRegion().boundingRect(), window.btn_crop_presets.rect())

            window.resize(1000, 680)
            QtTest.QTest.qWait(140)
            self.assertTrue(bar.isVisible())
            self.assertEqual(bar.value(), bar.maximum())
            self.assertEqual(window.btn_crop_presets.visibleRegion().boundingRect(), window.btn_crop_presets.rect())

    def test_preset_list_wheel_does_not_scroll_the_sidebar(self):
        with shown_window() as (window, _):
            window.resize(1000, 680)
            QtTest.QTest.qWait(140)
            window.btn_crop_presets.click()
            panel = window.crop_preset_panel
            bar = window.crop_sidebar.verticalScrollBar()
            before = bar.value()
            self.assertGreater(before, 0)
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

            wheel_over_list(120)
            self.assertEqual(bar.value(), before)
            header = panel.rect().topLeft()
            edge_event = QtGui.QWheelEvent(
                QtCore.QPointF(header), QtCore.QPointF(panel.mapToGlobal(header)),
                QtCore.QPoint(), QtCore.QPoint(0, 120), QtCore.Qt.MouseButton.NoButton,
                QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False,
            )
            QtCore.QCoreApplication.sendEvent(panel, edge_event)
            self.assertTrue(edge_event.isAccepted())
            grid_bar = panel.grid.verticalScrollBar()
            self.assertEqual(grid_bar.value(), 0)
            wheel_over_list(-120)
            self.assertGreater(grid_bar.value(), 0)
            self.assertEqual(bar.value(), before)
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
            self.assertEqual(bar.value(), before)
