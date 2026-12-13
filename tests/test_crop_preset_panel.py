from contextlib import contextmanager
import unittest
from unittest.mock import patch

import gazou_kiritori as application
from PIL import Image, ImageDraw
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from app_settings import read_crop_presets
from crop_geometry import CropBox
from crop_presets import DEFAULT_CROP_PRESETS
from tests.helpers import create_test_image, get_qapplication, temporary_directory


@contextmanager
def shown_window(*, with_image=True, image_size=(1200, 800), another_image=False):
    app = get_qapplication()
    with temporary_directory() as root:
        with patch.object(application, '__file__', str(root / 'gazou_kiritori.py')):
            window = application.CropperApp()
        try:
            if with_image:
                photo = create_test_image(root / 'photo.png', size=image_size)
                if another_image:
                    create_test_image(root / 'second.png', size=image_size)
                window.open_image_from_path(str(photo))
            window.show()
            app.processEvents()
            yield window, root
        finally:
            window.close()
            app.processEvents()
            window.deleteLater()
            QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)


class CropPresetPanelTests(unittest.TestCase):
    def test_normal_drag_keeps_cards_in_place_and_edit_drag_persists(self):
        with shown_window() as (window, root):
            window.btn_crop_presets.click()
            panel = window.crop_preset_panel
            grid = panel.grid
            left = QtCore.Qt.MouseButton.LeftButton
            grid.doItemsLayout()
            cells = [grid.visualItemRect(grid.item(i)) for i in range(3)]
            start, end = (cell.center() for cell in cells[:2])
            self.assertEqual(grid.movement(), QtWidgets.QListView.Movement.Static)
            QtTest.QTest.mousePress(grid.viewport(), left, pos=start)
            QtTest.QTest.mouseMove(grid.viewport(), end)
            self.assertEqual([grid.visualItemRect(grid.item(i)) for i in range(3)], cells)
            QtTest.QTest.mouseRelease(grid.viewport(), left, pos=end)
            self.assertTrue(panel.isVisible())
            self.assertIsNone(window._crop_state.snapshot.fixed)
            self.assertEqual(window.crop_presets.sizes, DEFAULT_CROP_PRESETS)

            QtTest.QTest.mouseClick(grid.viewport(), left, pos=start)
            self.assertFalse(panel.isVisible())
            fixed = window._crop_state.snapshot.fixed
            self.assertEqual((fixed.right - fixed.left, fixed.bottom - fixed.top),
                             DEFAULT_CROP_PRESETS[0])

            window.btn_crop_presets.click()
            panel.mode_button.click()
            grid.doItemsLayout()
            start, end = [grid.visualItemRect(grid.item(i)).center() for i in range(2)]
            QtTest.QTest.mousePress(grid.viewport(), left, pos=start)
            QtTest.QTest.mouseMove(grid.viewport(), end)
            QtTest.QTest.mouseRelease(grid.viewport(), left, pos=end)
            reordered = DEFAULT_CROP_PRESETS[:2][::-1] + DEFAULT_CROP_PRESETS[2:]
            self.assertEqual(window.crop_presets.sizes, reordered)
            window.settings.sync()
            window.close()
            with patch.object(application, '__file__', str(root / 'gazou_kiritori.py')):
                reopened = application.CropperApp()
            try:
                self.assertEqual(reopened.crop_presets.sizes, reordered)
            finally:
                reopened.close()
                reopened.deleteLater()

    def test_drag_visuals_follow_the_pointer_and_match_the_drop(self):
        for source, destination in ((0, 1), (1, 0), (0, 3), (0, 17)):
            with self.subTest(source=source, destination=destination), shown_window() as (window, _):
                window.resize(1400, 1050)
                panel = window.crop_preset_panel
                window.btn_crop_presets.click()
                panel.mode_button.click()
                grid = panel.grid
                grid.doItemsLayout()
                left = QtCore.Qt.MouseButton.LeftButton
                cursor = QtCore.Qt.CursorShape
                start_rect = grid.visualItemRect(grid.item(source))
                start = start_rect.center()
                QtTest.QTest.mouseMove(grid.viewport(), start)
                self.assertEqual(grid.viewport().cursor().shape(), cursor.OpenHandCursor)
                QtTest.QTest.mousePress(grid.viewport(), left, pos=start)
                self.assertFalse(grid._ghost.isVisible())
                before = grid.viewport().grab().toImage().pixelColor(start_rect.topLeft() + QtCore.QPoint(14, 12))
                first_move = grid.visualItemRect(grid.item(destination % 6)).center()
                QtTest.QTest.mouseMove(grid.viewport(), first_move)
                self.assertEqual(grid.viewport().cursor().shape(), cursor.ClosedHandCursor)
                self.assertTrue(grid._ghost.isVisible())
                self.assertAlmostEqual(grid._ghost.graphicsEffect().opacity(), 0.75)
                self.assertEqual(grid._ghost.size(), start_rect.size())
                self.assertEqual(grid._ghost.pos() + start - start_rect.topLeft(),
                                 grid.viewport().mapTo(panel, first_move))
                after = grid.viewport().grab().toImage().pixelColor(start_rect.topLeft() + QtCore.QPoint(14, 12))
                self.assertLess(after.value(), before.value())
                if destination == 17:
                    grid.verticalScrollBar().setValue(grid.verticalScrollBar().maximum())
                target = grid.visualItemRect(grid.item(destination))
                end = target.center()
                QtTest.QTest.mouseMove(grid.viewport(), end)
                self.assertEqual(grid.drop_row, destination)
                self.assertTrue(grid._insertion_line.isVisible())
                edge = target.right() if source < destination else target.left()
                self.assertLessEqual(abs(grid._insertion_line.geometry().center().x() - edge), 3)
                QtTest.QTest.mouseRelease(grid.viewport(), left, pos=end)
                expected = list(DEFAULT_CROP_PRESETS)
                expected.insert(destination, expected.pop(source))
                self.assertEqual(window.crop_presets.sizes, tuple(expected))
                self.assertFalse(grid._ghost.isVisible())
                self.assertFalse(grid._insertion_line.isVisible())
                self.assertEqual(grid.dragged_row, -1)
                self.assertFalse(grid._scroll_timer.isActive())

    def test_cancelled_drags_restore_visuals_and_stop_edge_scrolling(self):
        for route in ('escape', 'edit mode', 'outside'):
            with self.subTest(route=route), shown_window() as (window, _):
                panel = window.crop_preset_panel
                window.btn_crop_presets.click()
                panel.mode_button.click()
                grid = panel.grid
                grid.doItemsLayout()
                left = QtCore.Qt.MouseButton.LeftButton
                start = grid.visualItemRect(grid.item(0)).center()
                edge = grid.viewport().rect().bottomRight() - QtCore.QPoint(24, 3)
                QtTest.QTest.mousePress(grid.viewport(), left, pos=start)
                QtTest.QTest.mouseMove(grid.viewport(), edge)
                self.assertTrue(grid._scroll_timer.isActive())
                bar = grid.verticalScrollBar()
                wheel = QtGui.QWheelEvent(
                    QtCore.QPointF(edge), QtCore.QPointF(grid.viewport().mapToGlobal(edge)),
                    QtCore.QPoint(), QtCore.QPoint(0, -120), left,
                    QtCore.Qt.KeyboardModifier.NoModifier, QtCore.Qt.ScrollPhase.NoScrollPhase, False,
                )
                before = bar.value()
                QtWidgets.QApplication.sendEvent(grid.viewport(), wheel)
                self.assertEqual(bar.value(), min(before + 50, bar.maximum()))
                self.assertEqual(grid.drop_row, grid._row_at(edge))
                self.assertTrue(grid._ghost.isVisible())
                before = bar.value()
                QtTest.QTest.qWait(120)
                self.assertGreater(bar.value(), before)
                self.assertEqual(grid.drop_row, grid._row_at(edge))
                if route == 'escape':
                    QtTest.QTest.keyClick(grid, QtCore.Qt.Key.Key_Escape)
                elif route == 'edit mode':
                    panel.mode_button.click()
                else:
                    outside = QtCore.QPoint(-20, edge.y())
                    QtTest.QTest.mouseMove(grid.viewport(), outside)
                    self.assertFalse(grid._insertion_line.isVisible())
                    QtTest.QTest.mouseRelease(grid.viewport(), left, pos=outside)
                self.assertFalse(grid._ghost.isVisible())
                self.assertFalse(grid._insertion_line.isVisible())
                self.assertFalse(grid._scroll_timer.isActive())
                self.assertEqual(grid.dragged_row, -1)
                self.assertNotEqual(grid.viewport().cursor().shape(), QtCore.Qt.CursorShape.ClosedHandCursor)
                self.assertEqual(window.crop_presets.sizes, DEFAULT_CROP_PRESETS)

    def test_overlay_focus_keeps_close_available_to_keyboard(self):
        with shown_window() as (window, _):
            panel = window.crop_preset_panel
            window.btn_crop_presets.setFocus()
            window.btn_crop_presets.click()
            self.assertTrue(panel.hasFocus())
            self.assertFalse(panel.close_button.hasFocus())
            QtTest.QTest.keyClick(panel, QtCore.Qt.Key.Key_Tab)
            self.assertTrue(panel.close_button.hasFocus())
            QtTest.QTest.keyClick(panel.close_button, QtCore.Qt.Key.Key_Space)
            self.assertFalse(panel.isVisible())
            self.assertTrue(window.btn_crop_presets.hasFocus())
            window.btn_crop_presets.click()
            QtTest.QTest.keyClick(panel, QtCore.Qt.Key.Key_Escape)
            self.assertFalse(panel.isVisible())

    def test_fixed_size_button_and_rectangle_render_their_own_colors(self):
        with shown_window() as (window, _):
            self.assertTrue(window._apply_fixed_size((512, 512)))
            rect = window._current_fixed_label_rect()
            canvas = window.label.grab().toImage()
            button = window.btn_crop_presets.grab().toImage()
            self.assertEqual(canvas.pixelColor(rect.center().x(), rect.top()), QtGui.QColor('#0000ff'))
            self.assertEqual(button.pixelColor(button.width() // 2, 0), QtGui.QColor('#4169ff'))

    def test_closing_overlay_does_not_keep_the_button_background_lit(self):
        for route in ('close', 'escape', 'outside', 'select'):
            with self.subTest(route=route), shown_window() as (window, _):
                button = window.btn_crop_presets
                panel = window.crop_preset_panel
                left = QtCore.Qt.MouseButton.LeftButton
                key = QtCore.Qt.Key
                # Move the logical pointer away and keep keyboard focus on the opener.
                window.label.setFocus()
                baseline = button.grab().toImage()
                button.setFocus(QtCore.Qt.FocusReason.TabFocusReason)
                self.assertTrue(button.hasFocus())
                self.assertEqual(button.grab().toImage(), baseline)
                QtTest.QTest.keyClick(button, key.Key_Space)
                self.assertTrue(panel.isVisible())
                if route == 'close':
                    QtTest.QTest.mouseClick(panel.close_button, left)
                elif route == 'escape':
                    QtTest.QTest.keyClick(panel, key.Key_Escape)
                elif route == 'outside':
                    QtTest.QTest.mouseClick(window.label, left)
                else:
                    grid = panel.grid
                    QtTest.QTest.mouseClick(grid.viewport(), left,
                                            pos=grid.visualItemRect(grid.item(0)).center())
                self.assertFalse(panel.isVisible())
                sample = QtCore.QPoint(10, button.height() // 2)
                self.assertEqual(button.grab().toImage().pixelColor(sample), QtGui.QColor('#2b2b2b'))
                if route != 'select':
                    self.assertTrue(button.hasFocus())
                self.assertEqual(button.grab().toImage(), baseline)
                QtTest.QTest.mousePress(button, left)
                self.assertEqual(button.grab().toImage().pixelColor(sample), QtGui.QColor('#232e40'))
                QtTest.QTest.mouseRelease(button, left)

    def test_image_constraint_tooltip_fits_the_popup(self):
        with shown_window() as (window, _):
            toggle = window.chk_constrain_crop_quick
            text = toggle.toolTip()
            self.assertIn('自由矩形', text)
            self.assertIn('サイズを維持', text)
            self.assertIn('はみ出しを許容', text)
            pos = toggle.rect().center()
            event = QtGui.QHelpEvent(QtCore.QEvent.Type.ToolTip, pos, toggle.mapToGlobal(pos))
            QtWidgets.QApplication.sendEvent(toggle, event)
            popup = toggle._softtip_popup
            try:
                self.assertTrue(popup.isVisible())
                self.assertEqual(popup._lab.text(), text)
                self.assertGreater(len(text.splitlines()), 1)
                metrics = popup._lab.fontMetrics()
                self.assertLessEqual(metrics.boundingRect(popup._lab.contentsRect(),
                                                          int(QtCore.Qt.AlignmentFlag.AlignLeft),
                                                          text).height(),
                                     popup._lab.contentsRect().height())
                for line in text.splitlines():
                    self.assertLessEqual(metrics.horizontalAdvance(line), popup._lab.contentsRect().width())
            finally:
                popup.close()

    def test_reset_confirmation_matches_the_number_of_defaults(self):
        with shown_window(with_image=False) as (window, _):
            window.crop_presets.add((32, 16))
            edited = window.crop_presets.sizes
            window.btn_crop_presets.click()
            panel = window.crop_preset_panel
            buttons = QtWidgets.QMessageBox.StandardButton
            with patch.object(QtWidgets.QMessageBox, 'question',
                              side_effect=[buttons.No, buttons.Yes]) as question:
                for expected in (edited, DEFAULT_CROP_PRESETS):
                    panel.reset_button.click()
                    self.assertEqual(question.call_args.args[2],
                                     f'固定サイズ一覧を初期の{len(DEFAULT_CROP_PRESETS)}件に戻しますか？')
                    self.assertEqual(window.crop_presets.sizes, expected)
                    self.assertEqual(panel.grid.count(), len(expected))

    def test_fixed_preview_follows_next_and_previous_image(self):
        with shown_window(with_image=False) as (window, root):
            for name, color in (("a.png", "blue"), ("b.png", "red")):
                with Image.new("RGB", (1500, 1350), color) as image:
                    ImageDraw.Draw(image).polygon([(10, 0), (1190, 1300), (100, 900)], "yellow")
                    image.save(root / name)
            output = root / "output"
            output.mkdir()
            window.save_dest_mode = "custom"
            window.save_folder = str(output)
            window.overwrite_mode = False
            self.assertTrue(window.open_image_from_path(str(root / "a.png")))
            box = CropBox.from_size(238, 163, 1024, 1024)
            for constrained in (False, True):
                window.constrain_crop_to_image = constrained
                self.assertTrue(window._apply_fixed_size((1024, 1024)))
                QtTest.QTest.qWait(100)
                for button, name, color in ((window.btn_next, "b.png", "#ff0000"),
                                            (window.btn_prev, "a.png", "#0000ff")):
                    with self.subTest(constrained=constrained, image=name):
                        button.click()
                        QtTest.QTest.qWait(100)
                        state = window._crop_state.snapshot
                        self.assertTrue(state.fixed_mode)
                        self.assertEqual((state.fixed, state.carry, state.selection_for_save()),
                                         (box, box, box))
                        self.assertEqual(window.crop_size_label.text(), "1024 x 1024")
                        painted = window.preview_label.pixmap().toImage()
                        self.assertFalse(painted.isNull())
                        self.assertEqual(painted.pixelColor(painted.width() // 2,
                                                            painted.height() // 2).name(), color)
                        window.update_preview(application.image_qrect(box))
                        self.assertEqual(painted, window.preview_label.pixmap().toImage())
                        ok, path = window.save_cropped(None)
                        self.assertTrue(ok, path)
                        with Image.open(root / name) as source, Image.open(path) as saved:
                            self.assertEqual(saved.size, (1024, 1024))
                            self.assertEqual(saved.tobytes(), source.crop(box.as_tuple()).tobytes())

    def test_overlay_has_the_control_rect_and_never_repositions_the_widgets(self):
        with shown_window() as (window, _):
            panel = window.crop_preset_panel
            widgets = (window.preview_area, window.color_row_widget, window.sub_panel, window.statusBar())
            QtTest.QTest.qWait(100)
            before = [widget.geometry() for widget in widgets]
            window.btn_crop_presets.click()
            get_qapplication().processEvents()
            self.assertTrue(panel.isVisible())
            self.assertEqual(panel.geometry(), window.crop_controls.rect())
            self.assertEqual([widget.geometry() for widget in widgets], before)
            covering = window.crop_controls.childAt(window.btn_crop_presets.mapTo(
                window.crop_controls, window.btn_crop_presets.rect().center(),
            ))
            self.assertTrue(covering is panel or panel.isAncestorOf(covering))
            self.assertNotIn('固定切り出し', [action.text() for action in window.menuBar().actions()])
            panel.grid.doItemsLayout()
            self.assertEqual(len({panel.grid.visualItemRect(panel.grid.item(i)).y() for i in range(3)}), 1)

            window.resize(window.width() + 96, window.height() + 60)
            get_qapplication().processEvents()
            self.assertEqual(panel.geometry(), window.crop_controls.rect())
            self.assertGreater(panel.width(), 0)
            panel.close_button.click()
            self.assertFalse(panel.isVisible())

    def test_escape_and_outside_click_do_not_cancel_or_start_a_crop(self):
        with shown_window() as (window, _):
            window._apply_fixed_size((1024, 1024))
            panel = window.crop_preset_panel
            previous = window._crop_state.snapshot
            window.btn_crop_presets.click()
            QtTest.QTest.keyClick(panel.close_button, QtCore.Qt.Key.Key_Escape)
            self.assertFalse(panel.isVisible())
            self.assertEqual(window._crop_state.snapshot, previous)

            window.btn_crop_presets.click()
            QtTest.QTest.mouseClick(window.label, QtCore.Qt.MouseButton.LeftButton)
            self.assertFalse(panel.isVisible())
            self.assertEqual(window._crop_state.snapshot, previous)

    def test_regular_choice_applies_once_and_same_dimensions_keep_the_position(self):
        with shown_window() as (window, _):
            panel = window.crop_preset_panel
            window.chk_constrain_crop_quick.setChecked(True)
            window.btn_crop_presets.click()
            panel.grid.itemClicked.emit(panel.grid.item(0))
            self.assertFalse(panel.isVisible())
            self.assertEqual(window._crop_state.snapshot.fixed, CropBox.from_size(344, 144, 512, 512))
            previous = CropBox.from_size(100, 100, 512, 512)
            window._crop_state.edit_box(previous, fixed=True, confirm=True)
            window.btn_crop_presets.click()
            panel.grid.itemClicked.emit(panel.grid.item(0))
            self.assertFalse(panel.isVisible())
            self.assertEqual(window._crop_state.snapshot.fixed, previous)
            window.unfix_fixed_mode()
            self.assertFalse(window._crop_state.snapshot.fixed_mode)

    def test_owned_nudge_window_outside_click_closes_without_editing(self):
        with shown_window(image_size=(1400, 1300)) as (window, _):
            window._apply_fixed_size((1024, 1024))
            window.set_adjust_mode(True)
            window.open_nudge_overlay()
            panel = window.crop_preset_panel
            nudge = window._nudge_overlay
            row = nudge.findChild(QtWidgets.QWidget, 'row_right')
            button = next(b for b in row.findChildren(QtWidgets.QToolButton) if b.text() == '△')
            self.assertIsNot(button.window(), window)
            window.btn_crop_presets.click()
            before = window._crop_state.snapshot
            QtTest.QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
            self.assertFalse(panel.isVisible())
            self.assertEqual(window._crop_state.snapshot, before)
            QtTest.QTest.mouseClick(button, QtCore.Qt.MouseButton.LeftButton)
            self.assertNotEqual(window._crop_state.snapshot, before)

    def test_overlay_dismissal_does_not_click_thumbnail_or_save_and_blocks_shortcuts(self):
        with shown_window(another_image=True) as (window, root):
            window._apply_fixed_size((1024, 1024))
            window.overwrite_mode = False
            panel = window.crop_preset_panel
            save = window._action_panel.btn_save
            previous = window._crop_state.snapshot
            path_before = window.image_path
            row = window.listview.model().index(1, 0)
            thumbnail_pos = window.listview.visualRect(row).center()

            window.btn_crop_presets.click()
            for key in (QtCore.Qt.Key.Key_S, QtCore.Qt.Key.Key_F, QtCore.Qt.Key.Key_A, QtCore.Qt.Key.Key_D):
                QtTest.QTest.keyClick(panel.close_button, key)
            self.assertTrue(panel.isVisible())
            self.assertEqual(window._crop_state.snapshot, previous)
            QtTest.QTest.mouseClick(save, QtCore.Qt.MouseButton.LeftButton)
            self.assertFalse(panel.isVisible())
            self.assertEqual(tuple(root.glob('*_cropped_*.png')), ())

            window.btn_crop_presets.click()
            QtTest.QTest.mouseClick(window.listview.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=thumbnail_pos)
            self.assertFalse(panel.isVisible())
            self.assertEqual(window.image_path, path_before)
            self.assertEqual(window._crop_state.snapshot, previous)

    def test_management_works_without_an_image_and_persists_reorder_delete_and_reset(self):
        with shown_window(with_image=False) as (window, _):
            panel = window.crop_preset_panel
            window.crop_presets.add((32, 16))
            for i in range(1, 25):
                window.crop_presets.add((i, 64))
            window.btn_crop_presets.click()
            self.assertFalse(panel.grid.item(0).flags() & QtCore.Qt.ItemFlag.ItemIsEnabled)
            panel.grid.itemClicked.emit(panel.grid.item(0))
            self.assertTrue(panel.isVisible())
            panel.mode_button.click()
            self.assertTrue(panel.grid.item(0).flags() & QtCore.Qt.ItemFlag.ItemIsEnabled)
            get_qapplication().processEvents()
            self.assertGreater(panel.grid.verticalScrollBar().maximum(), 0)
            header_rect, footer_rect = panel.close_button.geometry(), panel.mode_button.geometry()
            panel.grid.verticalScrollBar().setValue(panel.grid.verticalScrollBar().maximum())
            self.assertEqual((panel.close_button.geometry(), panel.mode_button.geometry()), (header_rect, footer_rect))

            grid = panel.grid
            grid.doItemsLayout()
            grid.scrollToTop()
            start = grid.visualItemRect(grid.item(0)).center()
            end = grid.visualItemRect(grid.item(1)).center()
            QtTest.QTest.mousePress(grid.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=start)
            QtTest.QTest.mouseMove(grid.viewport(), end)
            QtTest.QTest.mouseRelease(grid.viewport(), QtCore.Qt.MouseButton.LeftButton, pos=end)
            self.assertEqual(read_crop_presets(window.settings).sizes[:2], DEFAULT_CROP_PRESETS[:2][::-1])
            panel.grid.setCurrentRow(0)
            with patch.object(panel, '_confirm', return_value=True):
                panel.delete_button.click()
            self.assertEqual(read_crop_presets(window.settings).sizes[0], DEFAULT_CROP_PRESETS[0])
            with patch.object(panel, '_confirm', side_effect=[False, True]):
                panel.reset_button.click()
                self.assertEqual(len(read_crop_presets(window.settings).sizes), len(DEFAULT_CROP_PRESETS) + 24)
                panel.reset_button.click()
            self.assertEqual(read_crop_presets(window.settings).sizes, DEFAULT_CROP_PRESETS)
            self.assertIsNone(window._crop_state.snapshot.fixed)

    def test_invalid_input_keeps_dialog_open_and_escape_only_closes_dialog(self):
        with shown_window(with_image=False) as (window, _):
            panel = window.crop_preset_panel
            window.btn_crop_presets.click()
            observed = []

            def fill_and_cancel():
                dialog = panel.findChild(QtWidgets.QDialog)
                width, height = dialog.findChildren(QtWidgets.QLineEdit)
                buttons = dialog.findChild(QtWidgets.QDialogButtonBox)
                for value in ('0', '1024'):
                    width.setText(value)
                    height.setText('1024')
                    buttons.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()
                    observed.append((dialog.isVisible(), [label.text() for label in dialog.findChildren(QtWidgets.QLabel)]))
                QtTest.QTest.keyClick(width, QtCore.Qt.Key.Key_Escape)

            QtCore.QTimer.singleShot(0, fill_and_cancel)
            panel.add_button.click()
            self.assertEqual(len(observed), 2)
            self.assertTrue(all(visible for visible, _ in observed))
            self.assertTrue(any('整数' in label for label in observed[0][1]))
            self.assertTrue(any('すでに登録' in label for label in observed[1][1]))
            self.assertTrue(panel.isVisible())
            self.assertEqual(window.crop_presets.sizes, DEFAULT_CROP_PRESETS)

    def test_add_and_edit_dialogs_save_without_applying_a_crop(self):
        with shown_window() as (window, _):
            panel = window.crop_preset_panel
            window._apply_fixed_size((1024, 1024))
            snapshot = window._crop_state.snapshot
            window.btn_crop_presets.click()

            def enter_size(width, height):
                dialog = next(d for d in panel.findChildren(QtWidgets.QDialog) if d.isVisible())
                w, h = dialog.findChildren(QtWidgets.QLineEdit)
                w.setText(str(width))
                h.setText(str(height))
                box = dialog.findChild(QtWidgets.QDialogButtonBox)
                box.button(QtWidgets.QDialogButtonBox.StandardButton.Ok).click()

            QtCore.QTimer.singleShot(0, lambda: enter_size(640, 480))
            panel.add_button.click()
            self.assertEqual(read_crop_presets(window.settings).sizes[-1], (640, 480))
            panel.mode_button.click()
            panel.grid.setCurrentRow(panel.grid.count() - 1)
            QtCore.QTimer.singleShot(0, lambda: enter_size(480, 640))
            panel.edit_button.click()
            self.assertEqual(read_crop_presets(window.settings).sizes[-1], (480, 640))
            self.assertEqual(window._crop_state.snapshot, snapshot)
