import unittest
from unittest.mock import patch

import gazou_kiritori as application
from PIL import Image, ImageDraw
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from app_settings import AUTO_APPROXIMATE_CROP_KEY
from crop_approximation import approximate_crop
from crop_geometry import CropBox
from crop_presets import DEFAULT_CROP_PRESETS
from tests.helpers import create_test_image, get_qapplication
from tests.test_crop_preset_panel import shown_window


class ApproximationGeometryTests(unittest.TestCase):
    def test_standard_choices_and_oversized_candidate_exclusion(self):
        source = CropBox.from_size(100, 100, 1100, 950)
        self.assertEqual(approximate_crop(source, (1500, 1200), False, DEFAULT_CROP_PRESETS),
                         CropBox.from_size(74, 127, 1152, 896))
        fitting = tuple((w, h) for w, h in DEFAULT_CROP_PRESETS if w <= 1400 and h <= 1200)
        oversized = CropBox.from_size(0, 0, 1536, 1536)
        self.assertEqual(approximate_crop(oversized, (1400, 1200), False, DEFAULT_CROP_PRESETS),
                         oversized)
        self.assertEqual(approximate_crop(oversized, (1400, 1200), True, DEFAULT_CROP_PRESETS),
                         approximate_crop(oversized, (1400, 1200), True, fitting))
        second = CropBox.from_size(25, 25, 1216, 832)
        self.assertEqual(approximate_crop(second, (1400, 1200), True, DEFAULT_CROP_PRESETS), second)
        self.assertIsNone(approximate_crop(source, (511, 511), True, DEFAULT_CROP_PRESETS))

    def test_position_compensation_can_reverse_iou_ranking(self):
        source = CropBox.from_size(-4, -2, 5, 3)
        candidates = ((3, 3), (4, 2))
        self.assertEqual(approximate_crop(source, (12, 12), False, candidates),
                         CropBox.from_size(-3, -2, 3, 3))
        self.assertEqual(approximate_crop(source, (12, 12), True, candidates),
                         CropBox.from_size(0, 0, 4, 2))

    def test_small_thin_and_large_selections_have_no_minimum_iou(self):
        for size in ((1, 1), (1, 29000), (29000, 14000)):
            with self.subTest(size=size):
                source = CropBox.from_size(-4, 12, *size)
                self.assertIsNotNone(approximate_crop(source, (32, 32), False, DEFAULT_CROP_PRESETS))
        self.assertIsNone(approximate_crop(CropBox.from_size(6, 6, 0, 3), (12, 12), False, ((2, 2),)))

    def test_iou_ties_use_distance_then_order(self):
        source = CropBox.from_size(0, 0, 2, 2)
        self.assertEqual(approximate_crop(source, (12, 12), True, ((2, 6), (3, 4))),
                         CropBox.from_size(0, 0, 3, 4))
        for sizes in (((2, 4), (4, 2)), ((4, 2), (2, 4))):
            self.assertEqual(approximate_crop(source, (12, 12), True, sizes),
                             CropBox.from_size(0, 0, *sizes[0]))

    def test_half_pixel_centers_round_left_and_up_on_negative_coordinates(self):
        source = CropBox.from_size(-4, -3, 5, 6)
        self.assertEqual(approximate_crop(source, (12, 12), False, ((4, 5),)),
                         CropBox.from_size(-4, -3, 4, 5))
        rotated = source.transformed('rot_right_90', (13, 12))
        self.assertEqual(approximate_crop(rotated, (12, 13), False, ((5, 4),)),
                         CropBox.from_size(9, -4, 5, 4))


class ApproximationInteractionTests(unittest.TestCase):
    def test_shift_d_toggles_only_auto_mode_and_persists_like_click(self):
        with shown_window() as (window, root):
            toggle = window.chk_approximate_crop
            shift = QtCore.Qt.KeyboardModifier.ShiftModifier
            key = QtCore.Qt.Key.Key_D
            self.select(window, CropBox.from_size(80, 85, 460, 350))
            before = window._crop_state.snapshot
            for expected in (True, False):
                QtTest.QTest.keyClick(window.label, key, shift)
                self.assertEqual(toggle.isChecked(), expected)
                self.assertEqual(window.auto_approximate_crop, expected)
                self.assertEqual(window.settings.value(AUTO_APPROXIMATE_CROP_KEY, type=bool), expected)
                self.assertEqual(window._crop_state.snapshot, before)
            toggle.click()
            QtTest.QTest.keyClick(window.label, key, shift)
            self.assertFalse(toggle.isChecked())
            QtTest.QTest.keyClick(window.label, key, shift)
            self.assertTrue(toggle.isChecked())
            self.assertFalse(window.shortcut_approximation_mode.autoRepeat())
            for _ in range(3):
                event = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, shift, "D", True)
                QtWidgets.QApplication.sendEvent(window.label, event)
                self.assertTrue(toggle.isChecked())
            self.assertEqual(window._crop_state.snapshot, before)
            QtTest.QTest.keyClick(window.label, key)
            self.assertNotEqual(window._crop_state.snapshot.confirmed, before.confirmed)
            self.assertTrue(toggle.isChecked())
            window.settings.sync()
            window.close()
            with patch.object(application, '__file__', str(root / 'gazou_kiritori.py')):
                reopened = application.CropperApp()
            try:
                self.assertTrue(reopened.auto_approximate_crop)
                self.assertTrue(reopened.chk_approximate_crop.isChecked())
            finally:
                reopened.close()
                reopened.deleteLater()

    def test_shift_d_respects_snap_editing_overlay_and_modal_dialog(self):
        with shown_window() as (window, _):
            toggle = window.chk_approximate_crop
            shift = QtCore.Qt.KeyboardModifier.ShiftModifier
            key = QtCore.Qt.Key.Key_D
            QtTest.QTest.keyClick(window.label, key, shift)
            self.assertTrue(toggle.isChecked())
            for action in (window.act_multiple_32, window.act_multiple_64):
                action.setChecked(True)
                QtTest.QTest.keyClick(window.label, key, shift)
                self.assertFalse(toggle.isEnabled())
                self.assertTrue(toggle.isChecked())
                self.assertTrue(window.settings.value(AUTO_APPROXIMATE_CROP_KEY, type=bool))
                action.setChecked(False)
                self.assertTrue(toggle.isEnabled())
                self.assertTrue(window.auto_approximate_crop)
            edit = QtWidgets.QLineEdit(window)
            edit.show()
            edit.setFocus()
            get_qapplication().processEvents()
            QtTest.QTest.keyClick(edit, key, shift)
            self.assertEqual(edit.text().lower(), 'd')
            self.assertTrue(toggle.isChecked())
            edit.hide()
            window.btn_crop_presets.click()
            QtTest.QTest.keyClick(window.crop_preset_panel.close_button, key, shift)
            self.assertTrue(toggle.isChecked())
            window.crop_preset_panel.close_panel()
            dialog = QtWidgets.QDialog(window)
            dialog.setModal(True)
            dialog.show()
            get_qapplication().processEvents()
            QtTest.QTest.keyClick(dialog, key, shift)
            self.assertTrue(toggle.isChecked())
            dialog.close()

    def test_shift_c_toggles_once_per_press_even_with_auto_repeat(self):
        with shown_window() as (window, _):
            toggle = window.chk_constrain_crop_quick
            before = toggle.isChecked()
            changes = QtTest.QSignalSpy(toggle.toggled)
            shift = QtCore.Qt.KeyboardModifier.ShiftModifier
            key = QtCore.Qt.Key.Key_C
            QtTest.QTest.keyPress(window.label, key, shift)
            self.assertEqual(toggle.isChecked(), not before)
            for _ in range(3):
                repeat = QtGui.QKeyEvent(QtCore.QEvent.Type.KeyPress, key, shift, "C", True)
                QtWidgets.QApplication.sendEvent(window.label, repeat)
            QtTest.QTest.keyRelease(window.label, key, shift)
            self.assertEqual(len(changes), 1)
            self.assertEqual(window.constrain_crop_to_image, not before)
            QtTest.QTest.keyClick(window.label, key, shift)
            self.assertEqual(len(changes), 2)
            self.assertEqual(toggle.isChecked(), before)
            toggle.click()
            self.assertEqual(len(changes), 3)
            self.assertEqual(window.constrain_crop_to_image, not before)
            self.assertEqual(window.settings.value("constrain_crop_to_image", type=bool), not before)

    def test_toggle_tooltip_shortcuts_and_shift_c(self):
        with shown_window() as (window, _):
            constraint = window.chk_constrain_crop_quick
            before = constraint.isChecked()
            QtTest.QTest.keyClick(window.label, QtCore.Qt.Key.Key_C,
                                  QtCore.Qt.KeyboardModifier.ShiftModifier)
            self.assertNotEqual(constraint.isChecked(), before)
            self.assertEqual(constraint.toolTip(),
                             "自由矩形：画像内に収めます。\n"
                             "固定矩形：サイズを維持して位置を調整します。\n"
                             "画像より大きい軸では、画像全体を覆うように\n"
                             "必要なはみ出しを許容します。\nShift + C")
            self.assertEqual(window.chk_approximate_crop.toolTip(),
                             "新しい自由矩形のドラッグを終えたときに、登録サイズへ近似します\nShift + D")

    @staticmethod
    def select(window, box):
        window._crop_state.edit_box(box)
        window.label.selectionMade.emit(window.label._drag_rect_labelcoords(), QtCore.QPoint())

    @staticmethod
    def drag(window, start, end, *, release=True):
        label = window.label
        first = QtCore.QPoint(*label.image_to_label_coords(*start))
        last = QtCore.QPoint(*label.image_to_label_coords(*end))
        ApproximationInteractionTests.drag_label(label, first, last, release=release)
        return last

    @staticmethod
    def drag_label(label, first, last, *, release=True):
        left = QtCore.Qt.MouseButton.LeftButton
        QtTest.QTest.mousePress(label, left, pos=first)
        move = QtGui.QMouseEvent(
            QtCore.QEvent.Type.MouseMove, QtCore.QPointF(last), QtCore.QPointF(label.mapToGlobal(last)),
            QtCore.Qt.MouseButton.NoButton, left, QtCore.Qt.KeyboardModifier.NoModifier,
        )
        QtCore.QCoreApplication.sendEvent(label, move)
        if release:
            QtTest.QTest.mouseRelease(label, left, pos=last)

    def test_adjustment_handles_and_existing_fixed_drag_do_not_approximate(self):
        with shown_window(image_size=(1600, 1450)) as (window, _):
            window.resize(1360, 850)
            QtTest.QTest.qWait(140)
            window.chk_approximate_crop.setChecked(True)
            label = window.label
            box = CropBox.from_size(320, 320, 660, 560)
            with patch.object(application, 'approximate_crop', wraps=approximate_crop) as compute:
                for handle, dx, dy in (
                    ('tl', -1, -1), ('tr', 1, -1), ('bl', -1, 1), ('br', 1, 1),
                    ('ml', -1, 0), ('mr', 1, 0), ('tm', 0, -1), ('bm', 0, 1),
                ):
                    with self.subTest(handle=handle):
                        self.select(window, box)
                        window.set_adjust_mode(True)
                        rect = label._edit_rect_label()
                        x = (rect.left(), rect.center().x(), rect.right())[dx + 1]
                        y = (rect.top(), rect.center().y(), rect.bottom())[dy + 1]
                        first = QtCore.QPoint(x, y)
                        self.assertEqual(label._hit_handle(first), handle)
                        self.drag_label(label, first, first + QtCore.QPoint(10 * dx, 10 * dy))
                        self.assertNotEqual(window._crop_state.snapshot.confirmed, box)
                        window.set_adjust_mode(False)
                self.select(window, box)
                window.pin_current_rect()
                first = label._fixed_rect_labelcoords().center()
                self.drag_label(label, first, first + QtCore.QPoint(10, 10))
                fixed = window._crop_state.snapshot.fixed
                self.assertNotEqual(fixed, box)
                self.assertEqual(fixed, CropBox.from_size(fixed.left, fixed.top, 660, 560))
                compute.assert_not_called()

    def test_manual_button_d_and_auto_release_use_the_same_free_crop(self):
        with shown_window(image_size=(1600, 1450)) as (window, _):
            window.chk_approximate_crop.setChecked(True)
            original_presets = window.crop_presets.sizes
            start, end = (180, 200), (1290, 1150)
            with patch.object(application, 'approximate_crop', wraps=approximate_crop) as compute:
                release = self.drag(window, start, end, release=False)
                raw = window._crop_state.snapshot.draft
                self.assertIsNotNone(raw)
                compute.assert_not_called()
                self.assertEqual(window._crop_state.snapshot.confirmed, raw)
                QtTest.QTest.mouseRelease(window.label, QtCore.Qt.MouseButton.LeftButton, pos=release)
                compute.assert_called_once()
            automatic = window._crop_state.snapshot
            self.assertNotEqual(raw, automatic.confirmed)
            self.assertEqual(automatic.draft, automatic.confirmed)
            self.assertFalse(automatic.fixed_mode)
            self.assertIsNone(automatic.fixed)
            self.assertIsNone(automatic.carry)
            self.assertEqual(window.crop_presets.sizes, original_presets)

            self.select(window, raw)
            window._action_panel.btn_approximate.click()
            self.assertEqual(window._crop_state.snapshot, automatic)
            self.select(window, raw)
            self.assertTrue(window._action_panel.sc_approximate.isEnabled())
            self.assertFalse(window._action_panel.sc_approximate.autoRepeat())
            QtTest.QTest.keyClick(window.label, QtCore.Qt.Key.Key_D)
            self.assertEqual(window._crop_state.snapshot, automatic)
            self.assertTrue(window.chk_approximate_crop.isChecked())
            window.zoom_in()
            self.select(window, raw)
            window._action_panel.btn_approximate.click()
            self.assertEqual(window._crop_state.snapshot, automatic)

    def test_pending_preview_uses_latest_approximation_for_manual_and_auto(self):
        with shown_window(image_size=(1500, 1350)) as (window, _):
            for constrain in (False, True):
                window.chk_constrain_crop_quick.setChecked(constrain)
                for automatic in (False, True):
                    with self.subTest(constrain=constrain, automatic=automatic):
                        window.chk_approximate_crop.setChecked(automatic)
                        with patch.object(window, 'safe_update_preview', wraps=window.safe_update_preview) as preview:
                            for origin in (100, 180):
                                release = self.drag(window, (origin, 120), (origin + 1095, 1065), release=False)
                                raw = window._crop_state.snapshot.draft
                                self.assertIsNotNone(window._pending_preview)
                                QtTest.QTest.mouseRelease(window.label, QtCore.Qt.MouseButton.LeftButton, pos=release)
                                if not automatic:
                                    window._action_panel.btn_approximate.click()
                                selected = window._crop_state.snapshot.selection_for_save()
                                self.assertNotEqual(selected, raw)
                            # Deliver the queued callbacks, then drain the existing preview timer.
                            get_qapplication().processEvents()
                            window._preview_timer.timeout.emit()
                            preview.assert_called()
                            self.assertEqual(application.image_box(preview.call_args.args[0]), selected)
                        self.assertEqual(window._crop_state.snapshot.draft, selected)
                        self.assertEqual(window.crop_size_label.text(), '1152 x 896')
                        window.overwrite_mode = False
                        ok, output = window.save_cropped(None)
                        self.assertTrue(ok, output)
                        with Image.open(output) as saved, window.image.crop(selected.as_tuple()) as expected:
                            self.assertEqual(saved.size, (1152, 896))
                            self.assertEqual(saved.tobytes(), expected.tobytes())

    def test_preview_follows_state_changes_after_approximation(self):
        with shown_window(with_image=False) as (window, root):
            size = (1500, 1350)
            for name, color in (('a.png', 'red'), ('b.png', 'blue'), ('c.png', 'green')):
                with Image.new('RGB', size, color) as image:
                    draw = ImageDraw.Draw(image)
                    for x in range(0, size[0], 71):
                        draw.rectangle((x, 0, x + 23, size[1]), fill='yellow')
                    image.save(root / name)
            output_dir = root / 'output'
            output_dir.mkdir()
            window.save_dest_mode = 'custom'
            window.save_folder = str(output_dir)
            window.overwrite_mode = False
            window.resize(1360, 850)

            def key(key_code):
                QtTest.QTest.keyClick(window.label, key_code)

            keys = QtCore.Qt.Key
            for automatic in (False, True):
                for operation in ('escape', 'arrow', 'next', 'previous', 'new drag',
                                  'pin', 'nudge', 'preset', 'repeat'):
                    with self.subTest(automatic=automatic, operation=operation):
                        window.cancel_crop()
                        self.assertTrue(window.open_image_from_path(str(root / 'b.png')))
                        QtTest.QTest.qWait(65)
                        window.chk_approximate_crop.setChecked(automatic)
                        self.drag(window, (160, 180), (1255, 1125))
                        if not automatic:
                            QtTest.QTest.qWait(55)
                            key(keys.Key_D)
                        crop = window._crop_state.snapshot.selection_for_save()
                        self.assertEqual((crop.right - crop.left, crop.bottom - crop.top), (1152, 896))
                        expected = crop
                        preview_at_cancel = None

                        if operation == 'escape':
                            preview_at_cancel = window.preview_label.pixmap().toImage()
                            key(keys.Key_Escape)
                            expected = None
                        elif operation == 'arrow':
                            key(keys.Key_Right)
                            expected = CropBox.from_size(crop.left + 1, crop.top, 1152, 896)
                        elif operation in ('next', 'previous'):
                            (window.btn_next if operation == 'next' else window.btn_prev).click()
                            name = 'c.png' if operation == 'next' else 'a.png'
                            self.assertEqual(application.vfs_display_name(window.image_path, is_dir=False), name)
                            expected = None
                        elif operation == 'new drag':
                            self.drag(window, (370, 310), (990, 830))
                            expected = window._crop_state.snapshot.draft
                            self.assertNotEqual(expected, crop)
                        elif operation == 'pin':
                            key(keys.Key_F)
                            self.assertTrue(window._crop_state.snapshot.fixed_mode)
                        elif operation == 'nudge':
                            window.nudge_edge('right', 1)
                            expected = CropBox(crop.left, crop.top, crop.right + 1, crop.bottom)
                        elif operation == 'preset':
                            window.btn_crop_presets.click()
                            grid = window.crop_preset_panel.grid
                            item = grid.item(window.crop_presets.sizes.index((1216, 832)))
                            grid.scrollToItem(item)
                            cell = grid.visualItemRect(item)
                            QtTest.QTest.mouseClick(grid.viewport(), QtCore.Qt.MouseButton.LeftButton,
                                                    pos=cell.center())
                            self.assertTrue(window._crop_state.snapshot.fixed_mode)
                            expected = CropBox.from_size(142, 259, 1216, 832)
                        else:
                            key(keys.Key_D)
                            key(keys.Key_D)

                        QtTest.QTest.qWait(65)
                        self.assertEqual(window._crop_state.snapshot.selection_for_save(), expected)
                        painted = window.preview_label.pixmap().toImage()
                        if preview_at_cancel is None:
                            window.update_preview(application.image_qrect(expected))
                            self.assertEqual(painted, window.preview_label.pixmap().toImage())
                        else:
                            self.assertEqual(painted, preview_at_cancel)
                        if expected is None:
                            self.assertEqual(window.crop_size_label.text(), '0 x 0')
                        else:
                            with window.image.crop(expected.as_tuple()) as reference:
                                self.assertEqual(window.crop_size_label.text(),
                                                 f'{reference.width} x {reference.height}')
                                ok, saved_path = window.save_cropped(None)
                                self.assertTrue(ok, saved_path)
                                with Image.open(saved_path) as saved:
                                    self.assertEqual(saved.size, reference.size)
                                    self.assertEqual(saved.tobytes(), reference.tobytes())

    def test_snap_blocks_both_operations_and_off_restores_only_the_preference(self):
        with shown_window() as (window, _):
            raw = CropBox.from_size(80, 85, 460, 350)
            self.select(window, raw)
            window.chk_approximate_crop.setChecked(True)
            self.assertEqual(window._crop_state.snapshot.confirmed, raw)
            self.assertTrue(window.settings.value(AUTO_APPROXIMATE_CROP_KEY, type=bool))
            for action in (window.act_multiple_32, window.act_multiple_64):
                action.setChecked(True)
                self.assertFalse(window.chk_approximate_crop.isEnabled())
                self.assertTrue(window.chk_approximate_crop.isChecked())
                self.assertFalse(window._action_panel.btn_approximate.isEnabled())
                self.assertFalse(window._action_panel.sc_approximate.isEnabled())
                with patch.object(application, 'approximate_crop', wraps=approximate_crop) as compute:
                    before = window._crop_state.snapshot
                    QtTest.QTest.keyClick(window.label, QtCore.Qt.Key.Key_D)
                    window._action_panel.btn_approximate.click()
                    self.assertEqual(window._crop_state.snapshot, before)
                    self.drag(window, (100, 100), (800, 600))
                    compute.assert_not_called()
                snapped = window._crop_state.snapshot
                action.setChecked(False)
                self.assertTrue(window.chk_approximate_crop.isEnabled())
                self.assertTrue(window.chk_approximate_crop.isChecked())
                self.assertTrue(window._action_panel.btn_approximate.isEnabled())
                self.assertEqual(window._crop_state.snapshot, snapped)

    def test_manual_uses_the_visible_rectangle_after_leaving_snap_mode(self):
        with shown_window() as (window, _):
            raw = CropBox.from_size(70, 70, 493, 387)
            self.select(window, raw)
            window.act_multiple_64.setChecked(True)
            window.act_multiple_64.setChecked(False)
            visible = window._crop_state.snapshot.draft
            self.assertNotEqual(visible, raw)
            with patch.object(application, 'approximate_crop', wraps=approximate_crop) as compute:
                window._action_panel.btn_approximate.click()
                self.assertEqual(compute.call_args.args[0], visible)
            self.assertEqual(window._crop_state.snapshot.confirmed, window._crop_state.snapshot.draft)

    def test_no_candidate_no_registry_and_live_registry_changes(self):
        with shown_window(image_size=(500, 500)) as (window, _):
            window.chk_constrain_crop_quick.setChecked(True)
            raw = CropBox.from_size(60, 60, 320, 240)
            self.select(window, raw)
            window._action_panel.btn_approximate.click()
            self.assertEqual(window._crop_state.snapshot.confirmed, raw)

            presets = window.crop_presets
            presets.add((330, 250))
            window._action_panel.btn_approximate.click()
            self.assertEqual(window._crop_state.snapshot.confirmed, CropBox.from_size(55, 55, 330, 250))
            presets.edit(len(presets.sizes) - 1, (300, 200))
            window._action_panel.btn_approximate.click()
            edited = window._crop_state.snapshot
            self.assertEqual(edited.confirmed, CropBox.from_size(70, 80, 300, 200))
            presets.delete(len(presets.sizes) - 1)
            window._action_panel.btn_approximate.click()
            self.assertEqual(window._crop_state.snapshot, edited)

            window.chk_approximate_crop.setChecked(True)
            while presets.sizes:
                presets.delete(0)
            window.crop_preset_panel.changed.emit()
            self.assertFalse(window.chk_approximate_crop.isEnabled())
            self.assertFalse(window._action_panel.btn_approximate.isEnabled())
            presets.reset()
            window.crop_preset_panel.changed.emit()
            self.assertTrue(window.chk_approximate_crop.isEnabled())
            self.assertTrue(window.chk_approximate_crop.isChecked())
            self.assertEqual(window._crop_state.snapshot, edited)

    def test_invalid_fixed_editor_and_overlay_contexts_reject_manual_approximation(self):
        with shown_window(with_image=False) as (window, root):
            self.assertFalse(window._apply_crop_approximation())
            photo = create_test_image(root / 'photo.png', size=(1400, 1300))
            self.assertTrue(window.open_image_from_path(str(photo)))
            self.assertFalse(window._apply_crop_approximation())
            raw = CropBox.from_size(80, 85, 460, 350)
            self.select(window, raw)

            window._on_crop_size_edit_started()
            self.assertFalse(window._action_panel.btn_approximate.isEnabled())
            self.assertFalse(window._apply_crop_approximation())
            window._on_crop_size_edit_finished()

            edit = QtWidgets.QLineEdit(window)
            edit.show()
            edit.setFocus()
            get_qapplication().processEvents()
            QtTest.QTest.keyClick(edit, QtCore.Qt.Key.Key_D)
            self.assertEqual(edit.text(), 'd')
            self.assertEqual(window._crop_state.snapshot.confirmed, raw)
            edit.hide()

            window.btn_crop_presets.click()
            QtTest.QTest.keyClick(window.crop_preset_panel.close_button, QtCore.Qt.Key.Key_D)
            self.assertFalse(window._apply_crop_approximation())
            self.assertEqual(window._crop_state.snapshot.confirmed, raw)
            window.crop_preset_panel.close_panel()
            window.pin_current_rect()
            self.assertFalse(window._action_panel.btn_approximate.isEnabled())
            self.assertFalse(window._apply_crop_approximation())

    def test_save_f_and_other_edits_do_not_trigger_automatic_approximation(self):
        with shown_window(image_size=(1600, 1450), another_image=True) as (window, root):
            second = root / 'second.png'
            window.chk_approximate_crop.setChecked(True)
            self.drag(window, (150, 180), (1275, 1110))
            approx = window._crop_state.snapshot.confirmed
            with patch.object(application, 'approximate_crop', wraps=approximate_crop) as compute:
                window.nudge_edge('right', 3)
                self.assertEqual(window._crop_state.snapshot.confirmed.right, approx.right + 3)
                get_qapplication().processEvents()
                window.label._finalize_adjust_interaction(QtCore.QPoint())
                QtTest.QTest.keyClick(window.label, QtCore.Qt.Key.Key_Right)
                window.zoom_in()
                window.on_rotate_right_90()
                selection = window._crop_state.snapshot.confirmed
                with window.image.crop(selection.clipped_to_image(*window.image.size).as_tuple()) as expected:
                    success, output = window.save_cropped(None)
                    self.assertTrue(success, output)
                    with Image.open(output) as result:
                        self.assertEqual(result.size, expected.size)
                        self.assertEqual(result.tobytes(), expected.tobytes())
                window.pin_current_rect()
                self.assertTrue(window._crop_state.snapshot.fixed_mode)
                window._prepare_preserve_for_nav()
                self.assertTrue(window.open_image_from_path(str(second), focus_in_browser=True))
                self.assertTrue(window._crop_state.snapshot.fixed_mode)
                compute.assert_not_called()

    def test_invalid_drag_and_right_gesture_leave_automatic_mode_idle(self):
        with shown_window() as (window, _):
            window.chk_approximate_crop.setChecked(True)
            with patch.object(application, 'approximate_crop', wraps=approximate_crop) as compute:
                self.drag(window, (300, 300), (302, 302))
                QtTest.QTest.mouseClick(window.label, QtCore.Qt.MouseButton.RightButton)
                compute.assert_not_called()

    def test_file_drop_loads_the_fixture_without_applying_automatic_approximation(self):
        with shown_window(another_image=True) as (window, root):
            window.chk_approximate_crop.setChecked(True)
            mime = QtCore.QMimeData()
            mime.setUrls([QtCore.QUrl.fromLocalFile(str(root / 'second.png'))])
            position = window.rect().center()
            action = QtCore.Qt.DropAction.CopyAction
            button = QtCore.Qt.MouseButton.LeftButton
            modifiers = QtCore.Qt.KeyboardModifier.NoModifier
            enter = QtGui.QDragEnterEvent(position, action, mime, button, modifiers)
            drop = QtGui.QDropEvent(QtCore.QPointF(position), action, mime, button, modifiers)
            with patch.object(application, 'approximate_crop', wraps=approximate_crop) as compute:
                QtCore.QCoreApplication.sendEvent(window, enter)
                QtCore.QCoreApplication.sendEvent(window, drop)
                compute.assert_not_called()
            self.assertTrue(enter.isAccepted())
            self.assertTrue(drop.isAccepted())
            self.assertEqual(application.vfs_display_name(window.image_path, is_dir=False), 'second.png')
