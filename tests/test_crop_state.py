"""Characterize image-space crop state and the Qt compatibility boundary."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import gazou_kiritori as application
from PIL import Image
from PyQt6 import QtTest
from PyQt6.QtCore import QPoint, QRect, Qt

from crop_geometry import CropBox
from crop_presets import DEFAULT_CROP_PRESETS
from crop_state import CropState
from tests.test_crop_preset_panel import shown_window
from tests.helpers import get_qapplication, temporary_directory


class CropStateTests(unittest.TestCase):
    def test_preset_replaces_a_pinned_size_in_next_image_carry_with_or_without_constraint(self):
        for constrain in (False, True):
            with self.subTest(constrain=constrain), shown_window(image_size=(1600, 1450), another_image=True) as (window, root):
                window.chk_constrain_crop_quick.setChecked(constrain)
                window.label.drag_rect_img = QRect(200, 220, 900, 700)
                window.pin_current_rect()
                panel = window.crop_preset_panel
                window.btn_crop_presets.click()
                cell = panel.grid.visualItemRect(panel.grid.item(0))
                QtTest.QTest.mouseClick(panel.grid.viewport(), Qt.MouseButton.LeftButton, pos=cell.center())
                chosen = CropBox.from_size(288, 213, 1024, 1024)
                self.assertEqual(window._crop_state.snapshot.fixed, chosen)
                for image in ('second.png', 'photo.png'):
                    window._prepare_preserve_for_nav()
                    self.assertTrue(window.open_image_from_path(str(root / image), focus_in_browser=True))
                    snapshot = window._crop_state.snapshot
                    self.assertEqual(snapshot.fixed, chosen)
                    self.assertEqual(snapshot.carry, chosen)
                    self.assertEqual(snapshot.selection_for_save(), chosen)
                    get_qapplication().processEvents()
                window.overwrite_mode = False
                ok, output = window.save_cropped(None)
                self.assertTrue(ok, output)
                with Image.open(output) as saved, window.image.crop(chosen.as_tuple()) as expected:
                    self.assertEqual(saved.size, (1024, 1024))
                    self.assertEqual(saved.tobytes(), expected.tobytes())
                self.assertEqual(window.crop_presets.sizes, DEFAULT_CROP_PRESETS)

    def test_fixed_fit_handles_smaller_equal_and_oversized_axes_independently(self):
        bounds = CropBox.from_size(0, 0, 10, 8)
        for width, height, low, high in (
            (9, 9, (0, -1), (1, 0)), (11, 7, (-1, 0), (0, 1)),
            (11, 9, (-1, -1), (0, 0)), (10, 8, (0, 0), (0, 0)),
        ):
            with self.subTest(size=(width, height)):
                for start, aligned in (((-20, -20), low), ((20, 20), high)):
                    original = CropBox.from_size(*start, width, height)
                    self.assertEqual(
                        original.fit_preserving_size(bounds), CropBox.from_size(*aligned, width, height),
                    )

    def test_fixed_bounds_toggle_rotation_and_navigation_keep_size_and_save_intersection(self):
        get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                left, small, right = (root / name for name in ("a.png", "b.png", "c.png"))
                for path, size in ((left, (16, 14)), (small, (12, 8)), (right, (20, 18))):
                    with Image.new("RGB", size) as image:
                        image.putdata([(x * 11, y * 13, x + y) for y in range(size[1]) for x in range(size[0])])
                        image.save(path)
                self.assertTrue(window.open_image_from_path(str(left)))
                window._on_crop_size_inline_confirmed(10, 10)
                window.chk_constrain_crop_quick.setChecked(True)
                window._prepare_preserve_for_nav()
                self.assertTrue(window.open_image_from_path(str(small), focus_in_browser=True))
                state = window._crop_state
                self.assertEqual(state.snapshot.fixed, CropBox.from_size(2, 0, 10, 10))
                self.assertEqual(state.snapshot.carry, state.snapshot.fixed)

                before = state.snapshot.fixed
                window.chk_constrain_crop_quick.setChecked(False)
                self.assertEqual(before, state.snapshot.fixed)
                state.edit_box(CropBox.from_size(9, 4, 10, 10), fixed=True, confirm=True)
                window.chk_constrain_crop_quick.setChecked(True)
                self.assertEqual(before, state.snapshot.fixed)
                window.on_flip_horizontal()
                window.on_rotate_right_90()
                self.assertEqual(state.snapshot.fixed, CropBox.from_size(-2, 0, 10, 10))
                with window.image.crop((0, 0, 8, 10)) as expected:
                    ok, path = window.save_cropped(None)
                    self.assertTrue(ok, path)
                    with Image.open(path) as output:
                        self.assertEqual(output.size, (8, 10))
                        self.assertEqual(output.tobytes(), expected.tobytes())

                window._prepare_preserve_for_nav()
                self.assertTrue(window.open_image_from_path(str(right), focus_in_browser=True))
                self.assertEqual(state.snapshot.fixed, CropBox.from_size(0, 0, 10, 10))
            finally:
                window.close()

    def test_nudge_keeps_the_legacy_boundary_pixel_and_minimum_edge_spacing(self):
        initial = CropBox(2, 3, 6, 7)
        for side, delta, bounds, expected in (
            ("left", 10, None, (CropBox(4, 3, 6, 7), 2, 4)),
            ("top", -10, (8, 8), (CropBox(2, 0, 6, 7), 3, 0)),
            ("right", 9, (8, 8), (CropBox(2, 3, 8, 7), 5, 7)),
            ("bottom", -9, None, (CropBox(2, 3, 6, 5), 6, 4)),
        ):
            with self.subTest(side=side):
                self.assertEqual(initial.nudge_edge(side, delta, bounds), expected)
        self.assertIsNone(initial.nudge_edge("diagonal", 2, None))

    def test_snapshot_preserves_draft_confirmed_fixed_and_carry_coordinates(self):
        state = CropState()
        free = CropBox.from_size(-3, 2, 8, 5)
        draft = CropBox.from_size(-2, 3, 12, 4)
        state.confirm_selection(free)
        state.edit_box(draft)
        before = state.snapshot
        carry = CropBox.from_size(2, 8, 1, 10)
        fixed = CropBox.from_size(7, 1, 10, 1)
        state.restore_selection(carry, fixed=True, remember=True)
        state.edit_box(fixed, fixed=True)
        active = state.snapshot
        self.assertEqual(before.selection_for_save(), free)
        self.assertIsNone(before.carry)
        self.assertEqual(active.selection_for_save(), fixed)
        self.assertEqual(active.draft, draft)
        self.assertEqual(active.carry, carry)
        self.assertEqual(free.clipped_to_image(10, 10).as_tuple(), (0, 2, 5, 7))
        state.leave_fixed_mode()
        self.assertEqual(state.snapshot.selection_for_save(), free)
        self.assertEqual(active.selection_for_save(), fixed)

    def test_cropper_and_label_use_the_same_half_open_state(self):
        get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                label = window.label
                self.assertIs(window._crop_state, label._crop_state)
                draft = QRect(-4, 2, 1, 9)
                label.drag_rect_img = draft
                window._crop_rect_img = QRect(-3, 2, 10, 9)
                label.fixed_crop_rect_img_base = QRect(3, 2, 1, 1)
                label.fixed_crop_mode = True
                label.fixed_crop_rect_img = QRect(6, 5, 1, 1)
                draft.translate(50, 50)
                retrieved = label.drag_rect_img
                retrieved.translate(50, 50)
                snapshot = window._crop_state.snapshot
                self.assertEqual(snapshot.draft, CropBox(-4, 2, -3, 11))
                self.assertEqual(snapshot.confirmed, CropBox(-3, 2, 7, 11))
                self.assertEqual(snapshot.carry, CropBox(3, 2, 4, 3))
                self.assertEqual(snapshot.selection_for_save(), CropBox(6, 5, 7, 6))
                self.assertTrue(snapshot.fixed_mode)
                self.assertEqual(label.drag_rect_img, QRect(-4, 2, 1, 9))
            finally:
                window.close()

    def test_each_orientation_matches_qrect_legacy_for_positive_and_inverted_boxes(self):
        width, height = 11, 7
        rects = (
            QRect(-2, -1, 8, 6), QRect(10, 6, 1, 1), QRect(5, 6, -2, -3),
            QRect(4, 5, 0, 2), QRect(4, 5, 2, 0), QRect(0, 0, 11, 7),
        )
        for operation in ("flip_h", "flip_v", "rot_left_90", "rot_right_90"):
            for rect in rects:
                with self.subTest(operation=operation, rect=rect):
                    if operation.startswith("rot_"):
                        x, y, w, h = rect.normalized().getRect()
                    else:
                        x, y, w, h = rect.getRect()
                    expected = None
                    if w > 0 and h > 0:
                        coords = {
                            "flip_h": (width - x - w, y, w, h),
                            "flip_v": (x, height - y - h, w, h),
                            "rot_left_90": (y, width - x - w, h, w),
                            "rot_right_90": (height - y - h, x, h, w),
                        }
                        expected = CropBox.from_size(*coords[operation])
                    self.assertEqual(
                        CropBox.from_size(*rect.getRect()).transformed(operation, (width, height)), expected,
                    )

    def test_free_nudge_pin_fixed_nudge_and_unfix_keep_distinct_carry(self):
        get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                path = root / "photo.png"
                with Image.new("RGB", (10, 8)) as source:
                    source.save(path)
                self.assertTrue(window.open_image_from_path(str(path)))
                window.label.drag_rect_img = QRect(2, 2, 4, 4)
                self.assertEqual(window.nudge_edge("right", 1), 1)
                free = CropBox(2, 2, 7, 6)
                self.assertEqual(window._crop_state.snapshot.selection_for_save(), free)
                window.pin_current_rect()
                self.assertEqual(window._crop_state.snapshot.carry, free)
                self.assertEqual(window.nudge_edge("left", 1), 1)
                fixed = CropBox(3, 2, 7, 6)
                snapshot = window._crop_state.snapshot
                self.assertEqual(snapshot.draft, free)
                self.assertEqual(snapshot.confirmed, fixed)
                self.assertEqual(snapshot.selection_for_save(), fixed)
                self.assertEqual(snapshot.carry, free)
                window.unfix_fixed_mode()
                self.assertEqual(window._crop_state.snapshot.draft, fixed)
                self.assertEqual(window._crop_state.snapshot.selection_for_save(), fixed)
            finally:
                window.close()

    def test_adjustment_updates_size_and_visible_panel_before_selection_and_preview(self):
        app = get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                label = window.label
                label.fixedSelectionMade.disconnect(window.on_fixed_crop_move)
                events = []
                rect = QRect(2, 3, 5, 4)
                label.fixed_crop_mode = True
                label.fixed_crop_rect_img = rect
                label.fixedSelectionMade.connect(
                    lambda _r, _p: events.append(("selection", label.fixed_crop_size)),
                )
                with (
                    patch.object(window, "update_crop_size_label",
                                 side_effect=lambda r, **_: events.append(("size", r))),
                    patch.object(window, "show_action_panel",
                                 side_effect=lambda _r, fixed: events.append(("panel", fixed))),
                    patch.object(window, "safe_update_preview",
                                 side_effect=lambda r: events.append(("preview", r))),
                ):
                    label._finalize_adjust_interaction(QPoint(7, 7))
                    self.assertEqual(events, [("size", rect), ("panel", True), ("selection", (5, 4))])
                    app.processEvents()
                    self.assertEqual(events[-1], ("preview", rect))
                    self.assertEqual(label.fixed_crop_rect_img_base, rect)
                    window._panel_hidden_by_user = True
                    events.clear()
                    label._finalize_adjust_interaction(QPoint(7, 7))
                    app.processEvents()
                    self.assertEqual(events, [("size", rect), ("selection", (5, 4)), ("preview", rect)])
            finally:
                window.close()

    def test_cancel_after_unfix_clears_selection_but_retains_last_preview(self):
        app = get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                image_path = root / "asymmetric.png"
                with Image.new("RGB", (10, 8), "red") as source:
                    source.putpixel((3, 3), (5, 20, 150))
                    source.save(image_path)
                self.assertTrue(window.open_image_from_path(str(image_path)))
                window.label.drag_rect_img = QRect(2, 2, 5, 4)
                window.pin_current_rect()
                window.unfix_fixed_mode()
                app.processEvents()
                window.safe_update_preview(window._crop_rect_img)
                preview = window.preview_label.pixmap().toImage()
                self.assertFalse(preview.isNull())

                window.on_action_cancel()
                app.processEvents()

                self.assertEqual(window._crop_state.snapshot, CropState().snapshot)
                self.assertEqual(window.preview_label.pixmap().toImage(), preview)
                self.assertIsNone(window._action_panel)
            finally:
                window.close()

    def test_translation_keeps_detached_panels_until_a_fixed_drag_reattaches_them(self):
        app = get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                events = []
                panel = SimpleNamespace(
                    isVisible=lambda: True, move=lambda _pos: events.append("panel"),
                )
                overlay = SimpleNamespace(isVisible=lambda: True)
                window._action_panel_detached = True
                window._nudge_detached = True
                rect = QRect(1, 2, 5, 4)
                window._crop_state.edit_box(CropBox.from_size(*rect.getRect()), fixed=True, confirm=True)
                with (
                    patch.object(window, "_action_panel", panel),
                    patch.object(window, "_nudge_overlay", overlay, create=True),
                    patch.object(window, "_compute_action_panel_pos", return_value=QPoint(4, 5)),
                    patch.object(window, "_position_nudge_overlay_above_action",
                                 side_effect=lambda *_a, **_k: events.append("nudge")),
                    patch.object(window, "update_crop_size_label",
                                 side_effect=lambda *_a, **_k: events.append("size")),
                    patch.object(window, "safe_update_preview",
                                 side_effect=lambda _r: events.append("preview")),
                ):
                    window.label.selectionTranslated.emit(rect, True)
                    self.assertEqual(events, ["size"])
                    app.processEvents()
                    self.assertEqual(events, ["size", "preview"])
                    events.clear()
                    window.label.fixedDragMoving.emit()
                    window.label.fixedDragMoved.emit(rect)
                    self.assertFalse(window._action_panel_detached)
                    self.assertFalse(window._nudge_detached)
                    self.assertEqual(events, ["panel", "nudge", "size"])
                    app.processEvents()
                    self.assertEqual(events, ["panel", "nudge", "size", "preview"])
            finally:
                window.close()

    def test_nudge_resume_keeps_user_hidden_overlay_hidden(self):
        get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                with patch.object(window, "ensure_nudge_visibility") as ensure:
                    window._panel_hidden_by_user = True
                    window.label.resumeNudge.emit()
                    ensure.assert_not_called()
                    window._panel_hidden_by_user = False
                    window.label.resumeNudge.emit()
                    ensure.assert_called_once_with()
            finally:
                window.close()

    def test_original_fixed_carry_survives_orientation_and_output_matches_pixels(self):
        get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                original = root / "photo.png"
                with Image.new("RGB", (10, 6)) as source:
                    source.putdata([(x * 20, y * 35, x + y) for y in range(6) for x in range(10)])
                    source.save(original)
                self.assertTrue(window.open_image_from_path(str(original)))
                initial = QRect(-1, 2, 6, 3)
                window.label.fixed_crop_mode = True
                window.label.fixed_crop_rect_img = initial
                window.label.fixed_crop_rect_img_base = initial
                window._crop_rect_img = initial
                window.on_flip_horizontal()
                window.on_rotate_right_90()
                expected = CropBox(1, 5, 4, 11)
                snapshot = window._crop_state.snapshot
                self.assertEqual(snapshot.fixed, expected)
                self.assertEqual(snapshot.confirmed, expected)
                self.assertEqual(snapshot.carry, CropBox(-1, 2, 5, 5))
                ok, output_path = window.save_cropped(None)
                self.assertTrue(ok, output_path)
                with (
                    Image.open(original) as source,
                    source.transpose(Image.Transpose.FLIP_LEFT_RIGHT) as mirrored,
                    mirrored.transpose(Image.Transpose.ROTATE_270) as rotated,
                    rotated.crop((1, 5, 4, 10)) as expected_image,
                    Image.open(Path(output_path)) as output,
                ):
                    self.assertEqual(output.size, (3, 5))
                    self.assertEqual(output.tobytes(), expected_image.tobytes())
            finally:
                window.close()

    def test_fixed_carry_then_overwrite_reopens_the_expected_pixels(self):
        get_qapplication()
        with temporary_directory() as root:
            with patch.object(application, "__file__", str(root / "gazou_kiritori.py")):
                window = application.CropperApp()
            try:
                first = root / "a.png"
                second = root / "b.png"
                with Image.new("RGB", (10, 8), "red") as source:
                    source.save(first)
                    source.putdata([(x * 21, y * 31, x + y) for y in range(8) for x in range(10)])
                    source.save(second)
                    first_box = CropBox(2, 2, 7, 6)
                    expected = source.crop(first_box.as_tuple())
                self.assertTrue(window.open_image_from_path(str(first)))
                window.label.drag_rect_img = QRect(2, 2, 5, 4)
                window.pin_current_rect()
                window._prepare_preserve_for_nav()
                self.assertTrue(window.open_image_from_path(str(second), focus_in_browser=True))
                self.assertEqual(window._crop_state.snapshot.fixed, first_box)
                self.assertEqual(window._crop_state.snapshot.carry, first_box)

                window.overwrite_mode = True
                ok, output_path = window.save_cropped(None)

                self.assertTrue(ok, output_path)
                self.assertEqual(Path(output_path).resolve(), second.resolve())
                with expected, Image.open(second) as result:
                    self.assertEqual(result.size, (5, 4))
                    self.assertEqual(result.tobytes(), expected.tobytes())
                    self.assertEqual(window.image.tobytes(), expected.tobytes())
                self.assertTrue(window._crop_state.snapshot.fixed_mode)
                self.assertEqual(window._crop_state.snapshot.fixed, CropBox(0, 0, 5, 4))
            finally:
                window.close()
