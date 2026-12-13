import unittest

from PIL import Image
from crop_geometry import CropBox
from tests.test_crop_preset_panel import shown_window
from PyQt6 import QtCore, QtTest


class FixedResizeBoundaryTests(unittest.TestCase):
    def drag(self, window, handle, steps):
        label = window.label
        button = QtCore.Qt.MouseButton.LeftButton
        rect = label._edit_rect_label()
        x = rect.left() if "l" in handle else rect.right() if "r" in handle else rect.center().x()
        y = rect.top() if "t" in handle else rect.bottom() if "b" in handle else rect.center().y()
        QtTest.QTest.mousePress(label, button, pos=QtCore.QPoint(x, y))
        pos = QtCore.QPoint(x, y)
        try:
            self.assertEqual(label._resize_handle, handle)
            for target, expected in steps:
                pos = QtCore.QPoint(*label.image_to_label_coords(*target))
                QtTest.QTest.mouseMove(label, pos)
                self.assertEqual(label._edit_rect_img().getCoords(), expected, target)
        finally:
            QtTest.QTest.mouseRelease(label, button, pos=pos)
        self.assertIsNone(label._resize_handle)
        box = window._crop_state.snapshot.selection_for_save()
        self.assertEqual(box.as_tuple(), (expected[0], expected[1], expected[2]+1, expected[3]+1))

    def test_all_handles_stop_at_edges_and_shrink_on_return(self):
        with shown_window(image_size=(320, 240)) as (window, _):
            window.resize(1600, 1000)
            window.show_image()
            window.constrain_crop_to_image = True
            for handle in ("ml", "mr", "tm", "bm", "tl", "tr", "bl", "br"):
                with self.subTest(handle=handle):
                    window._apply_fixed_size((160, 120))
                    window.set_adjust_mode(True)
                    steps = []
                    for inset in (20, 0, -10, -200, 15):
                        x = inset if "l" in handle else 319-inset if "r" in handle else 160
                        y = inset if "t" in handle else 239-inset if "b" in handle else 120
                        i = max(inset, 0)
                        steps.append(((x, y), (i if "l" in handle else 80, i if "t" in handle else 60,
                                               319-i if "r" in handle else 239, 239-i if "b" in handle else 179)))
                    self.drag(window, handle, steps)

    def test_free_fixed_and_unconstrained_at_zoom_and_pan(self):
        with shown_window(image_size=(320, 240)) as (window, _):
            window.resize(1600, 1000)
            window.show_image()
            window.zoom_scale = 4.0
            window.label._pan_offset_x = 37
            window.label._pan_offset_y = 23
            window.show_image()
            self.assertFalse(window.label._view_rect_scaled.topLeft().isNull())
            for fixed in (False, True):
                for constrained in (False, True):
                    with self.subTest(fixed=fixed, constrained=constrained):
                        window.constrain_crop_to_image = constrained
                        window._crop_state.restore_selection(CropBox(80, 60, 240, 180), fixed=fixed)
                        window.set_adjust_mode(True)
                        self.drag(window, "mr", [((380, 120), (80, 60, 319 if constrained else 380, 179))])

    def test_aspect_corner_with_snap_and_oversized_axis(self):
        with shown_window(image_size=(320, 240)) as (window, _):
            window.resize(1600, 1000)
            window.show_image()
            window.constrain_crop_to_image = True
            for action in (window.act_multiple_32, window.act_multiple_64):
                window._apply_fixed_size((128, 128))
                window.set_adjust_mode(True)
                action.setChecked(True)
                self.assertTrue(window.multiple_lock_enabled)
                self.assertFalse(window.label.adjust_mode)
                action.setChecked(False)
                window.set_adjust_mode(True)
                window.set_aspect_lock(True)
                self.drag(window, "br", [((400, 360), (96, 56, 279, 239)),
                                          ((278, 238), (96, 56, 278, 238))])
                window.set_aspect_lock(False)
            window._apply_fixed_size((400, 120))
            window.set_adjust_mode(True)
            self.drag(window, "br", [((420, 280), (-40, 60, 359, 239)),
                                      ((339, 179), (-40, 60, 339, 179))])

    def test_preview_and_saved_pixels_after_drag(self):
        with shown_window(with_image=False) as (window, root):
            window.resize(1600, 1000)
            source = Image.linear_gradient("L").resize((320, 240)).convert("RGB")
            source.save(root / "gradient.png")
            window.open_image_from_path(str(root / "gradient.png"))
            window.constrain_crop_to_image = True
            window._apply_fixed_size((160, 120))
            window.set_adjust_mode(True)
            self.drag(window, "bm", [((160, 350), (80, 60, 239, 239))])
            QtTest.QTest.qWait(100)
            self.assertEqual(window.crop_size_label.text(), "160 x 180")
            painted = window.preview_label.pixmap().toImage()
            window.update_preview(QtCore.QRect(80, 60, 160, 180))
            self.assertEqual(painted, window.preview_label.pixmap().toImage())
            output = root / "output"
            output.mkdir()
            window.save_folder = str(output)
            window.save_dest_mode = "custom"
            window.overwrite_mode = False
            ok, path = window.save_cropped(None)
            self.assertTrue(ok)
            with Image.open(path) as saved:
                self.assertEqual(saved.size, (160, 180))
                self.assertEqual(saved.tobytes(), source.crop((80, 60, 240, 240)).tobytes())
