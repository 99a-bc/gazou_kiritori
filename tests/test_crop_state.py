"""Characterize image-space crop state and the Qt compatibility boundary."""

import unittest
from unittest.mock import patch

import gazou_kiritori as application
from PyQt6.QtCore import QRect

from crop_geometry import CropBox
from crop_state import CropState
from tests.helpers import get_qapplication, temporary_directory


class CropStateTests(unittest.TestCase):
    def test_snapshot_preserves_draft_confirmed_fixed_and_carry_coordinates(self):
        state = CropState()
        free = CropBox.from_size(-3, 2, 8, 5)
        draft = CropBox.from_size(-2, 3, 12, 4)
        state.update(confirmed=free, draft=draft)
        before = state.snapshot
        carry = CropBox.from_size(2, 8, 1, 10)
        fixed = CropBox.from_size(7, 1, 10, 1)
        state.update(carry=carry, fixed=fixed, fixed_mode=True)
        active = state.snapshot
        self.assertEqual(before.selection_for_save(), free)
        self.assertIsNone(before.carry)
        self.assertEqual(active.selection_for_save(), fixed)
        self.assertEqual(active.draft, draft)
        self.assertEqual(active.carry, carry)
        self.assertEqual(free.clipped_to_image(10, 10).as_tuple(), (0, 2, 5, 7))
        state.update(fixed=None, fixed_mode=False)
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
