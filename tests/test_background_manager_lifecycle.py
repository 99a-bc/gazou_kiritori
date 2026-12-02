"""Verify background manager ownership without loading any model."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, patch

import gazou_kiritori as application
import background_removal as background

from PIL import Image


class BackgroundManagerLifecycleTests(unittest.TestCase):
    def test_backend_is_lazy_and_closed_on_switch_and_on_close(self):
        first_key, second_key = tuple(background.get_available_bg_models())[:2]
        first = Mock()
        second = Mock()
        fake_factory = Mock(side_effect=[first, second])
        kinds = {
            background.get_available_bg_models()[key].kind: fake_factory
            for key in (first_key, second_key)
        }
        with (
            patch.dict(background._BACKEND_REGISTRY, kinds),
            patch.object(background, "_auto_device", return_value="cpu"),
            Image.new("RGB", (3, 2)) as image,
            Image.new("RGBA", (3, 2), (11, 34, 56, 128)) as output,
        ):
            first.remove.return_value = output
            second.remove.return_value = output
            manager = background.BackgroundRemovalManager(first_key)
            fake_factory.assert_not_called()
            self.assertIs(manager.remove_background(image), output)
            self.assertEqual(output.getpixel((0, 0)), (11, 34, 56, 128))
            manager.set_model(second_key)
            first.close.assert_called_once_with()
            self.assertEqual(fake_factory.call_count, 1)
            self.assertIs(manager.remove_background(image), output)
            manager.close()
            manager.close()
            second.close.assert_called_once_with()
            self.assertEqual(fake_factory.call_count, 2)

    def test_window_model_switch_releases_previous_manager_and_persists_key(self):
        first = Mock()
        main = SimpleNamespace(
            bg_manager=first,
            bg_model_key="old",
            _get_bg_models_dict=lambda: {},
            _update_bg_remove_button_enabled=Mock(),
            settings=Mock(),
        )
        main._release_background_manager = MethodType(application.CropperApp._release_background_manager, main)
        application.CropperApp._set_bg_model_key(main, "new")
        first.close.assert_called_once_with()
        self.assertIsNone(main.bg_manager)
        self.assertEqual(main.bg_model_key, "new")
        main.settings.setValue.assert_called_once_with("bg_model_key", "new")
        main._update_bg_remove_button_enabled.assert_called_once_with()
        main._release_background_manager()
        first.close.assert_called_once_with()
