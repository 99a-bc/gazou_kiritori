"""Characterization tests for the current save naming and image output paths."""

from __future__ import annotations

import os
import unittest
import zipfile
from collections import OrderedDict
from contextlib import ExitStack
from io import BytesIO
from pathlib import Path
from types import MethodType, SimpleNamespace
from unittest import mock

# The application deliberately preloads Torch before importing PyQt6. Import it
# before QtCore so discovery keeps the production import order.
import gazou_kiritori as application
import image_save

try:
    from tests.helpers import temporary_directory
except ModuleNotFoundError:
    from helpers import temporary_directory  # type: ignore[no-redef]

from PIL import Image, ImageDraw, PngImagePlugin
from PyQt6 import QtCore


SAVE_METHODS = (
    "_set_editable_image",
    "_ensure_jpeg_compatible",
    "_get_image_source_dir",
    "_output_name_from_image_path",
    "_effective_save_folder",
    "_resolve_batch_save_root",
    "_build_batch_output_path",
    "_reopen_saved_image",
    "save_cropped",
)


def _pattern_image(
    size: tuple[int, int],
    *,
    mode: str = "RGB",
) -> Image.Image:
    """Return a small image whose coordinates can be recovered from its pixels."""
    image = Image.new(mode, size)
    pixels: list[tuple[int, ...]] = []
    for y in range(size[1]):
        for x in range(size[0]):
            rgb = (
                (x * 31 + y * 7) % 256,
                (x * 11 + y * 47) % 256,
                (x * 29 + y * 19) % 256,
            )
            pixels.append(rgb if mode == "RGB" else (*rgb, 40 + (x + y) % 216))
    image.putdata(pixels)
    return image


def _bind_save_methods(subject: SimpleNamespace) -> SimpleNamespace:
    for method_name in SAVE_METHODS:
        method = getattr(application.CropperApp, method_name)
        setattr(subject, method_name, MethodType(method, subject))
    return subject


def _save_subject(
    image: Image.Image,
    image_path: str | os.PathLike[str],
    save_folder: str | os.PathLike[str] | None,
    rect: tuple[int, int, int, int] | None,
    *,
    overwrite: bool = False,
    alpha_output_format: str = "png",
) -> SimpleNamespace:
    label = SimpleNamespace(
        fixed_crop_mode=False,
        fixed_crop_rect_img=None,
        fixed_crop_rect_img_base=None,
        label_to_image_coords=lambda x, y: (int(x), int(y)),
    )
    subject = SimpleNamespace(
        image=image,
        image_path=str(image_path),
        save_folder="" if save_folder is None else str(save_folder),
        save_dest_mode="same",
        overwrite_mode=overwrite,
        alpha_output_format=alpha_output_format,
        folder="",
        label=label,
        _crop_rect=None,
        _crop_rect_img=None if rect is None else QtCore.QRect(*rect),
        _suppress_save_dialog_paths=set(),
        _preserve_ui_on_next_load=None,
        model=None,
        _batch_transform_ops=[],
        _update_last_saved_size_from_path=lambda _path: None,
        _snapshot_adjust_state=lambda: {},
        open_image_from_path=lambda _path: None,
    )
    return _bind_save_methods(subject)


def _assert_same_pixels(
    testcase: unittest.TestCase,
    actual_path: str | os.PathLike[str],
    expected: Image.Image,
    *,
    expected_format: str,
) -> None:
    with Image.open(actual_path) as actual:
        actual.load()
        testcase.assertEqual(actual.format, expected_format)
        testcase.assertEqual(actual.mode, expected.mode)
        testcase.assertEqual(actual.size, expected.size)
        testcase.assertEqual(actual.tobytes(), expected.tobytes())


class OutputNamingCharacterizationTests(unittest.TestCase):
    def test_batch_keeps_legacy_basename_collisions_across_inner_directories(self):
        with temporary_directory() as root:
            archive = root / "shared.zip"
            first = application.make_zip_uri(str(archive), "first/same.png")
            second = application.make_zip_uri(str(archive), "second/same.png")
            subject = _bind_save_methods(SimpleNamespace(overwrite_mode=True))
            self.assertEqual(subject._build_batch_output_path(root, first), root / "same.png")
            self.assertEqual(subject._build_batch_output_path(root, second), root / "same.png")
            subject.overwrite_mode = False
            output = subject._build_batch_output_path(root, first)
            self.assertEqual(output.name, "same_cropped.png")
            output.touch()
            self.assertEqual(subject._build_batch_output_path(root, second).name, "same_cropped_002.png")

    def test_single_output_name_preserves_physical_basename_edge_cases(self) -> None:
        cases = (
            ("photo.png", "photo.png"),
            ("file with spaces.jpg", "file with spaces.jpg"),
            ("日本語 画像.webp", "日本語 画像.webp"),
            ("many.dots.in.name.PNG", "many.dots.in.name.PNG"),
            ("UPPER.JPEG", "UPPER.JPEG"),
            ("extensionless", "extensionless"),
        )
        with temporary_directory(prefix="gazou-kiritori-save-name-") as root:
            subject = _bind_save_methods(SimpleNamespace(image_path=""))
            for filename, expected in cases:
                with self.subTest(filename=filename):
                    subject.image_path = str(root / filename)
                    self.assertEqual(subject._output_name_from_image_path(), expected)

            subject.image_path = ""
            self.assertEqual(subject._output_name_from_image_path(), "cropped")

    def test_single_output_name_uses_archive_entry_basename(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-save-name-") as root:
            subject = _bind_save_methods(SimpleNamespace(image_path=""))
            archive_path = root / "outer archive!.zip"
            cases = (
                (
                    application.make_zip_uri(
                        str(archive_path),
                        "sub folder/日本語.image.PNG",
                    ),
                    "日本語.image.PNG",
                ),
                (
                    application.make_zip_uri("memzip:save-name", "deep/photo.JPG"),
                    "photo.JPG",
                ),
                (
                    application.make_zip_uri(str(archive_path), ""),
                    archive_path.name,
                ),
            )
            for image_path, expected in cases:
                with self.subTest(image_path=image_path):
                    subject.image_path = image_path
                    self.assertEqual(subject._output_name_from_image_path(), expected)

    def test_single_sequence_starts_at_001_and_skips_existing_numbers(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-save-sequence-") as root:
            source = root / "source" / "日本 語.photo.final.PNG"
            output = root / "output"
            output.mkdir()
            image = _pattern_image((4, 3))
            try:
                source.parent.mkdir()
                image.save(source, format="PNG")
                first = output / "日本 語.photo.final_cropped_001.png"
                second = output / "日本 語.photo.final_cropped_002.png"
                first.write_bytes(b"first sentinel")
                second.write_bytes(b"second sentinel")

                subject = _save_subject(image, source, output, (0, 0, 2, 2))
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)
                self.assertEqual(Path(saved).name, "日本 語.photo.final_cropped_003.png")
                self.assertEqual(first.read_bytes(), b"first sentinel")
                self.assertEqual(second.read_bytes(), b"second sentinel")

                ok, saved_again = subject.save_cropped(None)
                self.assertTrue(ok, saved_again)
                self.assertEqual(
                    Path(saved_again).name,
                    "日本 語.photo.final_cropped_004.png",
                )
            finally:
                image.close()

    def test_batch_sequence_starts_unnumbered_then_uses_002_and_flattens_zip(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-batch-name-") as root:
            subject = _bind_save_methods(SimpleNamespace(overwrite_mode=False))
            archive = root / "archive.zip"
            first_uri = application.make_zip_uri(str(archive), "one/photo.png")
            second_uri = application.make_zip_uri(str(archive), "two/photo.png")

            first = subject._build_batch_output_path(root, first_uri)
            self.assertEqual(first.name, "photo_cropped.png")
            first.write_bytes(b"first")
            second = subject._build_batch_output_path(root, second_uri)
            self.assertEqual(second.name, "photo_cropped_002.png")
            second.write_bytes(b"second")
            third = subject._build_batch_output_path(root, first_uri)
            self.assertEqual(third.name, "photo_cropped_003.png")

    def test_batch_names_normalize_extensions_and_overwrite_has_no_suffix(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-batch-name-") as root:
            subject = _bind_save_methods(SimpleNamespace(overwrite_mode=True))
            cases = (
                ("file with spaces.JPG", "file with spaces.jpg"),
                ("日本語.multi.part.PNG", "日本語.multi.part.png"),
                ("extensionless", "extensionless.png"),
                ("unsupported.xyz", "unsupported.png"),
            )
            for source_name, expected in cases:
                with self.subTest(source_name=source_name):
                    candidate = subject._build_batch_output_path(
                        root,
                        str(root / source_name),
                    )
                    self.assertEqual(candidate.name, expected)

    @unittest.skipUnless(os.name == "nt", "records Windows filename semantics")
    def test_batch_case_only_collision_is_seen_as_existing_on_windows(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-batch-case-") as root:
            subject = _bind_save_methods(SimpleNamespace(overwrite_mode=False))
            (root / "Photo_cropped.PNG").write_bytes(b"case-only collision")

            candidate = subject._build_batch_output_path(
                root,
                str(root / "photo.png"),
            )

            self.assertEqual(candidate.name, "photo_cropped_002.png")


class SaveDestinationCharacterizationTests(unittest.TestCase):
    def test_source_directory_resolves_physical_zip_and_nested_zip(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-save-dest-") as root:
            subject = _bind_save_methods(SimpleNamespace())
            physical = root / "plain" / "photo.png"
            archive = root / "archives" / "outer.zip"
            zip_uri = application.make_zip_uri(
                str(archive),
                "subdir/photo.png",
            )
            inner_id = "memzip:save-destination-inner"
            outer_id = "memzip:save-destination-outer"
            nested_uri = application.make_zip_uri(inner_id, "photo.png")
            saved_meta = {
                key: dict(value) for key, value in application._MEM_ZIP_META.items()
            }
            try:
                application._MEM_ZIP_META[inner_id] = {
                    "outer": outer_id,
                    "inner": "inner-most.zip",
                }
                application._MEM_ZIP_META[outer_id] = {
                    "outer": str(archive),
                    "inner": "middle.zip",
                }

                self.assertEqual(
                    Path(subject._get_image_source_dir(str(physical))),
                    physical.parent,
                )
                self.assertEqual(
                    Path(subject._get_image_source_dir(zip_uri)),
                    archive.parent,
                )
                self.assertEqual(
                    Path(subject._get_image_source_dir(nested_uri)),
                    archive.parent,
                )
            finally:
                application._MEM_ZIP_META.clear()
                application._MEM_ZIP_META.update(saved_meta)

    def test_effective_save_folder_prefers_explicit_then_source_then_browser(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-effective-dest-") as root:
            source = root / "source" / "photo.png"
            explicit = root / "explicit" / ".." / "explicit"
            subject = _bind_save_methods(
                SimpleNamespace(
                    save_folder=str(explicit),
                    image_path=str(source),
                    folder=str(root / "browser"),
                )
            )
            self.assertEqual(
                subject._effective_save_folder(),
                os.path.normpath(str(explicit)),
            )

            subject.save_folder = ""
            self.assertEqual(
                Path(subject._effective_save_folder()),
                source.parent,
            )

            subject.image_path = ""
            self.assertEqual(
                Path(subject._effective_save_folder()),
                root / "browser",
            )

    def test_batch_save_root_resolves_custom_physical_and_zip_sources(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-batch-dest-") as root:
            custom = root / "custom"
            archive = root / "archives" / "source.zip"
            physical = root / "physical" / "photo.png"
            zip_uri = application.make_zip_uri(
                str(archive),
                "subdir/photo.png",
            )
            subject = _bind_save_methods(
                SimpleNamespace(
                    save_folder=str(custom),
                    save_dest_mode="custom",
                )
            )
            self.assertEqual(subject._resolve_batch_save_root(str(physical)), custom)
            self.assertEqual(subject._resolve_batch_save_root(zip_uri), custom)

            subject.save_folder = ""
            subject.save_dest_mode = "same"
            self.assertEqual(
                subject._resolve_batch_save_root(str(physical)),
                physical.parent,
            )
            self.assertEqual(
                subject._resolve_batch_save_root(zip_uri),
                archive.parent,
            )

    def test_missing_nested_registration_does_not_fall_back_to_working_directory(self) -> None:
        """The previous implementation returned the process working directory."""
        subject = _bind_save_methods(SimpleNamespace(save_folder="", save_dest_mode="same"))
        nested_uri = application.make_zip_uri("memzip:missing-batch-test", "deep/photo.png")
        with self.assertRaises(FileNotFoundError):
            subject._resolve_batch_save_root(nested_uri)
        with temporary_directory() as root:
            subject.save_folder = str(root / "explicit")
            subject.save_dest_mode = "custom"
            self.assertEqual(subject._resolve_batch_save_root(nested_uri), root / "explicit")

    def test_cyclic_nested_registration_is_rejected(self) -> None:
        subject = _bind_save_methods(SimpleNamespace(save_folder="", save_dest_mode="same"))
        key = "memzip:cyclic-batch-test"
        uri = application.make_zip_uri(key, "photo.png")
        with mock.patch.dict(application._MEM_ZIP_META, {key: {"outer": key}}):
            with self.assertRaises(FileNotFoundError):
                subject._resolve_batch_save_root(uri)

    def test_real_batch_outputs_from_two_nested_levels_have_the_right_destination(self) -> None:
        def archive_bytes(name, data):
            with BytesIO() as mem:
                with zipfile.ZipFile(mem, "w") as archive:
                    archive.writestr(name, data)
                return mem.getvalue()

        with temporary_directory() as root, _pattern_image((6, 4)) as pattern, ExitStack() as cleanup:
            from PyQt6 import QtWidgets

            container = root / "日本語"
            container.mkdir()
            archive_path = container / "外側.zip"
            with BytesIO() as buffer:
                pattern.save(buffer, format="PNG")
                inner_bytes = archive_bytes("見本.png", buffer.getvalue())
            archive_path.write_bytes(archive_bytes("middle.zip", archive_bytes("inner.zip", inner_bytes)))
            registry = application.MemZipRegistry()
            readers = application.ArchiveReaderCache()
            cleanup.callback(readers.clear)
            cleanup.callback(application._zip_index_lower.cache_clear)
            progress = mock.Mock()
            progress.wasCanceled.return_value = False
            with (
                mock.patch.object(application, "_ARCHIVE_READER_CACHE", readers),
                mock.patch.object(application, "_MEM_ZIP_REGISTRY", registry),
                mock.patch.object(application, "_MEM_ZIP_META", registry.metadata_by_id),
                mock.patch.object(application, "_MEM_ZIP_BYTES", registry.bytes_by_id),
                mock.patch.object(application, "_MEM_ZIP_COUNTER", 0),
                mock.patch.object(QtWidgets, "QProgressDialog", return_value=progress),
                mock.patch.object(QtWidgets.QApplication, "processEvents"),
                mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.StandardButton.Yes),
                mock.patch.object(QtWidgets.QMessageBox, "information") as result,
            ):
                middle = application.vfs_listdir(str(archive_path))[0]["uri"]
                inner = application.vfs_listdir(middle)[0]["uri"]
                image_uri = application.vfs_listdir(inner)[0]["uri"]
                for mode, overwrite, target in (
                    ("same", False, container / "見本_cropped.png"),
                    ("same", True, container / "見本.png"),
                    ("custom", False, root / "custom" / "見本_cropped.png"),
                    ("custom", True, root / "custom" / "見本.png"),
                ):
                    with self.subTest(mode=mode, overwrite=overwrite):
                        subject = _save_subject(pattern, image_uri, None, (1, 1, 3, 2), overwrite=overwrite)
                        subject.image_list = [image_uri]
                        subject.save_dest_mode = mode
                        if mode == "custom":
                            subject.save_folder = str(target.parent)
                        self.assertEqual(subject._get_image_source_dir(image_uri), str(container))
                        application.CropperApp.on_batch_crop_clicked(subject)
                        with pattern.crop((1, 1, 4, 3)) as expected:
                            _assert_same_pixels(self, target, expected, expected_format="PNG")
                        self.assertIn("成功: 1 件", result.call_args.args[2])
                self.assertEqual(sorted(path.name for path in root.iterdir()), ["custom", "日本語"])

    def test_single_save_defaults_to_physical_zip_and_outer_zip_directories(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-single-dest-") as root:
            image = _pattern_image((4, 3))
            saved_meta = {
                key: dict(value) for key, value in application._MEM_ZIP_META.items()
            }
            try:
                physical_source = root / "physical" / "plain.png"
                physical_source.parent.mkdir()
                image.save(physical_source, format="PNG")

                archive = root / "archive-source" / "outer.zip"
                archive.parent.mkdir()
                zip_uri = application.make_zip_uri(
                    str(archive),
                    "subdir/inside.png",
                )

                mem_id = "memzip:single-save-current-behavior"
                application._MEM_ZIP_META[mem_id] = {
                    "outer": str(archive),
                    "inner": "nested/inner.zip",
                }
                nested_uri = application.make_zip_uri(
                    mem_id,
                    "deep/nested.png",
                )

                cases = (
                    (physical_source, physical_source.parent, "plain"),
                    (zip_uri, archive.parent, "inside"),
                    (nested_uri, archive.parent, "nested"),
                )
                for image_path, expected_parent, base in cases:
                    with self.subTest(image_path=str(image_path)):
                        subject = _save_subject(
                            image,
                            image_path,
                            None,
                            (0, 0, 2, 2),
                        )
                        ok, saved = subject.save_cropped(None)
                        self.assertTrue(ok, saved)
                        self.assertEqual(Path(saved).parent, expected_parent)
                        self.assertEqual(Path(saved).name, f"{base}_cropped_001.png")
            finally:
                image.close()
                application._MEM_ZIP_META.clear()
                application._MEM_ZIP_META.update(saved_meta)

    def test_explicit_relative_missing_destination_is_created_under_cwd(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-relative-dest-") as root:
            source = root / "source" / "photo.png"
            source.parent.mkdir()
            image = _pattern_image((4, 3))
            previous_cwd = Path.cwd()
            try:
                image.save(source, format="PNG")
                os.chdir(root)
                subject = _save_subject(
                    image,
                    source,
                    Path("relative") / "new-output",
                    (0, 0, 2, 2),
                )
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)
                self.assertEqual(
                    Path(saved).resolve(),
                    (root / "relative" / "new-output" / "photo_cropped_001.png"),
                )
                self.assertTrue(Path(saved).is_file())
            finally:
                os.chdir(previous_cwd)
                image.close()


class FullImageSaveCharacterizationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.enterContext(mock.patch.object(application, "_IMG_CACHE", OrderedDict()))

    def test_same_path_full_jpeg_rejects_new_generation_with_identical_bytes(self):
        with temporary_directory() as root:
            source = root / "photo.jpg"
            with _pattern_image((22, 16)) as image:
                image.save(source)
            subject = self._editable_subject(source, root, overwrite=True)
            original = source.read_bytes()
            subject._crop_rect_img = QtCore.QRect(0, 0, 22, 16)
            before = source.stat()
            os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns - 2_000_000_000))
            updated_mtime = source.stat().st_mtime_ns
            self.assertNotEqual(updated_mtime, before.st_mtime_ns)

            ok, message = subject.save_cropped(None)

            self.assertFalse(ok, message)
            self.assertIn("source file changed", message)
            self.assertEqual(source.read_bytes(), original)
            self.assertEqual(source.stat().st_mtime_ns, updated_mtime)

    def test_unknown_physical_generation_allows_read_and_separate_save(self):
        for suffix, box in (("png", (2, 3, 10, 9)), ("jpg", (0, 0, 22, 16))):
            with self.subTest(suffix=suffix), temporary_directory() as root:
                source = root / f"photo.{suffix}"
                with _pattern_image((22, 16)) as image:
                    image.save(source)
                with mock.patch.object(image_save.SourceGeneration, "capture", return_value=None):
                    subject = self._editable_subject(source, root, overwrite=True)
                original = source.read_bytes()
                subject._crop_rect_img = QtCore.QRect(*box)

                ok, message = subject.save_cropped(None)
                self.assertFalse(ok, message)
                self.assertIn("source generation", message)
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(list(root.iterdir()), [source])

                subject.save_folder = str(root / "separate")
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)
                with Image.open(saved) as result:
                    self.assertEqual(result.size, box[2:])
                self.assertEqual(source.read_bytes(), original)

    def test_unchanged_jpeg_and_animated_webp_keep_bytes_above_snapshot_threshold(self):
        with temporary_directory() as root:
            jpeg = root / "sample.jpg"
            webp = root / "animation.webp"
            with _pattern_image((22, 16)) as first, Image.new("RGB", (22, 16), "blue") as second:
                first.save(jpeg, quality=82)
                first.save(webp, save_all=True, append_images=[second], duration=[55, 175], lossless=True)

            for source, frames in ((jpeg, 1), (webp, 2)):
                original = source.read_bytes()
                with mock.patch.object(image_save, "_MAX_SOURCE_SNAPSHOT", 32):
                    for destination, overwrite in ((root / "numbered", False), (root / "replace", True), (root, True)):
                        with self.subTest(source=source.name, destination=destination.name, overwrite=overwrite):
                            subject = self._editable_subject(source, destination, overwrite=overwrite)
                            ok, written = subject.save_cropped(None)
                            self.assertTrue(ok, written)
                            self.assertEqual(Path(written).read_bytes(), original)
                            with Image.open(written) as image:
                                self.assertEqual(getattr(image, "n_frames", 1), frames)
                self.assertEqual(source.read_bytes(), original)

    def test_animated_webp_only_keeps_frames_for_unedited_full_save(self):
        with temporary_directory() as root:
            source = root / "animation.webp"
            with _pattern_image((22, 16)) as first, Image.new("RGB", (22, 16), "blue") as second:
                first.save(source, save_all=True, append_images=[second], duration=100, lossless=True)

            subject = self._editable_subject(source, root / "out")
            ok, written = subject.save_cropped(None)
            self.assertTrue(ok, written)
            self.assertEqual(Path(written).read_bytes(), source.read_bytes())
            subject.image = subject.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            subject._crop_rect_img = QtCore.QRect(0, 0, *subject.image.size)
            ok, written = subject.save_cropped(None)
            self.assertTrue(ok, written)
            with Image.open(written) as output:
                self.assertEqual(output.n_frames, 1)
                self.assertNotEqual(Path(written).read_bytes(), source.read_bytes())
            subject.image.close()

    def test_streamed_capture_rejects_a_file_edited_during_decode(self):
        with temporary_directory() as root:
            source = root / "sample.jpg"
            with _pattern_image((22, 16)) as image:
                image.save(source)
            decode = image_save._decode_copy_source

            def decode_then_change(*args):
                result = decode(*args)
                with source.open("ab") as output:
                    output.write(b"concurrent update")
                return result

            with (
                mock.patch.object(image_save, "_MAX_SOURCE_SNAPSHOT", 32),
                mock.patch.object(image_save, "_decode_copy_source", side_effect=decode_then_change),
            ):
                with self.assertRaisesRegex(OSError, "source file changed"):
                    image_save.load_copy_source(str(source))

    def test_cached_source_change_blocks_partial_same_file_overwrite_only(self):
        for suffix in ("png", "jpg", "webp"):
            with self.subTest(suffix=suffix), temporary_directory() as root:
                source = root / f"photo.{suffix}"
                replacement = root / f"replacement.{suffix}"
                with Image.new("RGB", (22, 16), "red") as original:
                    original.save(source)
                with Image.new("RGB", (24, 18), "blue") as external:
                    external.save(replacement)
                self._editable_subject(source, root)
                with mock.patch.object(application, "read_editable_source",
                                       wraps=application.read_editable_source) as loader:
                    subject = self._editable_subject(source, root, overwrite=True)
                    loader.assert_not_called()
                subject._crop_rect_img = QtCore.QRect(2, 3, 10, 9)
                replacement.replace(source)
                unchanged = source.read_bytes()

                ok, message = subject.save_cropped(None)
                self.assertFalse(ok, message)
                self.assertIn("source file changed", message)
                self.assertEqual(source.read_bytes(), unchanged)
                self.assertEqual(list(root.glob(".gazou-save-*")), [])

                subject.save_folder = str(root / "separate")
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)
                with Image.open(saved) as output:
                    self.assertEqual(output.size, (10, 9))
                    red, green, blue = output.convert("RGB").getpixel((0, 0))
                    self.assertGreater(red, 220)
                    self.assertLess(max(green, blue), 30)

    def test_external_replacement_while_encoding_retains_updated_source(self):
        with temporary_directory() as root, _pattern_image((15, 10)) as original:
            source = root / "photo.png"
            replacement = root / "other.png"
            original.save(source)
            with Image.new("RGB", (7, 5), "white") as fresh:
                fresh.save(replacement)
            external_bytes = replacement.read_bytes()
            subject = self._editable_subject(source, root, overwrite=True)
            subject._crop_rect_img = QtCore.QRect(2, 3, 10, 5)
            encode = Image.Image.save

            def encode_and_replace(image, path, **options):
                encode(image, path, **options)
                replacement.replace(source)

            with mock.patch.object(Image.Image, "save", autospec=True, side_effect=encode_and_replace):
                ok, message = subject.save_cropped(None)
            self.assertFalse(ok, message)
            self.assertIn("source file changed", message)
            self.assertEqual(source.read_bytes(), external_bytes)
            self.assertEqual(list(root.iterdir()), [source])

    def test_decode_crossing_a_source_change_does_not_publish_stale_cache(self):
        with temporary_directory() as root:
            source = root / "source.png"
            with Image.new("RGB", (4, 3), "red") as red:
                red.save(source)
            open_image = application.open_image_any
            replacement = root / "replacement.png"
            with Image.new("RGB", (5, 3), "blue") as blue:
                blue.save(replacement)

            def read_previous_version(path):
                old = open_image(path)
                replacement.replace(source)
                return old

            with mock.patch.object(application, "open_image_any", side_effect=read_previous_version):
                with application._load_editable_image(str(source))[0] as old:
                    self.assertEqual(old.getpixel((0, 0)), (255, 0, 0))
            self.assertEqual(application._IMG_CACHE, {})

            with application._load_editable_image(str(source))[0] as current:
                self.assertEqual(current.getpixel((0, 0)), (0, 0, 255))
                self.assertIs(application._cache_get(str(source)), current)

    def test_unmodified_full_jpeg_is_copied_byte_for_byte_and_reopens(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-full-copy-") as root:
            source = root / "source" / "photo.jpg"
            output = root / "output"
            source.parent.mkdir()
            image = _pattern_image((6, 4))
            try:
                image.save(source, format="JPEG", quality=83)
            finally:
                image.close()

            with Image.open(source) as loaded:
                loaded.load()
                current = loaded.copy()
            try:
                subject = _save_subject(current, source, output, (0, 0, 6, 4))
                subject._set_editable_image(str(source))
                self.addCleanup(subject.image.close)
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)
                self.assertEqual(Path(saved).read_bytes(), source.read_bytes())
                with Image.open(saved) as reopened:
                    reopened.load()
                    self.assertEqual(reopened.format, "JPEG")
                    self.assertEqual(reopened.size, (6, 4))
                    self.assertEqual(reopened.tobytes(), current.tobytes())
            finally:
                current.close()

    def test_transformed_full_jpeg_preserves_the_current_orientation(self) -> None:
        """The prior full-copy branch returned the original 5 by 3 JPEG."""
        with temporary_directory(prefix="gazou-kiritori-full-transformed-") as root:
            source = root / "source" / "rotated.jpg"
            output = root / "output"
            source.parent.mkdir()
            original = _pattern_image((5, 3))
            try:
                original.save(source, format="JPEG", quality=87)
            finally:
                original.close()

            with Image.open(source) as loaded:
                loaded.load()
                current = loaded.transpose(Image.Transpose.ROTATE_90)
            try:
                subject = _save_subject(current, source, output, (0, 0, 3, 5))
                subject._batch_transform_ops = ["rot_left_90", "flip_h"]
                subject.rotation_angle = 90
                subject.horizontal_flipped = True

                ok, saved = subject.save_cropped(None)

                self.assertTrue(ok, saved)
                self.assertNotEqual(Path(saved).read_bytes(), source.read_bytes())
                with Image.open(saved) as reopened:
                    reopened.load()
                    self.assertEqual(reopened.size, current.size)
            finally:
                current.close()

    def test_transformed_full_overwrite_same_source_updates_the_file(
        self,
    ) -> None:
        """The prior same-file branch reported success with the original bytes."""
        with temporary_directory(prefix="gazou-kiritori-full-overwrite-") as root:
            source = root / "photo.jpg"
            original = _pattern_image((5, 3))
            try:
                original.save(source, format="JPEG", quality=89)
            finally:
                original.close()
            original_bytes = source.read_bytes()

            with Image.open(source) as loaded:
                loaded.load()
                current = loaded.transpose(Image.Transpose.ROTATE_90)
            try:
                reopened_paths: list[str] = []
                subject = _save_subject(
                    current,
                    source,
                    source.parent,
                    (0, 0, 3, 5),
                    overwrite=True,
                )
                subject.open_image_from_path = reopened_paths.append

                ok, saved = subject.save_cropped(None)

                self.assertTrue(ok, saved)
                self.assertEqual(Path(saved), source)
                self.assertNotEqual(source.read_bytes(), original_bytes)
                with Image.open(source) as reopened:
                    self.assertEqual(reopened.size, current.size)
                self.assertEqual(reopened_paths, [str(source)])
            finally:
                current.close()

    @staticmethod
    def _write_oriented_source(path, *, orientation=1):
        with Image.new("RGB", (64, 40), "#211fca") as image:
            draw = ImageDraw.Draw(image)
            draw.rectangle((0, 0, 31, 19), fill="#da3228")
            draw.rectangle((32, 0, 63, 19), fill="#38b144")
            draw.rectangle((0, 20, 31, 39), fill="#deb626")
            if orientation != 1:
                exif = image.getexif()
                exif[274] = orientation
                image.save(path, exif=exif)
            else:
                image.save(path, quality=88)

    def _editable_subject(self, source, output, *, overwrite=False):
        subject = _save_subject(None, source, output, None, overwrite=overwrite)
        subject._set_editable_image(str(source))
        self.addCleanup(subject.image.close)
        subject._crop_rect_img = QtCore.QRect(0, 0, *subject.image.size)
        return subject

    def _assert_current_orientation(self, path, expected):
        with Image.open(path) as actual:
            self.assertEqual(actual.size, expected.size)
            width, height = expected.size
            for x in (width // 4, 3 * width // 4):
                for y in (height // 4, 3 * height // 4):
                    delta = max(abs(a - b) for a, b in zip(
                        actual.getpixel((x, y)), expected.getpixel((x, y)),
                    ))
                    self.assertLessEqual(delta, 24)

    def test_jpeg_and_webp_transform_matrix_saves_current_pixels(self) -> None:
        operations = Image.Transpose
        transforms = (
            (operations.FLIP_LEFT_RIGHT,), (operations.FLIP_TOP_BOTTOM,),
            (operations.ROTATE_90,), (operations.ROTATE_270,),
            (operations.ROTATE_90, operations.FLIP_LEFT_RIGHT),
        )
        with temporary_directory() as root:
            for ext in (".jpg", ".webp"):
                for index, transform in enumerate(transforms):
                    for target in ("sequence", "elsewhere", "source"):
                        with self.subTest(ext=ext, transform=transform, target=target):
                            folder = root / f"{index}-{target}-{ext[1:]}"
                            folder.mkdir()
                            source = folder / f"original{ext}"
                            self._write_oriented_source(source)
                            original_bytes = source.read_bytes()
                            destination = folder if target == "source" else folder / "output"
                            subject = self._editable_subject(
                                source, destination, overwrite=target != "sequence",
                            )
                            current = subject.image
                            for operation in transform:
                                current = current.transpose(operation)
                                self.addCleanup(current.close)
                            subject.image = current
                            subject._crop_rect_img = QtCore.QRect(0, 0, *current.size)
                            ok, saved = subject.save_cropped(None)
                            self.assertTrue(ok, saved)
                            self.assertEqual(Path(saved).parent, destination)
                            self.assertNotEqual(Path(saved).read_bytes(), original_bytes)
                            self._assert_current_orientation(saved, current)

    def test_webp_byte_copy_is_preserved_after_reopening_from_cache(self) -> None:
        with temporary_directory() as root:
            source = root / "photo.webp"
            self._write_oriented_source(source)
            self._editable_subject(source, root / "unused")
            subject = self._editable_subject(source, root / "out")
            ok, saved = subject.save_cropped(None)
            self.assertTrue(ok, saved)
            self.assertEqual(Path(saved).read_bytes(), source.read_bytes())

    def test_jpeg_loaded_with_exif_rotation_is_encoded_in_display_orientation(self) -> None:
        with temporary_directory() as root:
            source = root / "photo.jpg"
            self._write_oriented_source(source, orientation=6)
            subject = self._editable_subject(source, root / "out")
            ok, saved = subject.save_cropped(None)
            self.assertTrue(ok, saved)
            self.assertNotEqual(Path(saved).read_bytes(), source.read_bytes())
            self.assertEqual(subject.image.size, (40, 64))
            self._assert_current_orientation(saved, subject.image)
            with Image.open(saved) as actual:
                self.assertEqual(actual.getexif().get(274, 1), 1)

    def test_replaced_source_cannot_be_copied_or_overwritten_by_a_stale_view(self) -> None:
        with temporary_directory() as root:
            source = root / "photo.webp"
            self._write_oriented_source(source)
            subject = self._editable_subject(source, root / "out")
            with Image.new("RGB", (64, 40), "white") as replacement:
                replacement.save(source)
            replacement_bytes = source.read_bytes()
            ok, saved = subject.save_cropped(None)
            self.assertTrue(ok, saved)
            self._assert_current_orientation(saved, subject.image)
            subject.save_folder = str(root)
            subject.overwrite_mode = True
            ok, message = subject.save_cropped(None)
            self.assertFalse(ok)
            self.assertIn("changed after opening", message)
            self.assertEqual(source.read_bytes(), replacement_bytes)

    def test_failed_encoding_and_replacement_leave_the_existing_image_intact(self) -> None:
        with temporary_directory() as root:
            source = root / "photo.jpg"
            self._write_oriented_source(source)
            subject = self._editable_subject(source, root, overwrite=True)
            subject.image = subject.image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            self.addCleanup(subject.image.close)
            original_bytes = source.read_bytes()

            def partial_write(path, **_options):
                Path(path).write_bytes(b"incomplete data")
                raise OSError("encoding interrupted")

            for target, failure in (
                ("PIL.Image.Image.save", partial_write),
                ("image_save._replace_existing", OSError("destination is locked")),
            ):
                with self.subTest(target=target), mock.patch(target, side_effect=failure):
                    ok, _message = subject.save_cropped(None)
                    self.assertFalse(ok)
                    self.assertEqual(source.read_bytes(), original_bytes)
                    self.assertEqual(list(root.iterdir()), [source])

    def test_full_png_size_matrix_preserves_pixels(self) -> None:
        sizes = ((1, 1), (7, 2), (2, 7), (5, 3), (4, 2))
        with temporary_directory(prefix="gazou-kiritori-full-matrix-") as root:
            for index, size in enumerate(sizes):
                with self.subTest(size=size):
                    case_root = root / str(index)
                    source = case_root / "source.png"
                    output = case_root / "output"
                    source.parent.mkdir(parents=True)
                    image = _pattern_image(size)
                    try:
                        image.save(source, format="PNG")
                        subject = _save_subject(
                            image,
                            source,
                            output,
                            (0, 0, size[0], size[1]),
                        )
                        ok, saved = subject.save_cropped(None)
                        self.assertTrue(ok, saved)
                        _assert_same_pixels(
                            self,
                            saved,
                            image,
                            expected_format="PNG",
                        )
                    finally:
                        image.close()

    def test_one_pixel_smaller_and_edge_touching_jpeg_are_reencoded(self) -> None:
        cases = (
            ("one-smaller", (0, 0, 4, 3), (4, 3)),
            ("right-edge", (1, 0, 4, 4), (4, 4)),
            ("bottom-edge", (0, 1, 5, 3), (5, 3)),
        )
        with temporary_directory(prefix="gazou-kiritori-partial-jpeg-") as root:
            for name, rect, expected_size in cases:
                with self.subTest(name=name):
                    case_root = root / name
                    source = case_root / "source.jpg"
                    output = case_root / "output"
                    source.parent.mkdir(parents=True)
                    image = _pattern_image((5, 4))
                    try:
                        image.save(source, format="JPEG", quality=82)
                    finally:
                        image.close()

                    with Image.open(source) as loaded:
                        loaded.load()
                        current = loaded.copy()
                    try:
                        subject = _save_subject(current, source, output, rect)
                        ok, saved = subject.save_cropped(None)
                        self.assertTrue(ok, saved)
                        self.assertNotEqual(
                            Path(saved).read_bytes(),
                            source.read_bytes(),
                        )
                        with Image.open(saved) as reopened:
                            self.assertEqual(reopened.format, "JPEG")
                            self.assertEqual(reopened.size, expected_size)
                    finally:
                        current.close()


class CropSaveCharacterizationTests(unittest.TestCase):
    def test_png_crop_matrix_preserves_half_open_sizes_and_pixels(self) -> None:
        cases = (
            ("center", (2, 1, 3, 3)),
            ("top-left", (0, 0, 2, 2)),
            ("right-bottom", (4, 3, 2, 2)),
            ("width-one", (3, 1, 1, 3)),
            ("height-one", (1, 4, 4, 1)),
        )
        with temporary_directory(prefix="gazou-kiritori-crop-matrix-") as root:
            for name, rect in cases:
                with self.subTest(name=name):
                    case_root = root / name
                    source = case_root / "source.png"
                    output = case_root / "output"
                    source.parent.mkdir(parents=True)
                    image = _pattern_image((6, 5))
                    expected = image.crop(
                        (
                            rect[0],
                            rect[1],
                            rect[0] + rect[2],
                            rect[1] + rect[3],
                        )
                    )
                    try:
                        image.save(source, format="PNG")
                        subject = _save_subject(image, source, output, rect)
                        ok, saved = subject.save_cropped(None)
                        self.assertTrue(ok, saved)
                        _assert_same_pixels(
                            self,
                            saved,
                            expected,
                            expected_format="PNG",
                        )
                    finally:
                        expected.close()
                        image.close()

    def test_label_qrect_fallback_maps_to_half_open_pillow_box(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-qrect-save-") as root:
            source = root / "source.png"
            output = root / "output"
            image = _pattern_image((7, 6))
            expected = image.crop((1, 2, 4, 4))
            try:
                image.save(source, format="PNG")
                subject = _save_subject(image, source, output, None)
                subject._crop_rect_img = None
                label_rect = QtCore.QRect(1, 2, 3, 2)

                ok, saved = subject.save_cropped(label_rect)

                self.assertTrue(ok, saved)
                _assert_same_pixels(
                    self,
                    saved,
                    expected,
                    expected_format="PNG",
                )
            finally:
                expected.close()
                image.close()


class SaveFormatAndMetadataCharacterizationTests(unittest.TestCase):
    def test_output_format_and_mode_follow_supported_source_extension(self) -> None:
        cases = (
            ("photo.PNG", "PNG", "RGB", ".png"),
            ("photo.JPG", "JPEG", "RGB", ".jpg"),
            ("photo.unsupported", "PNG", "RGB", ".png"),
            ("extensionless", "PNG", "RGB", ".png"),
        )
        with temporary_directory(prefix="gazou-kiritori-save-format-") as root:
            for index, (name, expected_format, expected_mode, suffix) in enumerate(
                cases
            ):
                with self.subTest(name=name):
                    case_root = root / str(index)
                    source = case_root / name
                    output = case_root / "output"
                    source.parent.mkdir(parents=True)
                    image = _pattern_image((4, 3))
                    try:
                        subject = _save_subject(
                            image,
                            source,
                            output,
                            (0, 0, 3, 2),
                        )
                        ok, saved = subject.save_cropped(None)
                        self.assertTrue(ok, saved)
                        self.assertEqual(Path(saved).suffix, suffix)
                        with Image.open(saved) as reopened:
                            reopened.load()
                            self.assertEqual(reopened.format, expected_format)
                            self.assertEqual(reopened.mode, expected_mode)
                            self.assertEqual(reopened.size, (3, 2))
                    finally:
                        image.close()

    def test_rgba_with_jpeg_source_name_currently_forces_png_output(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-alpha-format-") as root:
            source = root / "alpha.jpg"
            output = root / "output"
            source_rgb = _pattern_image((3, 2))
            rgba = _pattern_image((3, 2), mode="RGBA")
            try:
                source_rgb.save(source, format="JPEG")
                subject = _save_subject(
                    rgba,
                    source,
                    output,
                    (0, 0, 3, 2),
                    alpha_output_format="png",
                )
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)
                self.assertEqual(Path(saved).name, "alpha_cropped_001.png")
                _assert_same_pixels(
                    self,
                    saved,
                    rgba,
                    expected_format="PNG",
                )
            finally:
                rgba.close()
                source_rgb.close()

    def test_jpeg_compatibility_flattens_rgba_onto_white(self) -> None:
        rgba = Image.new("RGBA", (2, 1))
        rgba.putdata(((10, 20, 30, 0), (40, 50, 60, 255)))
        subject = _bind_save_methods(SimpleNamespace())
        try:
            converted = subject._ensure_jpeg_compatible(rgba, "jpg")
            try:
                self.assertEqual(converted.mode, "RGB")
                self.assertEqual(
                    [converted.getpixel((0, 0)), converted.getpixel((1, 0))],
                    [(255, 255, 255), (40, 50, 60)],
                )
            finally:
                if converted is not rgba:
                    converted.close()
        finally:
            rgba.close()

    def test_partial_jpeg_save_preserves_exif_currently_passed_by_save(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-save-exif-") as root:
            source = root / "source.jpg"
            output = root / "output"
            description = "gazou-kiritori characterization"
            image = _pattern_image((5, 4))
            exif = Image.Exif()
            exif[0x010E] = description
            try:
                image.save(source, format="JPEG", quality=90, exif=exif)
            finally:
                image.close()

            with Image.open(source) as loaded:
                loaded.load()
                subject = _save_subject(loaded, source, output, (0, 0, 4, 3))
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)

            with Image.open(saved) as reopened:
                self.assertEqual(reopened.format, "JPEG")
                self.assertEqual(reopened.getexif().get(0x010E), description)

    def test_arbitrary_png_text_metadata_is_currently_dropped(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-save-pnginfo-") as root:
            source = root / "source.png"
            output = root / "output"
            image = _pattern_image((5, 4))
            pnginfo = PngImagePlugin.PngInfo()
            pnginfo.add_text("characterization-note", "kept only in source")
            try:
                image.save(source, format="PNG", pnginfo=pnginfo)
            finally:
                image.close()

            with Image.open(source) as loaded:
                loaded.load()
                self.assertEqual(
                    loaded.info.get("characterization-note"),
                    "kept only in source",
                )
                subject = _save_subject(loaded, source, output, (0, 0, 4, 3))
                ok, saved = subject.save_cropped(None)
                self.assertTrue(ok, saved)

            with Image.open(saved) as reopened:
                self.assertNotIn("characterization-note", reopened.info)


class SaveCollisionAndFailureCharacterizationTests(unittest.TestCase):
    def test_same_folder_reopen_failure_keeps_successful_file_result(self) -> None:
        for raises in (False, True):
            with (
                self.subTest(raises=raises),
                temporary_directory(prefix="gazou-kiritori-reopen-") as root,
                _pattern_image((7, 5)) as image,
            ):
                source = root / "photo.png"
                image.save(source)
                subject = _save_subject(image, source, None, (2, 1, 3, 2), overwrite=True)
                subject.open_image_from_path = mock.Mock(
                    return_value=False,
                    side_effect=OSError("decode failed") if raises else None,
                )
                with mock.patch.object(application, "log_debug") as log:
                    self.assertEqual(subject.save_cropped(None), (True, str(source)))
                subject.open_image_from_path.assert_called_once_with(str(source))
                self.assertIsNone(subject._preserve_ui_on_next_load)
                self.assertEqual(subject._suppress_save_dialog_paths, set())
                diagnostic = (
                    "[save] file written; reopen failed:" if raises
                    else "[save] file written; expected image was not reopened:"
                )
                self.assertTrue(any(call.args[0] == diagnostic for call in log.call_args_list))
                with image.crop((2, 1, 5, 3)) as expected:
                    _assert_same_pixels(self, source, expected, expected_format="PNG")

    def test_reopen_accepts_confirmation_from_the_load_route(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-reopen-ok-") as root:
            subject = _bind_save_methods(SimpleNamespace())
            source = str(root / "photo.png")
            state = {"post_save_preview_rect_img": (0, 0, 3, 2)}

            def reopen(path):
                self.assertEqual(path, source)
                self.assertIs(subject._preserve_ui_on_next_load, state)
                self.assertIn(os.path.normcase(source), subject._suppress_save_dialog_paths)
                return True

            subject.open_image_from_path = reopen
            self.assertTrue(subject._reopen_saved_image(source, state))
            self.assertIsNone(subject._preserve_ui_on_next_load)
            self.assertEqual(subject._suppress_save_dialog_paths, set())

    def test_overwrite_mode_replaces_existing_output_inside_temporary_directory(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-save-overwrite-") as root:
            source = root / "source" / "photo.png"
            output = root / "output"
            source.parent.mkdir()
            output.mkdir()
            old = Image.new("RGB", (3, 2), (1, 2, 3))
            current = Image.new("RGB", (3, 2), (200, 150, 100))
            destination = output / "photo.png"
            try:
                old.save(source, format="PNG")
                old.save(destination, format="PNG")
                old_bytes = destination.read_bytes()
                subject = _save_subject(
                    current,
                    source,
                    output,
                    (0, 0, 3, 2),
                    overwrite=True,
                )

                ok, saved = subject.save_cropped(None)

                self.assertTrue(ok, saved)
                self.assertEqual(Path(saved), destination)
                self.assertNotEqual(destination.read_bytes(), old_bytes)
                _assert_same_pixels(
                    self,
                    destination,
                    current,
                    expected_format="PNG",
                )
            finally:
                current.close()
                old.close()

    def test_missing_image_and_non_intersecting_rect_return_false(self) -> None:
        no_image = _bind_save_methods(SimpleNamespace(image=None))
        ok, message = no_image.save_cropped(None)
        self.assertFalse(ok)
        self.assertEqual(message, "画像が読み込まれていません")

        image = _pattern_image((4, 3))
        try:
            outside = _save_subject(
                image,
                "unused.png",
                "unused-output",
                (10, 10, 2, 2),
            )
            ok, message = outside.save_cropped(None)
            self.assertFalse(ok)
            self.assertEqual(message, "切り出し範囲が画像外です")
        finally:
            image.close()

    def test_missing_full_jpeg_source_falls_back_to_encoded_current_image(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-missing-source-") as root:
            source = root / "missing.jpg"
            output = root / "output"
            image = _pattern_image((4, 3))
            try:
                subject = _save_subject(image, source, output, (0, 0, 4, 3))

                ok, saved = subject.save_cropped(None)

                self.assertTrue(ok, saved)
                self.assertFalse(source.exists())
                with Image.open(saved) as reopened:
                    reopened.load()
                    self.assertEqual(reopened.format, "JPEG")
                    self.assertEqual(reopened.size, (4, 3))
            finally:
                image.close()

    def test_pillow_write_exception_is_returned_as_save_failure(self) -> None:
        with temporary_directory(prefix="gazou-kiritori-write-failure-") as root:
            image = _pattern_image((4, 3))
            try:
                subject = _save_subject(
                    image,
                    root / "source.png",
                    root / "output",
                    (0, 0, 2, 2),
                )
                with mock.patch.object(
                    Image.Image,
                    "save",
                    side_effect=OSError("forced characterization write failure"),
                ):
                    ok, message = subject.save_cropped(None)

                self.assertFalse(ok)
                self.assertIn("forced characterization write failure", message)
                self.assertEqual(list((root / "output").iterdir()), [])
            finally:
                image.close()

    def test_partial_png_encoder_failure_cleans_staging_and_keeps_existing_file(self) -> None:
        for overwrite in (True, False):
            with (
                self.subTest(overwrite=overwrite),
                temporary_directory(prefix="gazou-kiritori-staged-failure-") as root,
                _pattern_image((7, 5)) as image,
            ):
                source = root / "photo.png"
                image.save(source)
                original = source.read_bytes()
                subject = _save_subject(image, source, None, (1, 1, 3, 2), overwrite=overwrite)

                def fail_after_encoding_started(path, **_options):
                    Path(path).write_bytes(b"incomplete PNG")
                    raise OSError("encoder failed after writing")

                with mock.patch.object(Image.Image, "save", side_effect=fail_after_encoding_started):
                    ok, message = subject.save_cropped(None)
                self.assertFalse(ok)
                self.assertIn("encoder failed after writing", message)
                self.assertEqual(source.read_bytes(), original)
                self.assertEqual(list(root.iterdir()), [source])

    def test_new_output_already_claimed_by_another_writer_survives(self) -> None:
        with temporary_directory() as root, _pattern_image((7, 5)) as image:
            destination = root / "photo.png"
            encode = Image.Image.save

            def claim_destination(selected, path, **options):
                encode(selected, path, **options)
                destination.write_bytes(b"another writer")

            with mock.patch.object(Image.Image, "save", autospec=True, side_effect=claim_destination):
                with self.assertRaises(OSError):
                    application.save_encoded_image(image, destination, overwrite=False)
            self.assertEqual(destination.read_bytes(), b"another writer")
            self.assertEqual(list(root.iterdir()), [destination])

    def test_existing_png_save_publishes_a_completed_smaller_image(self) -> None:
        with temporary_directory() as root, _pattern_image((20, 15)) as image:
            destination = root / "existing.png"
            image.save(destination)
            before = destination.stat()
            with image.crop((1, 1, 4, 3)) as expected:
                application.save_encoded_image(expected, destination, overwrite=True)
                _assert_same_pixels(self, destination, expected, expected_format="PNG")
            after = destination.stat()
            self.assertLess(after.st_size, before.st_size)
            self.assertEqual(list(root.iterdir()), [destination])

    def test_ordinary_png_replace_failure_keeps_original_and_removes_staging(self):
        with temporary_directory() as root, _pattern_image((20, 15)) as image:
            path = root / "original.png"
            image.save(path)
            original = path.read_bytes()
            with mock.patch.object(image_save, "_replace_existing", side_effect=PermissionError("publish refused")) as publish:
                with image.crop((1, 1, 5, 4)) as crop:
                    with self.assertRaisesRegex(PermissionError, "publish refused"):
                        image_save.save_encoded_image(crop, path, overwrite=True)
            publish.assert_called_once()
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(list(root.iterdir()), [path])

    @unittest.skipUnless(os.name == "nt", "Windows ReplaceFileW failure states")
    def test_windows_replace_errors_keep_or_restore_the_original(self):
        import ctypes

        for code in (32, 1175, 1176, 1177):
            with self.subTest(code=code), temporary_directory() as root:
                destination = root / "photo.png"
                with _pattern_image((12, 8)) as original, Image.new("RGB", (4, 3)) as crop:
                    original.save(destination)
                    original_bytes = destination.read_bytes()

                    def partial_replace(target, replacement, backup, *_):
                        if code == 1177 and backup is not None:
                            Path(target).rename(backup)
                        elif code in (1176, 1177) and backup is None:
                            Path(target).unlink()
                        self.assertTrue(Path(replacement).is_file())
                        ctypes.set_last_error(code)
                        return False

                    replace = mock.Mock(side_effect=partial_replace)
                    with mock.patch.object(ctypes, "WinDLL", return_value=SimpleNamespace(ReplaceFileW=replace)):
                        with self.assertRaises(OSError) as raised:
                            image_save.save_encoded_image(crop, destination, overwrite=True)
                    self.assertEqual(raised.exception.winerror, code)
                    self.assertEqual(destination.read_bytes(), original_bytes)
                    self.assertEqual(list(root.iterdir()), [destination])

    @unittest.skipUnless(os.name == "nt", "Windows ReplaceFileW failure states")
    def test_windows_recovery_retains_backup_if_external_output_has_claimed_path(self):
        import ctypes

        with temporary_directory() as root, _pattern_image((12, 8)) as original:
            destination = root / "photo.png"
            original.save(destination)
            original_bytes = destination.read_bytes()
            external_bytes = b"concurrent writer"

            def partial_replace(target, replacement, backup, *_):
                target = Path(target)
                target.rename(backup)
                target.write_bytes(external_bytes)
                ctypes.set_last_error(1177)
                return False

            replace = mock.Mock(side_effect=partial_replace)
            with mock.patch.object(ctypes, "WinDLL", return_value=SimpleNamespace(ReplaceFileW=replace)):
                with self.assertRaises(OSError) as raised:
                    image_save.save_encoded_image(original, destination, overwrite=True)
            backup = Path(replace.call_args.args[2])
            self.assertEqual(destination.read_bytes(), external_bytes)
            self.assertEqual(backup.read_bytes(), original_bytes)
            self.assertIn(str(backup), str(raised.exception))
            self.assertFalse(application.is_image_name(backup.name))
            self.assertEqual(set(root.iterdir()), {destination, backup})

    @unittest.skipUnless(os.name == "nt", "Windows ReplaceFileW cleanup")
    def test_windows_backup_cleanup_failure_preserves_published_image_and_backup(self):
        unlink = Path.unlink

        def refuse_backup_unlink(path, *args, **kwargs):
            if path.suffix == ".bak":
                raise PermissionError("cannot remove recovery file")
            return unlink(path, *args, **kwargs)

        with temporary_directory() as root, _pattern_image((12, 8)) as original:
            destination = root / "photo.png"
            original.save(destination)
            original_bytes = destination.read_bytes()
            with original.crop((1, 1, 5, 4)) as crop:
                with mock.patch.object(Path, "unlink", refuse_backup_unlink):
                    with self.assertLogs("image_save", "WARNING") as logged:
                        image_save.save_encoded_image(crop, destination, overwrite=True)
                _assert_same_pixels(self, destination, crop, expected_format="PNG")
            backup, = root.glob(".gazou-recovery-*.bak")
            self.assertEqual(backup.read_bytes(), original_bytes)
            self.assertIn(str(backup), logged.output[0])
            self.assertEqual(set(root.iterdir()), {destination, backup})

    def test_linked_output_is_not_replaced_or_written_through(self):
        with temporary_directory() as root, _pattern_image((7, 5)) as image:
            original = root / "original.png"
            image.save(original)
            contents = original.read_bytes()
            linked_stat = SimpleNamespace(st_mode=original.stat().st_mode, st_nlink=2)
            with mock.patch.object(Path, "lstat", return_value=linked_stat):
                with self.assertRaisesRegex(OSError, "linked"):
                    image_save.save_encoded_image(image, original, overwrite=True)
            self.assertEqual(original.read_bytes(), contents)
            self.assertEqual(list(root.glob(".gazou-save-*")), [])

    def test_existing_output_modified_during_encoding_is_not_published(self):
        with temporary_directory() as root, _pattern_image((7, 5)) as image:
            path = root / "same.png"
            image.save(path)
            encode = Image.Image.save

            def encode_with_external_edit(selected, staged, **options):
                encode(selected, staged, **options)
                path.write_bytes(b"updated existing destination")

            with mock.patch.object(Image.Image, "save", autospec=True, side_effect=encode_with_external_edit):
                with self.assertRaisesRegex(OSError, "output file changed"):
                    image_save.save_encoded_image(image, path, overwrite=True)
            self.assertEqual(path.read_bytes(), b"updated existing destination")
            self.assertEqual(list(root.iterdir()), [path])

    @unittest.skipUnless(os.name == "nt", "Windows metadata preservation")
    def test_windows_replace_keeps_destination_stream_and_hidden_attribute(self):
        import ctypes
        import stat
        from ctypes import wintypes

        set_attributes = ctypes.WinDLL("kernel32", use_last_error=True).SetFileAttributesW
        set_attributes.argtypes = [wintypes.LPCWSTR, wintypes.DWORD]
        set_attributes.restype = wintypes.BOOL
        with temporary_directory() as root, _pattern_image((20, 15)) as image:
            destination = root / "existing.png"
            image.save(destination)
            original_stream = Path(str(destination) + ":gazou_test")
            original_stream.write_bytes(b"preserved destination stream")
            attrs = destination.stat().st_file_attributes
            self.assertTrue(set_attributes(str(destination), attrs | stat.FILE_ATTRIBUTE_HIDDEN))
            with image.crop((1, 1, 4, 3)) as crop:
                image_save.save_encoded_image(crop, destination, overwrite=True)
                _assert_same_pixels(self, destination, crop, expected_format="PNG")
            self.assertEqual(original_stream.read_bytes(), b"preserved destination stream")
            self.assertTrue(destination.stat().st_file_attributes & stat.FILE_ATTRIBUTE_HIDDEN)

    def test_save_root_that_is_a_file_returns_failure_without_overwriting_it(
        self,
    ) -> None:
        with temporary_directory(prefix="gazou-kiritori-invalid-root-") as root:
            invalid_root = root / "not-a-directory"
            invalid_root.write_bytes(b"destination sentinel")
            image = _pattern_image((4, 3))
            try:
                subject = _save_subject(
                    image,
                    root / "source.png",
                    invalid_root,
                    (0, 0, 2, 2),
                )

                ok, message = subject.save_cropped(None)

                self.assertFalse(ok)
                self.assertTrue(message)
                self.assertEqual(
                    invalid_root.read_bytes(),
                    b"destination sentinel",
                )
            finally:
                image.close()


if __name__ == "__main__":
    unittest.main()
