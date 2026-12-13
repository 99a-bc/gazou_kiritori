"""Exercise the real thumbnail view when opening an image in a mixed directory."""

import struct
import time
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch
from zlib import crc32

import gazou_kiritori as app
from PyQt6 import QtCore, QtGui, QtTest, QtWidgets

from tests.helpers import create_test_image, create_test_zip
from tests.test_crop_preset_panel import shown_window


def write_stored_rar(path, data):
    """One uncompressed RAR4 entry, readable by rarfile without an extractor."""
    def header(kind, flags, body):
        block = struct.pack("<BHH", kind, flags, 7 + len(body)) + body
        return struct.pack("<H", crc32(block) & 0xffff) + block

    name = b"cover.png"
    file_info = struct.pack("<IIBIIBBHI", len(data), len(data), 2, crc32(data),
                            0x58210000, 20, 0x30, len(name), 0x20)
    path.write_bytes(b"Rar!\x1a\x07\x00" + header(0x73, 0, bytes(6))
                     + header(0x74, 0x8000, file_info + name) + data
                     + header(0x7b, 0, b""))


def mixed_folder(folder):
    import py7zr

    create_test_image(folder / "child" / "page.png", color="#9933bb")
    for number in (10, 2, 1):
        create_test_image(folder / f"image{number}.png", size=(160, 120),
                          color=(number * 20, 80, 100))
    (folder / "ignore.txt").write_text("ignored")
    cover = create_test_image(folder.parent / "cover.png", color="#e04020")
    create_test_zip(folder / "book10.ZIP", archive_name="cover.png", content=cover)
    create_test_image(cover, color="#20ac40")
    write_stored_rar(folder / "book2.rar", cover.read_bytes())
    create_test_image(cover, color="#3060dc")
    filters = [{"id": py7zr.FILTER_COPY}]
    with py7zr.SevenZipFile(folder / "book1.7z", "w", filters=filters) as archive:
        archive.write(cover, "cover.png")
    return folder / "image2.png"


def open_from_menu(window, path):
    action = next(action for action in window.findChildren(QtGui.QAction)
                  if action.text() == "画像を開く")
    with patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
        action.trigger()


def drop(window, path):
    mime = QtCore.QMimeData()
    mime.setUrls([QtCore.QUrl.fromLocalFile(str(path))])
    args = (QtCore.Qt.DropAction.CopyAction, mime, QtCore.Qt.MouseButton.LeftButton,
            QtCore.Qt.KeyboardModifier.NoModifier)
    enter = QtGui.QDragEnterEvent(QtCore.QPoint(50, 50), *args)
    drop_event = QtGui.QDropEvent(QtCore.QPointF(50, 50), *args)
    for event in (enter, drop_event):
        QtWidgets.QApplication.sendEvent(window, event)
        if not event.isAccepted():
            raise AssertionError(f"{event.type()} rejected for {path}")


@contextmanager
def browser():
    # Isolate the main image and prefetch cache for each cold start.
    with patch.dict(app._IMG_CACHE, clear=True), shown_window(with_image=False) as (window, root):
        try:
            yield window, mixed_folder(root / "mixed")
        finally:
            # Drain queued overlays and release the archive readers before temp cleanup.
            for _ in range(3):
                QtCore.QThreadPool.globalInstance().waitForDone(5000)
                QtTest.QTest.qWait(20)
            app._zip_index_lower.cache_clear()
            app._open_zip_cached.cache_clear()
            for item in app._IMG_CACHE.values():
                item["img"].close()


class ArchiveThumbnailOpenTests(unittest.TestCase):
    def assert_selected(self, window, target):
        self.assertEqual(Path(window.image_path), target)
        self.assertEqual(window.listview.currentIndex().data(), target.name)
        self.assertTrue(window.listview.selectionModel().isSelected(window.listview.currentIndex()))

    def assert_listing(self, window):
        model = window.listview.model()
        names = ["child", "book1.7z", "book2.rar", "book10.ZIP",
                 "image1.png", "image2.png", "image10.png"]
        rows = [model.index(i, 0) for i in range(model.rowCount())]
        self.assertEqual([row.data() for row in rows], names)
        self.assertEqual([Path(p).name for p in window.image_list], names[4:])
        for row in rows:
            row.data(QtCore.Qt.ItemDataRole.DecorationRole)
        colors = ["#9933bb", "#3060dc", "#20ac40", "#e04020"]
        deadline = time.monotonic() + 5
        while True:
            QtTest.QTest.qWait(20)
            icons = [row.data(QtCore.Qt.ItemDataRole.DecorationRole) for row in rows]
            images = [icon.pixmap(160, 240).toImage() for icon in icons[:4]]
            centers = [image.pixelColor(image.rect().center()).name() for image in images]
            ready = centers == colors and all(pm is not None for pm in model.thumbnails)
            if ready or time.monotonic() >= deadline:
                break
        self.assertEqual(centers, colors)
        self.assertTrue(all(pm is not None and not pm.isNull() for pm in model.thumbnails))
        self.assertEqual([model.index(i, 0).data() for i in range(model.rowCount())], names)

    def test_menu_image_then_reload_and_image_navigation(self):
        with browser() as (window, target):
            open_from_menu(window, target)
            self.assert_selected(window, target)
            self.assert_listing(window)
            window.btn_next.click()
            self.assert_selected(window, target.with_name("image10.png"))
            window.btn_prev.click()
            self.assert_selected(window, target)
            model = window.listview.model()
            key = app.norm_vpath(str(target))
            cached = model._cache[key]
            window.btn_nav_reload.click()
            self.assertIs(window.listview.model(), model)
            self.assert_listing(window)
            self.assert_selected(window, target)
            self.assertIs(model._cache[key], cached)

    def test_image_drop_then_drop_in_another_folder(self):
        with browser() as (window, target):
            drop(window, target)
            self.assert_selected(window, target)
            self.assert_listing(window)
            other = mixed_folder(target.parent.parent / "other")
            drop(window, other)
            self.assert_listing(window)
            self.assert_selected(window, other)
            self.assertTrue(all(str(other.parent).lower() in row.lower()
                                for row in window.model.image_list))

    def test_folder_drop_and_reload(self):
        with browser() as (window, target):
            drop(window, target.parent)
            self.assert_listing(window)
            window.btn_nav_reload.click()
            self.assert_listing(window)

    def test_archive_navigation_from_direct_image(self):
        with browser() as (window, target):
            open_from_menu(window, target)
            self.assert_listing(window)
            for row, color in ((3, "#e04020"), (2, "#20ac40"), (1, "#3060dc")):
                with self.subTest(row=row):
                    window.listview.doubleClicked.emit(window.model.index(row, 0))
                    QtTest.QTest.qWait(80)
                    self.assertEqual(window.model.rowCount(), 1)
                    self.assertEqual(window.model.index(0, 0).data(), "cover.png")
                    self.assertTrue(app.is_zip_uri(window.image_path))
                    self.assertEqual(QtGui.QColor(*window.image.getpixel((0, 0))).name(), color)
                    window.btn_nav_back.click()
                    self.assert_listing(window)
                    window.btn_nav_fwd.click()
                    QtTest.QTest.qWait(80)
                    self.assertEqual(window.model.index(0, 0).data(), "cover.png")
                    window.btn_nav_up.click()
                    self.assert_listing(window)
