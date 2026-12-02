"""Source tracking and safe publication for full-image JPEG/WebP saves."""

from __future__ import annotations

import hashlib
import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps


_COPY_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
# Keep the compressed snapshot bounded. Larger images use the ordinary loader
# and are encoded when saved because their source bytes were not captured.
_MAX_SOURCE_SNAPSHOT = 16 * 1024 * 1024


@dataclass(frozen=True)
class CopySource:
    digest: bytes
    eligible: bool


def load_copy_source(path: str) -> tuple[Image.Image, CopySource] | None:
    """Decode and identify the same compressed bytes without comparing pixels."""
    expected_format = _COPY_FORMATS.get(Path(path).suffix.lower())
    if expected_format is None:
        return None
    with open(path, "rb") as source:
        if os.fstat(source.fileno()).st_size > _MAX_SOURCE_SNAPSHOT:
            return None
        data = source.read(_MAX_SOURCE_SNAPSHOT + 1)
    if len(data) > _MAX_SOURCE_SNAPSHOT:
        return None

    with BytesIO(data) as buffer, Image.open(buffer) as image:
        eligible = (
            image.format == expected_format
            and image.getexif().get(274, 1) == 1
            and getattr(image, "n_frames", 1) == 1
        )
        current = ImageOps.exif_transpose(image)
    return current, CopySource(hashlib.sha256(data).digest(), eligible)


def _digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _same_file(source: Path, destination: Path) -> bool:
    if os.path.normcase(os.path.abspath(source)) == os.path.normcase(os.path.abspath(destination)):
        return True
    try:
        return source.samefile(destination)
    except FileNotFoundError:
        return False


def _destination_version(path: Path) -> tuple[int, ...] | None:
    try:
        info = path.lstat()
    except FileNotFoundError:
        return None
    if not stat.S_ISREG(info.st_mode) or info.st_nlink > 1:
        raise OSError(f"Cannot safely replace a linked or non-regular output: {path}")
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


@contextmanager
def _temporary_output(destination: Path):
    with tempfile.NamedTemporaryFile(
        prefix=".gazou-save-", suffix=destination.suffix,
        dir=destination.parent, delete=False,
    ) as temporary:
        path = Path(temporary.name)
    try:
        yield path
    finally:
        try:
            path.unlink(missing_ok=True)
        except PermissionError:
            # copy2 may have copied a Windows read-only attribute to our file.
            path.chmod(stat.S_IREAD | stat.S_IWRITE)
            path.unlink(missing_ok=True)


def _publish(temporary: Path, destination: Path, version: tuple[int, ...] | None) -> None:
    if _destination_version(destination) != version:
        raise OSError(f"The output file changed during save: {destination}")
    if version is None and os.name == "nt":
        # Windows rename refuses to replace a file created by a competing save.
        temporary.rename(destination)
    else:
        temporary.replace(destination)


def _encode(
    image: Image.Image, destination: Path, version: tuple[int, ...] | None, save_options,
) -> None:
    with _temporary_output(destination) as temporary:
        image.save(temporary, **save_options)
        _publish(temporary, destination, version)


def save_full_lossy_image(
    image: Image.Image,
    source_path: str,
    destination: Path,
    copy_source: CopySource | None,
    image_unchanged: bool,
    **save_options,
) -> bool:
    """Save the rendered image or publish a verified byte-for-byte source copy."""
    if copy_source is not None:
        source = Path(source_path)
        same_file = _same_file(source, destination)
        if same_file:
            can_reuse = image_unchanged and copy_source.eligible
            version = None if can_reuse else _destination_version(destination)
            if _digest(source) != copy_source.digest:
                raise OSError(f"The source file changed after opening: {source}")
            if can_reuse:
                return True
            _encode(image, destination, version, save_options)
            return False
        elif image_unchanged and copy_source.eligible:
            version = _destination_version(destination)
            with _temporary_output(destination) as temporary:
                try:
                    shutil.copy2(source, temporary)
                    matches = _digest(temporary) == copy_source.digest
                except OSError:
                    matches = False
                if matches:
                    _publish(temporary, destination, version)
                    return True
    _encode(image, destination, _destination_version(destination), save_options)
    return False
