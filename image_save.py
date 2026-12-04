"""Source tracking and staged publication of encoded images."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import stat
import tempfile
from contextlib import contextmanager
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import uuid4

from PIL import Image, ImageOps


_COPY_FORMATS = {".jpg": "JPEG", ".jpeg": "JPEG", ".webp": "WEBP"}
_BATCH_SUFFIXES = frozenset({".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"})
_SINGLE_SUFFIXES = _BATCH_SUFFIXES | {".gif"}
# Bound the in-memory snapshot. Larger files are hashed through the same
# descriptor before and after decode.
_MAX_SOURCE_SNAPSHOT = 16 * 1024 * 1024


@dataclass(frozen=True)
class CopySource:
    digest: bytes
    eligible: bool


@dataclass(frozen=True)
class SourceGeneration:
    path: Path
    version: tuple[int, ...] | None

    @classmethod
    def capture(cls, path: str) -> "SourceGeneration | None":
        source = Path(path)
        try:
            return cls(source, _version(source.stat()))
        except OSError:
            return None

    @classmethod
    def for_physical_path(cls, path: str) -> "SourceGeneration":
        absolute = os.path.abspath(path)
        return cls.capture(absolute) or cls(Path(absolute), None)

    def verify(self, destination: Path, digest: bytes | None) -> None:
        if self.version is None:
            if _same_file(self.path, destination):
                raise OSError(f"Could not verify the source generation for overwrite: {self.path}")
            return

        try:
            observed = _version(destination.stat())
        except FileNotFoundError:
            observed = None

        same_name = os.path.normcase(os.path.abspath(self.path)) == os.path.normcase(
            os.path.abspath(destination)
        )
        same_loaded_file = observed is not None and observed[:2] == self.version[:2]
        if not (same_name or same_loaded_file):
            return
        if observed != self.version or (digest is not None and _digest(destination) != digest):
            raise OSError(f"The source file changed after opening: {self.path}")


@dataclass(frozen=True)
class SingleImageEncoding:
    base: str
    original_suffix: str
    suffix: str
    options: dict

    @property
    def allows_lossless_copy(self) -> bool:
        return self.suffix == self.original_suffix and self.suffix in _COPY_FORMATS

    def path(self, directory: Path, *, overwrite: bool) -> Path:
        if overwrite:
            return directory / f"{self.base}{self.suffix}"
        for index in range(1, 1000):
            candidate = directory / f"{self.base}_cropped_{index:03d}{self.suffix}"
            if not candidate.exists():
                return candidate
        raise RuntimeError("保存先に連番の空きがありません (001-999).")


def single_image_encoding(
    output_name: str, source: Image.Image, cropped: Image.Image, alpha_format: str,
) -> SingleImageEncoding:
    base, original_suffix = os.path.splitext(output_name)
    original_suffix = original_suffix.lower()
    suffix = original_suffix if original_suffix in _SINGLE_SUFFIXES else ".png"
    try:
        has_alpha = "A" in cropped.getbands() or (
            cropped.mode == "P" and "transparency" in (cropped.info or {})
        )
    except Exception:
        has_alpha = False

    if has_alpha:
        preference = str(alpha_format).lower()
        suffix = "." + preference if preference in ("png", "webp") else ".png"

    options = {}
    if suffix in (".jpg", ".jpeg"):
        options.update(quality=95, subsampling=0, optimize=True)
    elif suffix == ".webp":
        if has_alpha:
            options.update(lossless=True, quality=100, method=6)
        else:
            options.update(quality=90, method=4)
    elif suffix == ".png":
        options["compress_level"] = 6

    try:
        info = getattr(source, "info", None) or {}
    except Exception:
        info = {}
    for key in ("exif", "icc_profile"):
        if info.get(key):
            options[key] = info[key]
    return SingleImageEncoding(base, original_suffix, suffix, options)


def batch_output_path(directory: Path, output_name: str, *, overwrite: bool) -> Path:
    base, suffix = os.path.splitext(output_name)
    suffix = suffix.lower()
    if suffix not in _BATCH_SUFFIXES:
        suffix = ".png"
    if overwrite:
        return directory / f"{base}{suffix}"

    candidate = directory / f"{base}_cropped{suffix}"
    if not candidate.exists():
        return candidate
    for index in range(2, 10000):
        candidate = directory / f"{base}_cropped_{index:03d}{suffix}"
        if not candidate.exists():
            return candidate
    return candidate


def load_copy_source(path: str) -> tuple[Image.Image, CopySource] | None:
    """Decode and identify the same compressed bytes without comparing pixels."""
    expected_format = _COPY_FORMATS.get(Path(path).suffix.lower())
    if expected_format is None:
        return None
    with open(path, "rb") as source:
        before = os.fstat(source.fileno())
        if before.st_size <= _MAX_SOURCE_SNAPSHOT:
            data = source.read(_MAX_SOURCE_SNAPSHOT + 1)
            if len(data) <= _MAX_SOURCE_SNAPSHOT:
                with BytesIO(data) as buffer:
                    return _decode_copy_source(buffer, expected_format, hashlib.sha256(data).digest())

        source.seek(0)
        digest = hashlib.file_digest(source, "sha256").digest()
        source.seek(0)
        image, capture = _decode_copy_source(source, expected_format, digest)
        try:
            source.seek(0)
            observed = hashlib.file_digest(source, "sha256").digest()
            after = os.fstat(source.fileno())
            if observed != digest or _version(before) != _version(after):
                raise OSError(f"The source file changed while opening: {path}")
        except BaseException:
            image.close()
            raise
        return image, capture


def _decode_copy_source(stream, expected_format: str, digest: bytes) -> tuple[Image.Image, CopySource]:
    with Image.open(stream) as image:
        eligible = (
            image.format == expected_format
            and image.getexif().get(274, 1) == 1
        )
        current = ImageOps.exif_transpose(image)
    return current, CopySource(digest, eligible)


def _version(info: os.stat_result) -> tuple[int, ...]:
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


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
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        raise OSError(f"Cannot safely replace a reparse point: {path}")
    return _version(info)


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
    if version is not None:
        _replace_existing(temporary, destination, version)
    elif os.name == "nt":
        # Windows rename refuses to replace a file created by a competing save.
        temporary.rename(destination)
    else:
        os.link(temporary, destination)


def _replace_existing(temporary: Path, destination: Path, version: tuple[int, ...]) -> None:
    if os.name != "nt":
        shutil.copymode(destination, temporary, follow_symlinks=False)
        temporary.replace(destination)
        return

    # Keep the recovery path beside the destination with a non-image suffix.
    # ReplaceFileW needs an unused path so it can move the original there.
    while True:
        backup = destination.with_name(f".gazou-recovery-{uuid4().hex}.bak")
        try:
            backup.lstat()
        except FileNotFoundError:
            break
    try:
        _call_windows_replace(temporary, destination, backup)
    except OSError as error:
        try:
            restored = _restore_windows_backup(backup, destination, version)
        except OSError as observation_error:
            raise OSError(
                f"{error}; could not confirm recovery: {observation_error}. "
                f"Inspect original path {destination} and recovery path {backup}."
            ) from error
        if restored:
            raise
        raise OSError(
            f"{error}; original could not be restored safely. "
            f"Inspect original path {destination} and recovery path {backup}."
        ) from error

    # Publication succeeded. Clean up only the backup we can identify as the
    # previous destination. Cleanup failure does not invalidate the output.
    try:
        if _destination_version(backup) != version:
            raise OSError("unexpected backup identity")
        backup.unlink()
    except OSError as error:
        logging.getLogger(__name__).warning(
            "Image saved to %s; could not remove recovery file %s: %s",
            destination, backup, error,
        )


def _restore_windows_backup(backup: Path, destination: Path, version: tuple[int, ...]) -> bool:
    backup_version = _destination_version(backup)
    destination_version = _destination_version(destination)
    if backup_version is None:
        return destination_version == version
    if backup_version != version or destination_version is not None:
        return False
    # On Windows rename fails if another writer has claimed the path.
    backup.rename(destination)
    return True


def _call_windows_replace(temporary: Path, destination: Path, backup: Path) -> None:
    # Keep Windows' metadata merge (DACL, streams) and report merge failures.
    import ctypes
    from ctypes import wintypes

    replace = ctypes.WinDLL("kernel32", use_last_error=True).ReplaceFileW
    replace.argtypes = [
        wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
        wintypes.DWORD, wintypes.LPVOID, wintypes.LPVOID,
    ]
    replace.restype = wintypes.BOOL
    if not replace(
        os.path.abspath(destination), os.path.abspath(temporary), os.path.abspath(backup),
        0, None, None,
    ):
        raise ctypes.WinError(ctypes.get_last_error())


def _encode(
    image: Image.Image, destination: Path, version: tuple[int, ...] | None, save_options,
    source_generation: SourceGeneration | None = None, source_digest: bytes | None = None,
) -> None:
    with _temporary_output(destination) as temporary:
        image.save(temporary, **save_options)
        if source_generation is not None:
            source_generation.verify(destination, source_digest)
        _publish(temporary, destination, version)


def save_encoded_image(
    image: Image.Image, destination: Path, *, overwrite: bool,
    source_generation: SourceGeneration | None = None, source_digest: bytes | None = None,
    **save_options,
) -> None:
    """Publish only a completed encoding, checking the destination first."""
    version = _destination_version(destination) if overwrite else None
    _encode(
        image, destination, version, save_options,
        source_generation if overwrite else None, source_digest,
    )


def save_full_lossy_image(
    image: Image.Image,
    source_path: str,
    destination: Path,
    copy_source: CopySource | None,
    image_unchanged: bool,
    *,
    overwrite: bool = True,
    source_generation: SourceGeneration | None = None,
    **save_options,
) -> bool:
    """Save the rendered image or publish a verified byte-for-byte source copy."""
    if copy_source is not None:
        source = Path(source_path)
        same_file = overwrite and _same_file(source, destination)
        if same_file:
            can_reuse = image_unchanged and copy_source.eligible
            if can_reuse and source_generation is not None:
                source_generation.verify(source, copy_source.digest)
                return True

            version = None if can_reuse else _destination_version(destination)
            if _digest(source) != copy_source.digest:
                raise OSError(f"The source file changed after opening: {source}")
            if can_reuse:
                return True
            _encode(image, destination, version, save_options, source_generation, copy_source.digest)
            return False
        elif image_unchanged and copy_source.eligible:
            version = _destination_version(destination) if overwrite else None
            with _temporary_output(destination) as temporary:
                try:
                    shutil.copy2(source, temporary)
                    matches = _digest(temporary) == copy_source.digest
                except OSError:
                    matches = False
                if matches:
                    if overwrite and source_generation is not None:
                        source_generation.verify(destination, copy_source.digest)
                    _publish(temporary, destination, version)
                    return True
    version = _destination_version(destination) if overwrite else None
    _encode(
        image, destination, version, save_options,
        source_generation if overwrite else None,
        copy_source.digest if copy_source is not None else None,
    )
    return False


def jpeg_compatible(image: Image.Image, extension: str) -> Image.Image:
    try:
        if (extension or "").lower() in ("jpg", "jpeg"):
            if "A" in image.getbands():
                with Image.new("RGBA", image.size, (255, 255, 255, 255)) as background:
                    return Image.alpha_composite(background, image.convert("RGBA")).convert("RGB")
            if image.mode not in ("RGB", "L", "CMYK"):
                return image.convert("RGB")
    except Exception:
        pass
    return image


@dataclass(frozen=True)
class CropWriteResult:
    path: Path
    representation: Literal["source_copy", "full_encoding", "encoding"]


def write_single_crop(
    cropped: Image.Image,
    source: Image.Image,
    source_path: str,
    output_directory: Path,
    output_name: str,
    alpha_format: str,
    *,
    overwrite: bool,
    full_cover: bool,
    copy_source: CopySource | None,
    source_generation: SourceGeneration | None,
    image_unchanged: bool,
) -> CropWriteResult:
    encoding = single_image_encoding(output_name, source, cropped, alpha_format)
    destination = encoding.path(output_directory, overwrite=overwrite)
    image = jpeg_compatible(cropped, encoding.suffix[1:])
    try:
        if full_cover and encoding.allows_lossless_copy:
            copied = save_full_lossy_image(
                image, source_path, destination, copy_source, image_unchanged,
                overwrite=overwrite, source_generation=source_generation, **encoding.options,
            )
            return CropWriteResult(destination, "source_copy" if copied else "full_encoding")

        save_encoded_image(
            image, destination, overwrite=overwrite, source_generation=source_generation,
            source_digest=copy_source.digest if copy_source is not None else None,
            **encoding.options,
        )
        return CropWriteResult(destination, "encoding")
    finally:
        if image is not cropped:
            image.close()
