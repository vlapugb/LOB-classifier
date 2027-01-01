"""Safe multi-source RGB image loader without EXIF orientation transforms."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from lob_classifier.domain.models import RawImagePayload

_PIL_DECODE_ERRORS = (
    Image.DecompressionBombError,
    UnidentifiedImageError,
    OSError,
    ValueError,
    SyntaxError,
    TypeError,
)


class IngestionError(Exception):
    """Raised when an input image payload cannot be safely decoded."""


def _validate_pixel_limit(width: int, height: int, max_pixels: int) -> None:
    if width <= 0 or height <= 0:
        raise IngestionError(f"Image dimensions must be positive, got ({width}, {height})")
    if width * height > max_pixels:
        raise IngestionError(
            f"Image pixel count {width * height} exceeds max_pixels limit of {max_pixels}"
        )


def _decode_pil_image(image: Image.Image, max_pixels: int) -> np.ndarray:
    """Validate bounds and convert a PIL image to contiguous RGB uint8 without EXIF rotation."""
    width, height = image.size
    _validate_pixel_limit(width, height, max_pixels)
    try:
        rgb_image = image if image.mode == "RGB" else image.convert("RGB")
        # Never call ImageOps.exif_transpose: LOB price/time axes must not rotate or flip.
        return np.array(rgb_image, dtype=np.uint8, copy=True, order="C")
    except _PIL_DECODE_ERRORS as exc:
        raise IngestionError(f"Failed to decode image pixels: {exc}") from exc


def _decode_numpy_array(array: np.ndarray, max_pixels: int) -> np.ndarray:
    """Validate shape/dtype and return an independent contiguous RGB uint8 copy."""
    if not isinstance(array, np.ndarray):
        raise IngestionError(f"Expected numpy.ndarray payload, got {type(array).__name__}")
    if array.dtype != np.uint8:
        raise IngestionError(f"Unsupported array dtype {array.dtype}; expected uint8")

    if array.ndim == 2:
        height, width = array.shape
        _validate_pixel_limit(width, height, max_pixels)
        return np.ascontiguousarray(np.repeat(array[:, :, np.newaxis], 3, axis=2), dtype=np.uint8)

    if array.ndim == 3 and array.shape[2] == 3:
        height, width = array.shape[:2]
        _validate_pixel_limit(width, height, max_pixels)
        return np.array(array, dtype=np.uint8, copy=True, order="C")

    if array.ndim == 3 and array.shape[2] == 4:
        height, width = array.shape[:2]
        _validate_pixel_limit(width, height, max_pixels)
        return np.array(array[:, :, :3], dtype=np.uint8, copy=True, order="C")

    raise IngestionError(
        f"Unsupported array shape {array.shape}; expected (H, W), (H, W, 3), or (H, W, 4)"
    )


def load_rgb_array(
    payload: RawImagePayload,
    max_file_bytes: int = 20_000_000,
    max_pixels: int = 25_000_000,
) -> np.ndarray:
    """Decode a RawImagePayload into a contiguous (H, W, 3) uint8 RGB numpy array.

    Supports file paths, raw bytes, PIL images, and numpy arrays. Enforces
    ``max_file_bytes`` and ``max_pixels`` before full pixel decode and never
    applies EXIF rotation or flipping.
    """
    if max_file_bytes <= 0:
        raise IngestionError(f"max_file_bytes must be positive, got {max_file_bytes}")
    if max_pixels <= 0:
        raise IngestionError(f"max_pixels must be positive, got {max_pixels}")

    if payload.image_path is not None:
        path = Path(payload.image_path)
        try:
            if not path.exists():
                raise IngestionError(f"Image file does not exist: {path}")
            if not path.is_file():
                raise IngestionError(f"Image path is not a file: {path}")
            file_size = path.stat().st_size
            if file_size > max_file_bytes:
                raise IngestionError(
                    f"Image file size {file_size} bytes exceeds limit of {max_file_bytes}"
                )
            with Image.open(path) as image:
                return _decode_pil_image(image, max_pixels=max_pixels)
        except IngestionError:
            raise
        except _PIL_DECODE_ERRORS as exc:
            raise IngestionError(f"Failed to load image file {path}: {exc}") from exc

    if payload.image_bytes is not None:
        data = payload.image_bytes
        if not isinstance(data, bytes):
            raise IngestionError(f"Expected bytes payload, got {type(data).__name__}")
        if len(data) > max_file_bytes:
            raise IngestionError(
                f"Image byte length {len(data)} exceeds limit of {max_file_bytes}"
            )
        try:
            with Image.open(io.BytesIO(data)) as image:
                return _decode_pil_image(image, max_pixels=max_pixels)
        except IngestionError:
            raise
        except _PIL_DECODE_ERRORS as exc:
            raise IngestionError(f"Failed to decode image bytes: {exc}") from exc

    if payload.pil_image is not None:
        if not isinstance(payload.pil_image, Image.Image):
            raise IngestionError(
                f"Expected PIL.Image.Image payload, got {type(payload.pil_image).__name__}"
            )
        return _decode_pil_image(payload.pil_image, max_pixels=max_pixels)

    if payload.array is not None:
        return _decode_numpy_array(payload.array, max_pixels=max_pixels)

    raise IngestionError("RawImagePayload does not contain any image source")
