"""Deterministic content hashing and perceptual dHash utilities."""

from __future__ import annotations

import hashlib
import string

import numpy as np
from PIL import Image

_HEX_DIGITS = frozenset(string.hexdigits)


def compute_content_hash(rgb: np.ndarray) -> str:
    """Compute a SHA-256 hex digest incorporating shape, dtype, and contiguous bytes."""
    hasher = hashlib.sha256()
    hasher.update(str(rgb.shape).encode("ascii"))
    hasher.update(b":")
    hasher.update(str(rgb.dtype).encode("ascii"))
    hasher.update(b":")
    hasher.update(np.ascontiguousarray(rgb).tobytes())
    return hasher.hexdigest()


def compute_dhash(rgb: np.ndarray, hash_size: int = 8) -> str:
    """Compute a lowercase hexadecimal difference hash (dHash) for an RGB image."""
    if hash_size < 2 or (hash_size * hash_size) % 4 != 0:
        raise ValueError(
            f"hash_size must be >= 2 and produce a multiple of 4 bits, got {hash_size}"
        )

    gray = Image.fromarray(rgb, mode="RGB").convert("L")
    resized = gray.resize((hash_size + 1, hash_size), resample=Image.Resampling.BILINEAR)
    pixels = np.asarray(resized, dtype=np.uint8)
    diff = pixels[:, :-1] > pixels[:, 1:]

    value = 0
    for bit in diff.ravel():
        value = (value << 1) | int(bit)

    hex_length = (hash_size * hash_size) // 4
    return f"{value:0{hex_length}x}"


def hamming_distance(hash_a: str, hash_b: str) -> int:
    """Return the exact bit-level Hamming distance between two equal-length hex strings."""
    if not isinstance(hash_a, str) or not isinstance(hash_b, str):
        raise ValueError("Hashes must be hexadecimal strings")
    if len(hash_a) == 0 or len(hash_a) != len(hash_b):
        raise ValueError(
            f"Hashes must be non-empty strings of equal length, got {len(hash_a)} and {len(hash_b)}"
        )
    if not all(ch in _HEX_DIGITS for ch in hash_a) or not all(ch in _HEX_DIGITS for ch in hash_b):
        raise ValueError("Hashes must contain only hexadecimal characters")

    return (int(hash_a, 16) ^ int(hash_b, 16)).bit_count()
