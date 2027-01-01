"""Unit tests for the lob_classifier.ingestion stage."""

from __future__ import annotations

import io
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest
from PIL import Image

from lob_classifier.domain import (
    IngestionConfig,
    NormalizedImage,
    QualityConfig,
    RawImagePayload,
    ROIConfig,
    SampleMetadata,
)
from lob_classifier.ingestion import (
    IngestionError,
    IngestionStage,
    QualityGate,
    apply_roi_crop,
    compute_content_hash,
    compute_dhash,
    hamming_distance,
    load_rgb_array,
    make_readonly,
)


def _encode_png_bytes(rgb: np.ndarray, mode: str = "RGB") -> bytes:
    """Encode an array into PNG bytes."""
    image = Image.fromarray(rgb, mode=mode)
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def _make_sparse_lob(
    width: int = 128,
    height: int = 128,
    ask_intensity: int = 140,
    bid_intensity: int = 160,
    right_empty_cols: int = 0,
    blue_value: int = 0,
) -> np.ndarray:
    """Create a synthetic sparse LOB heatmap matching btc-lob-heatmaps layout."""
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    if blue_value > 0:
        rgb[:, :, 2] = blue_value
    active_width = max(0, width - right_empty_cols)
    mid = height // 2
    ask_top = max(0, mid - 10)
    bid_bottom = min(height, mid + 11)
    if active_width > 0:
        if ask_intensity > 0:
            rgb[ask_top:mid, :active_width, 0] = ask_intensity
        if bid_intensity > 0:
            rgb[mid + 1 : bid_bottom, :active_width, 1] = bid_intensity
    return rgb


class TestLoadRgbArray:
    """Tests for multi-source RGB decoding without EXIF rotation."""

    def test_path_bytes_pil_and_ndarray_decode_identically(
        self, tmp_path: Path, sample_lob_rgb: np.ndarray
    ) -> None:
        png_bytes = _encode_png_bytes(sample_lob_rgb)
        png_path = tmp_path / "sample.png"
        png_path.write_bytes(png_bytes)
        pil_img = Image.fromarray(sample_lob_rgb, mode="RGB")

        from_path = load_rgb_array(RawImagePayload(image_path=png_path))
        from_str_path = load_rgb_array(RawImagePayload(image_path=str(png_path)))
        from_bytes = load_rgb_array(RawImagePayload(image_bytes=png_bytes))
        from_pil = load_rgb_array(RawImagePayload(pil_image=pil_img))
        from_array = load_rgb_array(RawImagePayload(array=sample_lob_rgb))

        for arr in (from_path, from_str_path, from_bytes, from_pil, from_array):
            assert arr.shape == (128, 128, 3)
            assert arr.dtype == np.uint8
            assert arr.flags.c_contiguous
            np.testing.assert_array_equal(arr, sample_lob_rgb)

    @pytest.mark.parametrize("mode", ["L", "LA", "RGBA", "P"])
    def test_pil_modes_convert_to_rgb_uint8(self, mode: str) -> None:
        base = Image.fromarray(_make_sparse_lob(32, 24), mode="RGB")
        converted = base.convert(mode)
        expected = np.array(converted.convert("RGB"), dtype=np.uint8)

        result = load_rgb_array(RawImagePayload(pil_image=converted))

        assert result.shape == (24, 32, 3)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, expected)

    def test_numpy_2d_expands_to_three_channels(self) -> None:
        gray = np.arange(12, dtype=np.uint8).reshape(3, 4)
        result = load_rgb_array(RawImagePayload(array=gray))

        assert result.shape == (3, 4, 3)
        assert result.dtype == np.uint8
        for ch in range(3):
            np.testing.assert_array_equal(result[:, :, ch], gray)

    def test_numpy_rgba_drops_alpha_channel(self) -> None:
        rgba = np.zeros((8, 10, 4), dtype=np.uint8)
        rgba[:, :, 0] = 100
        rgba[:, :, 1] = 150
        rgba[:, :, 2] = 50
        rgba[:, :, 3] = 128

        result = load_rgb_array(RawImagePayload(array=rgba))

        assert result.shape == (8, 10, 3)
        assert result.dtype == np.uint8
        np.testing.assert_array_equal(result, rgba[:, :, :3])

    @pytest.mark.parametrize(
        "bad_array",
        [
            np.zeros((8,), dtype=np.uint8),
            np.zeros((8, 8, 2), dtype=np.uint8),
            np.zeros((8, 8, 5), dtype=np.uint8),
            np.zeros((2, 8, 8, 3), dtype=np.uint8),
            np.zeros((8, 8, 3), dtype=np.float32),
            np.zeros((8, 8, 3), dtype=np.int16),
        ],
    )
    def test_numpy_unsupported_shape_or_dtype_raises_ingestion_error(
        self, bad_array: np.ndarray
    ) -> None:
        with pytest.raises(IngestionError):
            load_rgb_array(RawImagePayload(array=bad_array))

    def test_does_not_apply_exif_transpose(self) -> None:
        # Asymmetric non-square image so any 90/270-degree rotation changes shape.
        rgb = np.zeros((16, 32, 3), dtype=np.uint8)
        rgb[0:4, 0:8, 0] = 255
        img = Image.fromarray(rgb, mode="RGB")
        exif = img.getexif()
        exif[0x0112] = 6  # Orientation: Rotate 90 CW

        buffer = io.BytesIO()
        img.save(buffer, format="JPEG", quality=95, exif=exif.tobytes())
        exif_bytes = buffer.getvalue()

        decoded = load_rgb_array(RawImagePayload(image_bytes=exif_bytes))
        assert decoded.shape == (16, 32, 3)
        # Top-left bright corner must remain in the top-left corner.
        assert decoded[0:4, 0:8, 0].mean() > 200
        assert decoded[12:16, 24:32, 0].mean() < 20

    def test_missing_file_raises_ingestion_error(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.png"
        with pytest.raises(IngestionError):
            load_rgb_array(RawImagePayload(image_path=missing))

    def test_directory_path_raises_ingestion_error(self, tmp_path: Path) -> None:
        with pytest.raises(IngestionError):
            load_rgb_array(RawImagePayload(image_path=tmp_path))

    def test_corrupt_bytes_raises_ingestion_error(self) -> None:
        with pytest.raises(IngestionError):
            load_rgb_array(RawImagePayload(image_bytes=b"not a valid image payload"))

    def test_file_exceeding_max_file_bytes_raises_ingestion_error(
        self, tmp_path: Path, sample_lob_rgb: np.ndarray
    ) -> None:
        png_bytes = _encode_png_bytes(sample_lob_rgb)
        png_path = tmp_path / "big.png"
        png_path.write_bytes(png_bytes)

        with pytest.raises(IngestionError):
            load_rgb_array(
                RawImagePayload(image_path=png_path),
                max_file_bytes=len(png_bytes) - 1,
            )

    def test_bytes_exceeding_max_file_bytes_raises_ingestion_error(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        png_bytes = _encode_png_bytes(sample_lob_rgb)
        with pytest.raises(IngestionError):
            load_rgb_array(
                RawImagePayload(image_bytes=png_bytes),
                max_file_bytes=len(png_bytes) - 1,
            )

    def test_image_exceeding_max_pixels_raises_ingestion_error_before_decode(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        png_bytes = _encode_png_bytes(sample_lob_rgb)
        with pytest.raises(IngestionError):
            load_rgb_array(
                RawImagePayload(image_bytes=png_bytes),
                max_pixels=128 * 128 - 1,
            )

        pil_img = Image.fromarray(sample_lob_rgb, mode="RGB")
        with pytest.raises(IngestionError):
            load_rgb_array(
                RawImagePayload(pil_image=pil_img),
                max_pixels=128 * 128 - 1,
            )

        with pytest.raises(IngestionError):
            load_rgb_array(
                RawImagePayload(array=sample_lob_rgb),
                max_pixels=128 * 128 - 1,
            )

    def test_decompression_bomb_error_converted_to_ingestion_error(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        png_bytes = _encode_png_bytes(sample_lob_rgb)
        with (
            patch(
                "lob_classifier.ingestion.loader.Image.open",
                side_effect=Image.DecompressionBombError("too many pixels"),
            ),
            pytest.raises(IngestionError),
        ):
            load_rgb_array(RawImagePayload(image_bytes=png_bytes))

    def test_invalid_pil_object_raises_ingestion_error(self) -> None:
        with pytest.raises(IngestionError):
            load_rgb_array(RawImagePayload(pil_image="not a pil image"))

    def test_returns_independent_copy_from_numpy_input(self) -> None:
        src = _make_sparse_lob(16, 16)
        original = int(src[0, 0, 0])
        loaded = load_rgb_array(RawImagePayload(array=src))
        src[0, 0, 0] = 255
        assert loaded[0, 0, 0] == original


class TestPreprocessing:
    """Tests for ROI cropping and read-only conversion."""

    def test_make_readonly_sets_flag_and_copies_writeable(self) -> None:
        src = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        ro = make_readonly(src)

        assert ro.flags.writeable is False
        assert ro.flags.c_contiguous
        src[0, 0, 0] = 255
        assert ro[0, 0, 0] == 0

    def test_make_readonly_copies_non_contiguous_readonly_array(self) -> None:
        src = np.arange(48, dtype=np.uint8).reshape(4, 4, 3)
        view = src[:, ::2, :]
        view.setflags(write=False)
        assert not view.flags.c_contiguous

        ro = make_readonly(view)
        assert ro.flags.writeable is False
        assert ro.flags.c_contiguous
        np.testing.assert_array_equal(ro, view)

    def test_null_roi_preserves_full_frame_and_readonly(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        out, applied = apply_roi_crop(sample_lob_rgb, None)

        assert applied is False
        assert out.shape == (128, 128, 3)
        assert out.flags.writeable is False
        np.testing.assert_array_equal(out, sample_lob_rgb)

    def test_relative_roi_crops_expected_region(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        roi = ROIConfig(left=0.25, top=0.0, right=0.75, bottom=1.0, relative=True)
        out, applied = apply_roi_crop(sample_lob_rgb, roi)

        assert applied is True
        assert out.shape == (128, 64, 3)
        assert out.flags.writeable is False
        np.testing.assert_array_equal(out, sample_lob_rgb[:, 32:96, :])

    def test_absolute_pixel_roi_crops_expected_region(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        roi = ROIConfig(left=10, top=20, right=50, bottom=80, relative=False)
        out, applied = apply_roi_crop(sample_lob_rgb, roi)

        assert applied is True
        assert out.shape == (60, 40, 3)
        assert out.flags.writeable is False
        np.testing.assert_array_equal(out, sample_lob_rgb[20:80, 10:50, :])

    def test_out_of_bounds_absolute_roi_raises_value_error(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        roi = ROIConfig(left=200, top=0, right=250, bottom=50, relative=False)
        with pytest.raises(ValueError, match="empty"):
            apply_roi_crop(sample_lob_rgb, roi)


class TestQualityGate:
    """Tests for sparse LOB heatmap quality gating."""

    def test_valid_sparse_heatmap_passes(self, sample_lob_rgb: np.ndarray) -> None:
        gate = QualityGate(QualityConfig())
        report = gate.evaluate(sample_lob_rgb)

        assert report.passed is True
        assert report.reasons == ()
        assert report.metrics["width"] == 128.0
        assert report.metrics["height"] == 128.0
        assert 0.01 <= report.metrics["occupied_ratio"] <= 0.30
        assert report.metrics["ask_pixels"] > 0
        assert report.metrics["bid_pixels"] > 0
        assert report.metrics["right_edge_occupied_pixels"] >= 2
        assert report.metrics["saturated_ratio"] == 0.0
        assert report.metrics["unused_channel_mean"] == 0.0

    def test_blank_image_rejected(self) -> None:
        blank = np.zeros((128, 128, 3), dtype=np.uint8)
        report = QualityGate(QualityConfig()).evaluate(blank)

        assert report.passed is False
        assert len(report.reasons) >= 1
        assert report.metrics["occupied_ratio"] == 0.0

    def test_single_side_ask_only_rejected(self) -> None:
        ask_only = _make_sparse_lob(ask_intensity=140, bid_intensity=0)
        report = QualityGate(QualityConfig()).evaluate(ask_only)

        assert report.passed is False
        assert any("bid" in reason.lower() for reason in report.reasons)

    def test_single_side_bid_only_rejected(self) -> None:
        bid_only = _make_sparse_lob(ask_intensity=0, bid_intensity=160)
        report = QualityGate(QualityConfig()).evaluate(bid_only)

        assert report.passed is False
        assert any("ask" in reason.lower() for reason in report.reasons)

    def test_single_side_allowed_when_require_both_sides_false(self) -> None:
        ask_only = _make_sparse_lob(ask_intensity=140, bid_intensity=0)
        cfg = QualityConfig(require_both_sides=False)
        report = QualityGate(cfg).evaluate(ask_only)

        assert report.passed is True

    def test_dead_right_edge_rejected(self) -> None:
        dead_right = _make_sparse_lob(right_empty_cols=4)
        cfg = QualityConfig(right_edge_cols=4, min_right_edge_occupied_pixels=2)
        report = QualityGate(cfg).evaluate(dead_right)

        assert report.passed is False
        assert any("right-edge" in reason.lower() for reason in report.reasons)

    def test_wrong_expected_dimensions_rejected(self) -> None:
        small = _make_sparse_lob(width=64, height=64)
        report = QualityGate(QualityConfig(expected_width=128, expected_height=128)).evaluate(small)

        assert report.passed is False
        assert any("width" in reason.lower() for reason in report.reasons)
        assert any("height" in reason.lower() for reason in report.reasons)

    def test_below_min_dimensions_rejected(self) -> None:
        tiny = _make_sparse_lob(width=16, height=16)
        cfg = QualityConfig(
            expected_width=None,
            expected_height=None,
            min_width=32,
            min_height=32,
        )
        report = QualityGate(cfg).evaluate(tiny)

        assert report.passed is False
        assert any("width" in reason.lower() for reason in report.reasons)
        assert any("height" in reason.lower() for reason in report.reasons)

    def test_over_occupied_image_rejected(self) -> None:
        full = np.full((128, 128, 3), 100, dtype=np.uint8)
        full[:, :, 2] = 0
        report = QualityGate(QualityConfig(max_occupied_ratio=0.95)).evaluate(full)

        assert report.passed is False
        assert any("occupied" in reason.lower() for reason in report.reasons)

    def test_over_saturated_image_rejected(self) -> None:
        saturated = _make_sparse_lob(ask_intensity=255, bid_intensity=255)
        report = QualityGate(QualityConfig(max_saturated_ratio=0.5)).evaluate(saturated)

        assert report.passed is False
        assert report.metrics["saturated_ratio"] == pytest.approx(1.0)
        assert any("saturated" in reason.lower() for reason in report.reasons)

    def test_blue_channel_noise_rejected_when_enabled(self) -> None:
        noisy = _make_sparse_lob(blue_value=20)
        cfg = QualityConfig(check_blue_channel_empty=True, max_blue_mean=5.0)
        report = QualityGate(cfg).evaluate(noisy)

        assert report.passed is False
        assert report.metrics["unused_channel_mean"] == pytest.approx(20.0)
        assert any("channel" in reason.lower() for reason in report.reasons)

    def test_custom_channel_mapping_checks_remaining_channel(self) -> None:
        rgb = np.zeros((128, 128, 3), dtype=np.uint8)
        rgb[54:64, :, 2] = 140  # ask in B
        rgb[65:75, :, 0] = 160  # bid in R
        rgb[:, :, 1] = 12  # unused G channel noisy
        cfg = QualityConfig(check_blue_channel_empty=True, max_blue_mean=5.0)
        report = QualityGate(cfg).evaluate(rgb, ask_channel=2, bid_channel=0)

        assert report.passed is False
        assert report.metrics["unused_channel_mean"] == pytest.approx(12.0)

    def test_invalid_channels_raise_value_error(self, sample_lob_rgb: np.ndarray) -> None:
        gate = QualityGate(QualityConfig())
        with pytest.raises(ValueError):
            gate.evaluate(sample_lob_rgb, ask_channel=0, bid_channel=0)
        with pytest.raises(ValueError):
            gate.evaluate(sample_lob_rgb, ask_channel=0, bid_channel=3)


class TestHashing:
    """Tests for SHA-256 content hash, dHash, and Hamming distance."""

    def test_identical_images_have_matching_hashes_and_zero_distance(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        copy = sample_lob_rgb.copy()
        sha_a = compute_content_hash(sample_lob_rgb)
        sha_b = compute_content_hash(copy)
        dhash_a = compute_dhash(sample_lob_rgb)
        dhash_b = compute_dhash(copy)

        assert len(sha_a) == 64
        assert sha_a == sha_b
        assert len(dhash_a) == 16
        assert dhash_a == dhash_b
        assert hamming_distance(dhash_a, dhash_b) == 0

    def test_shape_change_changes_content_hash(self) -> None:
        arr_a = np.arange(24, dtype=np.uint8).reshape(2, 4, 3)
        arr_b = arr_a.reshape(4, 2, 3)

        assert compute_content_hash(arr_a) != compute_content_hash(arr_b)

    def test_single_pixel_edit_changes_sha256_keeps_small_dhash_distance(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        edited = sample_lob_rgb.copy()
        edited[10, 10, 0] = min(255, int(edited[10, 10, 0]) + 15)

        assert compute_content_hash(sample_lob_rgb) != compute_content_hash(edited)
        dist = hamming_distance(compute_dhash(sample_lob_rgb), compute_dhash(edited))
        assert dist <= 2

    @pytest.mark.parametrize("hash_size", [2, 4, 8, 16])
    def test_dhash_length_scales_with_hash_size(
        self, sample_lob_rgb: np.ndarray, hash_size: int
    ) -> None:
        digest = compute_dhash(sample_lob_rgb, hash_size=hash_size)
        expected_len = (hash_size * hash_size) // 4
        assert len(digest) == expected_len
        int(digest, 16)

    def test_invalid_dhash_size_raises_value_error(self, sample_lob_rgb: np.ndarray) -> None:
        with pytest.raises(ValueError):
            compute_dhash(sample_lob_rgb, hash_size=1)
        with pytest.raises(ValueError):
            compute_dhash(sample_lob_rgb, hash_size=3)

    def test_hamming_distance_exact_value(self) -> None:
        assert hamming_distance("0000", "000f") == 4
        assert hamming_distance("f0f0", "0f0f") == 16
        assert hamming_distance("0000000000000000", "ffffffffffffffff") == 64

    @pytest.mark.parametrize(
        ("hash_a", "hash_b"),
        [
            ("00", "0000"),
            ("", ""),
            ("zzzz", "0000"),
            ("0x01", "0001"),
            (" 001", "0001"),
            ("-001", "0001"),
        ],
    )
    def test_hamming_distance_rejects_invalid_inputs(
        self, hash_a: str, hash_b: str
    ) -> None:
        with pytest.raises(ValueError):
            hamming_distance(hash_a, hash_b)


class TestIngestionStage:
    """Tests for end-to-end IngestionStage orchestration."""

    def test_run_returns_complete_normalized_image(
        self, sample_lob_rgb: np.ndarray
    ) -> None:
        metadata = SampleMetadata(sample_id="s-001", symbol="BTCUSDT")
        cfg = IngestionConfig(
            roi=ROIConfig(left=0.25, top=0.0, right=0.75, bottom=1.0, relative=True),
            quality=QualityConfig(expected_width=64, expected_height=128),
            dhash_size=8,
        )
        stage = IngestionStage(cfg)
        result = stage.run(RawImagePayload(array=sample_lob_rgb, metadata=metadata))

        assert isinstance(result, NormalizedImage)
        assert result.original_size == (128, 128)
        assert result.cropped_size == (64, 128)
        assert result.roi_applied is True
        assert result.rgb.shape == (128, 64, 3)
        assert result.rgb.flags.writeable is False
        assert len(result.content_hash) == 64
        assert len(result.phash) == 16
        assert result.quality_report.passed is True
        assert result.metadata is metadata

    def test_quality_failure_still_produces_normalized_image(self) -> None:
        blank = np.zeros((128, 128, 3), dtype=np.uint8)
        stage = IngestionStage(IngestionConfig())
        result = stage.run(RawImagePayload(array=blank))

        assert isinstance(result, NormalizedImage)
        assert result.quality_report.passed is False
        assert len(result.quality_report.reasons) >= 1
        assert result.rgb.shape == (128, 128, 3)
        assert result.rgb.flags.writeable is False
        assert len(result.content_hash) == 64
        assert len(result.phash) == 16
