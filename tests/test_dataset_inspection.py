"""
tests/test_dataset_inspection.py
=================================
Unit tests for Phase 2 — Dataset Inspection scripts.

These tests run WITHOUT requiring real datasets to be downloaded.
They use temporary directories with synthetic test images to verify:
  - The utility functions work correctly.
  - The inspection scripts handle absent data gracefully.
  - Image validation correctly classifies ok/corrupted/suspicious files.
  - Duplicate detection works.
  - CSV reading works correctly.

Run with (from project root, venv activated):
    pytest tests/test_dataset_inspection.py -v
"""

from __future__ import annotations

import csv
import hashlib
import json
import struct
import zlib
from pathlib import Path

import pytest
from PIL import Image
import io


# ── Add project root to sys.path ──────────────────────────────────────────────
import sys
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts._dataset_utils import (
    collect_image_paths,
    dataset_present,
    extension_counts,
    file_hash,
    format_bytes,
    inspect_image,
    read_csv_summary,
    read_json_summary,
    directory_tree,
)


# ═════════════════════════════════════════════════════════════════════════════
# Fixtures — Synthetic Test Data
# ═════════════════════════════════════════════════════════════════════════════

@pytest.fixture()
def tmp_dataset(tmp_path: Path) -> Path:
    """
    Create a minimal synthetic dataset directory with:
      - 3 valid PNG images (different sizes)
      - 1 corrupted PNG (invalid bytes)
      - 1 tiny (suspicious) file
      - 1 duplicate of the first image
      - 1 CSV annotation file
      - 1 JSON annotation file
    """
    images_dir = tmp_path / "images"
    images_dir.mkdir()

    # ── 3 valid PNG images ────────────────────────────────────────────────────
    for i, (w, h) in enumerate([(512, 512), (1024, 768), (2048, 2048)]):
        img = Image.new("L", (w, h), color=128)  # Grayscale
        img.save(images_dir / f"image_{i:03d}.png")

    # ── Duplicate of image_000 ────────────────────────────────────────────────
    src = images_dir / "image_000.png"
    dup = images_dir / "image_000_duplicate.png"
    dup.write_bytes(src.read_bytes())

    # ── Corrupted PNG (invalid magic bytes) ───────────────────────────────────
    (images_dir / "corrupted.png").write_bytes(b"NOT A PNG FILE AT ALL")

    # ── Tiny file (suspicious) ────────────────────────────────────────────────
    (images_dir / "tiny.png").write_bytes(b"\x89PNG")  # Partial PNG header

    # ── CSV annotation file ───────────────────────────────────────────────────
    csv_path = tmp_path / "annotations.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["image_id", "class_name", "x_min", "y_min", "x_max", "y_max"])
        writer.writeheader()
        writer.writerow({"image_id": "image_000", "class_name": "Cardiomegaly", "x_min": 10, "y_min": 20, "x_max": 100, "y_max": 200})
        writer.writerow({"image_id": "image_001", "class_name": "No finding", "x_min": 0, "y_min": 0, "x_max": 0, "y_max": 0})
        writer.writerow({"image_id": "image_002", "class_name": "Pleural effusion", "x_min": 50, "y_min": 60, "x_max": 150, "y_max": 160})

    # ── JSON annotation file ──────────────────────────────────────────────────
    json_path = tmp_path / "annotations.json"
    coco_data = {
        "info": {"version": "1.0"},
        "images": [{"id": 1, "file_name": "image_000.png"}],
        "annotations": [{"id": 1, "image_id": 1, "bbox": [10, 20, 90, 180], "category_id": 1}],
        "categories": [{"id": 1, "name": "fracture"}],
    }
    json_path.write_text(json.dumps(coco_data))

    return tmp_path


# ═════════════════════════════════════════════════════════════════════════════
# Tests — format_bytes
# ═════════════════════════════════════════════════════════════════════════════

class TestFormatBytes:
    def test_bytes(self):
        assert format_bytes(500) == "500.0 B"

    def test_kilobytes(self):
        assert format_bytes(2048) == "2.0 KB"

    def test_megabytes(self):
        assert format_bytes(1024 * 1024) == "1.0 MB"

    def test_gigabytes(self):
        assert format_bytes(1024 ** 3) == "1.0 GB"

    def test_zero(self):
        assert format_bytes(0) == "0.0 B"


# ═════════════════════════════════════════════════════════════════════════════
# Tests — collect_image_paths
# ═════════════════════════════════════════════════════════════════════════════

class TestCollectImagePaths:
    def test_finds_all_images(self, tmp_dataset: Path):
        paths = collect_image_paths(tmp_dataset)
        names = [p.name for p in paths]
        # Should find all .png files (valid, corrupted, tiny, duplicate)
        assert "image_000.png" in names
        assert "image_001.png" in names
        assert "corrupted.png" in names

    def test_excludes_gitkeep(self, tmp_path: Path):
        (tmp_path / ".gitkeep").write_bytes(b"")
        (tmp_path / "real.png").write_bytes(b"\x89PNG\r\n")
        paths = collect_image_paths(tmp_path)
        names = [p.name for p in paths]
        assert ".gitkeep" not in names

    def test_empty_directory(self, tmp_path: Path):
        paths = collect_image_paths(tmp_path)
        assert paths == []

    def test_nonexistent_directory(self, tmp_path: Path):
        paths = collect_image_paths(tmp_path / "does_not_exist")
        assert paths == []


# ═════════════════════════════════════════════════════════════════════════════
# Tests — dataset_present
# ═════════════════════════════════════════════════════════════════════════════

class TestDatasetPresent:
    def test_returns_true_when_images_exist(self, tmp_dataset: Path):
        assert dataset_present(tmp_dataset, min_image_count=1) is True

    def test_returns_false_for_empty_dir(self, tmp_path: Path):
        assert dataset_present(tmp_path, min_image_count=1) is False

    def test_returns_false_for_nonexistent_dir(self, tmp_path: Path):
        assert dataset_present(tmp_path / "missing", min_image_count=1) is False

    def test_min_image_count_respected(self, tmp_dataset: Path):
        # tmp_dataset has several images, so 100 should return False
        assert dataset_present(tmp_dataset, min_image_count=100) is False


# ═════════════════════════════════════════════════════════════════════════════
# Tests — inspect_image
# ═════════════════════════════════════════════════════════════════════════════

class TestInspectImage:
    def test_valid_image(self, tmp_dataset: Path):
        path = tmp_dataset / "images" / "image_000.png"
        result = inspect_image(path)
        assert result["status"] == "ok"
        assert result["width"] == 512
        assert result["height"] == 512
        assert result["mode"] == "L"
        assert result["error"] is None
        assert result["size_bytes"] > 0

    def test_corrupted_image(self, tmp_dataset: Path):
        path = tmp_dataset / "images" / "corrupted.png"
        result = inspect_image(path)
        assert result["status"] == "corrupted"
        assert result["error"] is not None

    def test_missing_file(self, tmp_path: Path):
        result = inspect_image(tmp_path / "does_not_exist.png")
        assert result["status"] == "missing"
        assert result["error"] is not None

    def test_correct_dimensions(self, tmp_dataset: Path):
        path = tmp_dataset / "images" / "image_001.png"
        result = inspect_image(path)
        assert result["width"] == 1024
        assert result["height"] == 768


# ═════════════════════════════════════════════════════════════════════════════
# Tests — file_hash
# ═════════════════════════════════════════════════════════════════════════════

class TestFileHash:
    def test_consistent_hash(self, tmp_dataset: Path):
        path = tmp_dataset / "images" / "image_000.png"
        h1 = file_hash(path)
        h2 = file_hash(path)
        assert h1 == h2
        assert h1 is not None

    def test_different_files_different_hash(self, tmp_dataset: Path):
        h1 = file_hash(tmp_dataset / "images" / "image_000.png")
        h2 = file_hash(tmp_dataset / "images" / "image_001.png")
        assert h1 != h2

    def test_duplicate_files_same_hash(self, tmp_dataset: Path):
        h1 = file_hash(tmp_dataset / "images" / "image_000.png")
        h2 = file_hash(tmp_dataset / "images" / "image_000_duplicate.png")
        assert h1 == h2

    def test_missing_file_returns_none(self, tmp_path: Path):
        h = file_hash(tmp_path / "does_not_exist.png")
        assert h is None

    def test_sha256_algorithm(self, tmp_dataset: Path):
        path = tmp_dataset / "images" / "image_000.png"
        h = file_hash(path, algorithm="sha256")
        assert h is not None
        assert len(h) == 64  # SHA-256 produces 64 hex chars


# ═════════════════════════════════════════════════════════════════════════════
# Tests — read_csv_summary
# ═════════════════════════════════════════════════════════════════════════════

class TestReadCsvSummary:
    def test_reads_columns(self, tmp_dataset: Path):
        csv_path = tmp_dataset / "annotations.csv"
        result = read_csv_summary(csv_path)
        assert "image_id" in result["columns"]
        assert "class_name" in result["columns"]
        assert "x_min" in result["columns"]

    def test_correct_row_count(self, tmp_dataset: Path):
        csv_path = tmp_dataset / "annotations.csv"
        result = read_csv_summary(csv_path)
        assert result["row_count"] == 3

    def test_sample_rows_present(self, tmp_dataset: Path):
        csv_path = tmp_dataset / "annotations.csv"
        result = read_csv_summary(csv_path, max_rows=2)
        assert len(result["sample_rows"]) == 2
        assert result["sample_rows"][0]["class_name"] == "Cardiomegaly"

    def test_missing_file_returns_error(self, tmp_path: Path):
        result = read_csv_summary(tmp_path / "missing.csv")
        assert result["error"] is not None


# ═════════════════════════════════════════════════════════════════════════════
# Tests — read_json_summary
# ═════════════════════════════════════════════════════════════════════════════

class TestReadJsonSummary:
    def test_reads_coco_keys(self, tmp_dataset: Path):
        json_path = tmp_dataset / "annotations.json"
        result = read_json_summary(json_path)
        assert result["type"] == "dict"
        assert "images" in result["top_level_keys"]
        assert "annotations" in result["top_level_keys"]
        assert "categories" in result["top_level_keys"]

    def test_size_bytes_nonzero(self, tmp_dataset: Path):
        json_path = tmp_dataset / "annotations.json"
        result = read_json_summary(json_path)
        assert result["size_bytes"] > 0

    def test_missing_file_returns_error(self, tmp_path: Path):
        result = read_json_summary(tmp_path / "missing.json")
        assert result["error"] is not None


# ═════════════════════════════════════════════════════════════════════════════
# Tests — extension_counts
# ═════════════════════════════════════════════════════════════════════════════

class TestExtensionCounts:
    def test_counts_correctly(self, tmp_dataset: Path):
        paths = collect_image_paths(tmp_dataset)
        counts = extension_counts(paths)
        assert ".png" in counts
        assert counts[".png"] >= 4  # at least 4 png files in fixture

    def test_empty_list(self):
        counts = extension_counts([])
        assert counts == {}


# ═════════════════════════════════════════════════════════════════════════════
# Tests — Script-level graceful handling (absent datasets)
# ═════════════════════════════════════════════════════════════════════════════

class TestInspectScriptAbsentDatasets:
    """
    Test that inspect_datasets.py functions handle absent data without errors.
    We import the functions directly instead of subprocess, which is faster
    and gives cleaner error messages.
    """

    def test_vindr_absent(self, tmp_path: Path):
        from scripts.inspect_datasets import inspect_vindr
        result = inspect_vindr(tmp_path / "empty_vindr")
        assert result["present"] is False
        assert result["total_images"] == 0
        assert len(result["local_findings"]) == 22  # From paper reference
        assert "access_note" in result

    def test_fracatlas_absent(self, tmp_path: Path):
        from scripts.inspect_datasets import inspect_fracatlas
        result = inspect_fracatlas(tmp_path / "empty_fracatlas")
        assert result["present"] is False
        assert result["total_images"] == 0
        assert result["anatomical_regions"] == ["Hand", "Leg", "Hip", "Shoulder"]

    def test_vindr_present_with_synthetic_data(self, tmp_path: Path):
        """Test VinDr inspection with a minimal synthetic dataset structure."""
        from scripts.inspect_datasets import inspect_vindr

        # Create synthetic VinDr structure
        train_dir = tmp_path / "train"
        test_dir = tmp_path / "test"
        train_dir.mkdir()
        test_dir.mkdir()

        for i in range(5):
            img = Image.new("L", (512, 512), color=128)
            img.save(train_dir / f"train_{i:04d}.png")
        for i in range(2):
            img = Image.new("L", (512, 512), color=128)
            img.save(test_dir / f"test_{i:04d}.png")

        result = inspect_vindr(tmp_path)
        assert result["present"] is True
        assert result["total_images"] == 7
        assert result["split_counts"]["train"] == 5
        assert result["split_counts"]["test"] == 2

    def test_fracatlas_present_with_synthetic_data(self, tmp_path: Path):
        """Test FracAtlas inspection with synthetic dataset structure."""
        from scripts.inspect_datasets import inspect_fracatlas

        # Create synthetic FracAtlas structure
        images_dir = tmp_path / "images"
        fractured_dir = images_dir / "Fractured"
        non_frac_dir = images_dir / "Non_fractured"
        fractured_dir.mkdir(parents=True)
        non_frac_dir.mkdir(parents=True)

        for i in range(3):
            img = Image.new("RGB", (640, 480), color=(200, 200, 200))
            img.save(fractured_dir / f"frac_{i:03d}.jpg")
        for i in range(7):
            img = Image.new("RGB", (640, 480), color=(128, 128, 128))
            img.save(non_frac_dir / f"nonfrac_{i:03d}.jpg")

        result = inspect_fracatlas(tmp_path)
        assert result["present"] is True
        assert result["total_images"] == 10
        assert result["fracture_positive"] == 3
        assert result["fracture_negative"] == 7
