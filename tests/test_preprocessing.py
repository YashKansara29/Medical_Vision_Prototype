"""
tests/test_preprocessing.py
===========================
Phase 3 — Preprocessing and Annotation Handling Unit Tests.

Covers:
- Image loading (PNG, JPEG, synthetic DICOM)
- Corrupted and invalid file handling
- Aspect-ratio-preserving letterbox resizing
- Forward and inverse coordinate transformations
- Annotation boundary clamping
- COCO and VoTT annotation parsing
- Dataset split reproducibility and official test split preservation
- Manifest generation and schema verification
"""

import csv
import json
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from PIL import Image

from backend.core.annotation_processor import (
    AnnotationProcessor,
    BoundingBox,
    SegmentationPolygon,
)
from backend.core.dataset_splitter import DatasetSplitter
from backend.core.image_processor import (
    ImageProcessingError,
    ImageProcessor,
    TransformationMeta,
)
from scripts.generate_manifest import REQUIRED_COLUMNS, generate_manifests


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def temp_dir():
    d = tempfile.mkdtemp(prefix="med_vision_test_")
    yield Path(d)
    shutil.rmtree(d, ignore_errors=True)


@pytest.fixture
def sample_png(temp_dir):
    p = temp_dir / "sample.png"
    arr = np.random.randint(0, 255, (200, 300), dtype=np.uint8)
    Image.fromarray(arr).save(p)
    return p


@pytest.fixture
def sample_color_jpg(temp_dir):
    p = temp_dir / "sample_color.jpg"
    arr = np.random.randint(0, 255, (150, 250, 3), dtype=np.uint8)
    Image.fromarray(arr).save(p)
    return p


# ── 1. Image Processor Tests ──────────────────────────────────────────────────

class TestImageProcessor:

    def test_load_standard_png(self, sample_png):
        processor = ImageProcessor(target_size=(512, 512))
        res = processor.process(sample_png)
        assert res.source_format == "PNG"
        assert res.grayscale.shape == (512, 512)
        assert res.rgb.shape == (512, 512, 3)
        assert res.transformation.original_width == 300
        assert res.transformation.original_height == 200

    def test_load_color_converts_to_grayscale(self, sample_color_jpg):
        processor = ImageProcessor(target_size=(512, 512))
        res = processor.process(sample_color_jpg)
        assert len(res.grayscale.shape) == 2
        assert res.transformation.original_width == 250
        assert res.transformation.original_height == 150

    def test_missing_file_raises_error(self, temp_dir):
        processor = ImageProcessor()
        with pytest.raises(ImageProcessingError, match="File not found"):
            processor.process(temp_dir / "non_existent.png")

    def test_empty_file_raises_error(self, temp_dir):
        p = temp_dir / "empty.png"
        p.touch()
        processor = ImageProcessor()
        with pytest.raises(ImageProcessingError, match="empty"):
            processor.process(p)

    def test_corrupted_image_raises_error(self, temp_dir):
        p = temp_dir / "corrupted.png"
        p.write_bytes(b"NOT_A_VALID_IMAGE_HEADER_GARBAGE_BYTES")
        processor = ImageProcessor()
        with pytest.raises(ImageProcessingError, match="Corrupted or unreadable"):
            processor.process(p)

    def test_letterbox_aspect_ratio_preservation(self):
        processor = ImageProcessor(target_size=(1000, 1000), preserve_aspect_ratio=True)
        # 400 wide x 200 high -> scale is 1000/400 = 2.5
        # Scaled: 1000 x 500. Pad top/bottom = 250 each.
        img = np.ones((200, 400), dtype=np.uint8) * 128
        padded, meta = processor.resize_preserving_aspect(img, (1000, 1000))

        assert padded.shape == (1000, 1000)
        assert meta.scaled_width == 1000
        assert meta.scaled_height == 500
        assert meta.pad_left == 0
        assert meta.pad_right == 0
        assert meta.pad_top == 250
        assert meta.pad_bottom == 250
        assert meta.scale_x == 2.5
        assert meta.scale_y == 2.5

    def test_stretch_when_aspect_ratio_disabled(self):
        processor = ImageProcessor(target_size=(800, 600), preserve_aspect_ratio=False)
        img = np.ones((200, 400), dtype=np.uint8)
        stretched, meta = processor.resize_preserving_aspect(img, (800, 600))
        assert stretched.shape == (600, 800)
        assert meta.scale_x == 2.0
        assert meta.scale_y == 3.0
        assert meta.pad_left == 0
        assert meta.pad_top == 0

    def test_dicom_synthetic_loading_and_monochrome1_inversion(self, temp_dir):
        import pydicom
        from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
        from pydicom.uid import ExplicitVRLittleEndian, SecondaryCaptureImageStorage

        dcm_path = temp_dir / "test.dcm"
        file_meta = FileMetaDataset()
        file_meta.MediaStorageSOPClassUID = SecondaryCaptureImageStorage
        file_meta.MediaStorageSOPInstanceUID = pydicom.uid.generate_uid()
        file_meta.TransferSyntaxUID = ExplicitVRLittleEndian

        ds = FileDataset(str(dcm_path), {}, file_meta=file_meta, preamble=b"\0" * 128)
        ds.Modality = "DX"
        ds.PhotometricInterpretation = "MONOCHROME1"
        ds.Rows = 100
        ds.Columns = 100
        ds.BitsAllocated = 16
        ds.BitsStored = 16
        ds.HighBit = 15
        ds.PixelRepresentation = 0
        ds.SamplesPerPixel = 1
        ds.RescaleSlope = 1.0
        ds.RescaleIntercept = 0.0
        ds.WindowCenter = 500
        ds.WindowWidth = 1000

        # Gradient pixel data
        raw_arr = np.linspace(0, 1000, 100 * 100, dtype=np.uint16).reshape((100, 100))
        ds.PixelData = raw_arr.tobytes()
        ds.save_as(str(dcm_path))

        processor = ImageProcessor(target_size=(256, 256))
        res = processor.process(dcm_path)

        assert res.source_format == "DICOM"
        assert res.dicom_metadata is not None
        assert res.dicom_metadata["photometric_interpretation"] == "MONOCHROME1"
        assert res.grayscale.shape == (256, 256)


# ── 2. Annotation Processor Tests ─────────────────────────────────────────────

class TestAnnotationProcessor:

    def test_bbox_properties(self):
        box = BoundingBox(xmin=10, ymin=20, xmax=50, ymax=80, label="Pneumonia")
        assert box.width == 40
        assert box.height == 60
        assert box.area == 2400
        assert box.center == (30.0, 50.0)
        assert box.is_valid is True
        assert box.to_coco() == [10, 20, 40, 60]
        assert box.to_pascal() == [10, 20, 50, 80]

    def test_forward_and_inverse_bbox_transformation(self):
        meta = TransformationMeta(
            original_width=500,
            original_height=1000,
            target_width=1000,
            target_height=1000,
            scaled_width=500,
            scaled_height=1000,
            scale_x=1.0,
            scale_y=1.0,
            pad_left=250,
            pad_top=0,
            pad_right=250,
            pad_bottom=0,
        )

        orig_box = BoundingBox(xmin=100, ymin=200, xmax=300, ymax=600, label="Lesion")
        transformed = AnnotationProcessor.transform_bbox(orig_box, meta)

        assert transformed.xmin == 100 * 1.0 + 250  # 350
        assert transformed.xmax == 300 * 1.0 + 250  # 550
        assert transformed.ymin == 200
        assert transformed.ymax == 600

        # Project back to original
        recovered = AnnotationProcessor.inverse_transform_bbox(transformed, meta)
        assert pytest.approx(recovered.xmin, abs=1e-3) == orig_box.xmin
        assert pytest.approx(recovered.ymin, abs=1e-3) == orig_box.ymin
        assert pytest.approx(recovered.xmax, abs=1e-3) == orig_box.xmax
        assert pytest.approx(recovered.ymax, abs=1e-3) == orig_box.ymax

    def test_bbox_clamping_to_boundaries(self):
        out_of_bounds = BoundingBox(xmin=-50, ymin=-20, xmax=1200, ymax=1100, label="Effusion")
        clamped = AnnotationProcessor.clamp_bbox(out_of_bounds, max_width=1000, max_height=1000)

        assert clamped.xmin == 0
        assert clamped.ymin == 0
        assert clamped.xmax == 1000
        assert clamped.ymax == 1000

    def test_polygon_to_mask_and_transformation(self):
        poly = SegmentationPolygon(
            points=[(10.0, 10.0), (50.0, 10.0), (50.0, 50.0), (10.0, 50.0)],
            label="Fracture",
        )
        mask = poly.to_mask(width=100, height=100)
        assert mask.shape == (100, 100)
        assert np.sum(mask) > 0  # Contains filled polygon pixels

        meta = TransformationMeta(
            original_width=100,
            original_height=100,
            target_width=200,
            target_height=200,
            scaled_width=200,
            scaled_height=200,
            scale_x=2.0,
            scale_y=2.0,
            pad_left=0,
            pad_top=0,
            pad_right=0,
            pad_bottom=0,
        )
        t_poly = AnnotationProcessor.transform_polygon(poly, meta)
        assert t_poly.points[0] == (20.0, 20.0)
        assert t_poly.points[2] == (100.0, 100.0)

    def test_parse_vindr_csv(self, temp_dir):
        csv_file = temp_dir / "annotations_train.csv"
        with open(csv_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["image_id", "class_name", "rad_id", "x_min", "y_min", "x_max", "y_max"])
            writer.writerow(["img_001", "Cardiomegaly", "R1", "100", "150", "400", "450"])
            writer.writerow(["img_001", "No finding", "R2", "0", "0", "0", "0"])
            writer.writerow(["img_002", "Atelectasis", "R1", "50", "60", "200", "250"])

        parsed = AnnotationProcessor.parse_vindr_csv(csv_file)
        assert "img_001" in parsed
        assert len(parsed["img_001"]) == 1  # "No finding" was filtered out
        assert parsed["img_001"][0].label == "Cardiomegaly"
        assert parsed["img_001"][0].rad_id == "R1"
        assert len(parsed["img_002"]) == 1

    def test_parse_coco_json(self, temp_dir):
        json_file = temp_dir / "coco.json"
        coco_data = {
            "images": [{"id": 1, "file_name": "fx_001.jpg", "width": 800, "height": 600}],
            "categories": [{"id": 10, "name": "bone_fracture"}],
            "annotations": [
                {
                    "id": 100,
                    "image_id": 1,
                    "category_id": 10,
                    "bbox": [50.0, 80.0, 120.0, 140.0],
                    "segmentation": [[50.0, 80.0, 170.0, 80.0, 170.0, 220.0, 50.0, 220.0]],
                }
            ],
        }
        json_file.write_text(json.dumps(coco_data), encoding="utf-8")

        bboxes, polys = AnnotationProcessor.parse_coco_json(json_file)
        assert "fx_001.jpg" in bboxes
        assert len(bboxes["fx_001.jpg"]) == 1
        b = bboxes["fx_001.jpg"][0]
        assert b.xmin == 50.0
        assert b.ymin == 80.0
        assert b.xmax == 170.0  # 50 + 120
        assert b.ymax == 220.0  # 80 + 140
        assert b.label == "bone_fracture"


# ── 3. Dataset Splitter Tests ─────────────────────────────────────────────────

class TestDatasetSplitter:

    def test_split_vindr_official_test_preserved(self):
        splitter = DatasetSplitter(random_seed=42)
        train_ids = [f"train_{i}" for i in range(100)]
        test_ids = [f"test_{i}" for i in range(20)]

        splits = splitter.split_vindr(train_ids, test_ids, val_ratio=0.20)

        # Every official test image is preserved as 'test'
        for tid in test_ids:
            assert splits[tid] == "test"

        train_count = sum(1 for v in splits.values() if v == "train")
        val_count = sum(1 for v in splits.values() if v == "val")

        assert train_count == 80
        assert val_count == 20

    def test_split_fracatlas_stratification(self):
        splitter = DatasetSplitter(random_seed=42)
        records = []
        for i in range(80):
            records.append({
                "image_id": f"img_{i}",
                "is_fracture": (i % 2 == 0),
                "anatomy": "Hand" if i < 40 else "Leg",
            })

        splits = splitter.split_fracatlas(records, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1)

        train_c = sum(1 for v in splits.values() if v == "train")
        val_c = sum(1 for v in splits.values() if v == "val")
        test_c = sum(1 for v in splits.values() if v == "test")

        assert train_c + val_c + test_c == 80
        assert abs(train_c - 64) <= 2
        assert abs(val_c - 8) <= 2
        assert abs(test_c - 8) <= 2

    def test_split_reproducibility_with_seed(self):
        splitter_a = DatasetSplitter(random_seed=42)
        splitter_b = DatasetSplitter(random_seed=42)

        sample_ids = [f"item_{i}" for i in range(50)]
        split_a = splitter_a.split_vindr(sample_ids, [], val_ratio=0.20)
        split_b = splitter_b.split_vindr(sample_ids, [], val_ratio=0.20)

        assert split_a == split_b


# ── 4. Manifest Generation Tests ──────────────────────────────────────────────

class TestManifestGeneration:

    def test_required_columns_present(self):
        assert "image_id" in REQUIRED_COLUMNS
        assert "domain" in REQUIRED_COLUMNS
        assert "image_path" in REQUIRED_COLUMNS
        assert "original_width" in REQUIRED_COLUMNS
        assert "processed_width" in REQUIRED_COLUMNS
        assert "labels" in REQUIRED_COLUMNS
        assert "annotation_references" in REQUIRED_COLUMNS
        assert "dataset_split" in REQUIRED_COLUMNS
        assert "processing_status" in REQUIRED_COLUMNS

    def test_generate_manifests_run(self):
        summary = generate_manifests(auto_sample_if_empty=True, sample_count=4)
        assert summary["total_chest"] >= 4
        assert summary["total_fracture"] >= 4
        assert summary["total_combined"] >= 8

        manifest_dir = Path("data/manifests")
        assert (manifest_dir / "manifest_chest.csv").is_file()
        assert (manifest_dir / "manifest_fracture.csv").is_file()
        assert (manifest_dir / "manifest_combined.csv").is_file()

        splits_dir = Path("data/splits")
        assert (splits_dir / "combined_train.csv").is_file()
        assert (splits_dir / "combined_val.csv").is_file()
        assert (splits_dir / "combined_test.csv").is_file()
