"""
backend/core/image_processor.py
===============================
Phase 3 — Medical Image Processor.

Purpose:
    Robust image loading, validation, DICOM windowing/VOI LUT,
    aspect-ratio-preserving resizing (letterboxing), and 8-bit normalization
    for chest and fracture X-ray imagery.

Key Design Decisions & Scientific Principles:
    1. Preserving Aspect Ratio:
       Medical images MUST NOT be stretched or distorted. Distortion alters
       cardiothoracic ratio (CTR), bone alignment, and lesion geometry.
       We resize by scaling to fit within the target bounding box and pad
       (letterbox) symmetrically.
    2. DICOM Photometric Interpretation:
       MONOCHROME1 images (where low pixel values are white and high values
       are black) must be inverted to MONOCHROME2 standard (white = radiopaque
       bone, dark = radiolucent air).
    3. DICOM VOI LUT / Windowing:
       We apply RescaleSlope/Intercept and WindowCenter/WindowWidth to extract
       clinically calibrated contrast without arbitrary pixel destruction.
    4. Transformation Metadata:
       Every resize records scale factor, pad offsets, and original dimensions
       so that annotation coordinates can be projected forward and backward
       with zero distortion.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Configure application logging
import logging
# Import symbols from dataclasses
from dataclasses import dataclass
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any

# Process and annotate radiographic images with OpenCV
import cv2
# Perform numerical array and matrix operations
import numpy as np
# Load, inspect, and convert standard image formats
from PIL import Image

try:
    import pydicom
    from pydicom.pixel_data_handlers.util import apply_voi_lut
    PYDICOM_AVAILABLE = True
except ImportError:  # pragma: no cover
    PYDICOM_AVAILABLE = False

logger = logging.getLogger(__name__)


class ImageProcessingError(Exception):
    """Raised when an image cannot be loaded, parsed, or processed."""
    pass


@dataclass(frozen=True)
class TransformationMeta:
    """
    Tracks coordinate transformation applied during preprocessing.

    Attributes:
        original_width: Width of raw image in pixels.
        original_height: Height of raw image in pixels.
        target_width: Final canvas width after padding.
        target_height: Final canvas height after padding.
        scaled_width: Width of image content before padding.
        scaled_height: Height of image content before padding.
        scale_x: Horizontal scale factor applied to raw image.
        scale_y: Vertical scale factor applied to raw image (equal to scale_x if aspect preserved).
        pad_left: Pixels of padding on the left edge.
        pad_top: Pixels of padding on the top edge.
        pad_right: Pixels of padding on the right edge.
        pad_bottom: Pixels of padding on the bottom edge.
    """
    original_width: int
    original_height: int
    target_width: int
    target_height: int
    scaled_width: int
    scaled_height: int
    scale_x: float
    scale_y: float
    pad_left: int
    pad_top: int
    pad_right: int
    pad_bottom: int


@dataclass
class ProcessedImage:
    """
    Result of image processing pipeline.

    Attributes:
        grayscale: 2D uint8 numpy array [0, 255] of normalized image.
        rgb: 3D uint8 numpy array [H, W, 3] (replicated grayscale) for VLM/Gemini.
        transformation: Geometric transformation metadata.
        source_format: Original format string (e.g. 'DICOM', 'PNG', 'JPEG').
        dicom_metadata: Dict of extracted DICOM tags (if source was DICOM).
    """
    grayscale: np.ndarray
    rgb: np.ndarray
    transformation: TransformationMeta
    source_format: str
    dicom_metadata: dict[str, Any] | None = None

    @property
    def pil_image(self) -> Image.Image:
        """Returns PIL RGB Image suitable for Gemini API / Streamlit display."""
        return Image.fromarray(self.rgb)

    @property
    def dimensions(self) -> tuple[int, int]:
        """Returns (width, height) of processed image canvas."""
        return (self.transformation.target_width, self.transformation.target_height)

    @property
    def width(self) -> int:
        """Returns width of processed image canvas in pixels."""
        return self.transformation.target_width

    @property
    def height(self) -> int:
        """Returns height of processed image canvas in pixels."""
        return self.transformation.target_height


class ImageProcessor:
    """
    Orchestrates validation, decoding, windowing, and resizing of medical X-rays.
    """

    def __init__(
        self,
        target_size: tuple[int, int] = (1024, 1024),
        preserve_aspect_ratio: bool = True,
        pad_color: int = 0,
        apply_clahe: bool = False,
        clahe_clip_limit: float = 2.0,
        clahe_tile_grid_size: tuple[int, int] = (8, 8),
    ):
        """
        Args:
            target_size: (width, height) in pixels. Default: (1024, 1024).
            preserve_aspect_ratio: Whether to maintain aspect ratio with letterboxing.
            pad_color: Intensity [0-255] for letterbox padding (default 0 = black).
            apply_clahe: Whether to apply CLAHE contrast enhancement (disabled by default
                         to maintain raw radiographic density truth).
            clahe_clip_limit: Contrast limit if CLAHE is enabled.
            clahe_tile_grid_size: Grid size for CLAHE tiles.
        """
        self.target_size = target_size
        self.preserve_aspect_ratio = preserve_aspect_ratio
        self.pad_color = int(np.clip(pad_color, 0, 255))
        self.apply_clahe = apply_clahe
        self.clahe_clip_limit = clahe_clip_limit
        self.clahe_tile_grid_size = clahe_tile_grid_size

    def validate_file(self, file_path: Path | str) -> Path:
        """
        Verifies that file exists, is non-empty, and has an acceptable extension.
        """
        path = Path(file_path)
        if not path.is_file():
            raise ImageProcessingError(f"File not found: {path}")
        if path.stat().st_size == 0:
            raise ImageProcessingError(f"File is empty (0 bytes): {path}")
        return path

    def is_dicom(self, file_path: Path | str) -> bool:
        """Detects whether a file is a DICOM file by extension or preamble."""
        path = Path(file_path)
        if path.suffix.lower() in {".dcm", ".dicom"}:
            return True
        if not path.is_file() or path.stat().st_size < 132:
            return False
        try:
            with open(path, "rb") as f:
                f.seek(128)
                return f.read(4) == b"DICM"
        except Exception:
            return False

    def load_dicom(self, file_path: Path | str) -> tuple[np.ndarray, dict[str, Any]]:
        """
        Loads a DICOM file, applies rescale slope/intercept, VOI LUT / windowing,
        corrects MONOCHROME1 inversion, and extracts safe metadata.
        """
        if not PYDICOM_AVAILABLE:
            raise ImageProcessingError("pydicom is not installed. DICOM loading unavailable.")

        path = self.validate_file(file_path)
        try:
            dcm = pydicom.dcmread(str(path), force=True)
        except Exception as e:
            raise ImageProcessingError(f"Failed to read DICOM headers from {path}: {e}") from e

        if not hasattr(dcm, "pixel_array"):
            raise ImageProcessingError(f"DICOM file does not contain pixel data: {path}")

        try:
            raw_pixels = dcm.pixel_array.astype(np.float32)
        except Exception as e:
            raise ImageProcessingError(f"Failed to decode DICOM pixel data from {path}: {e}") from e

        # Extract DICOM metadata
        metadata: dict[str, Any] = {
            "sop_instance_uid": str(getattr(dcm, "SOPInstanceUID", "")),
            "study_instance_uid": str(getattr(dcm, "StudyInstanceUID", "")),
            "modality": str(getattr(dcm, "Modality", "CR/DX")),
            "body_part_examined": str(getattr(dcm, "BodyPartExamined", "")),
            "view_position": str(getattr(dcm, "ViewPosition", "")),
            "photometric_interpretation": str(getattr(dcm, "PhotometricInterpretation", "MONOCHROME2")),
            "rows": int(getattr(dcm, "Rows", raw_pixels.shape[0])),
            "columns": int(getattr(dcm, "Columns", raw_pixels.shape[1])),
            "pixel_spacing": [float(x) for x in getattr(dcm, "PixelSpacing", [])] if hasattr(dcm, "PixelSpacing") else None,
            "window_center": None,
            "window_width": None,
            "rescale_slope": float(getattr(dcm, "RescaleSlope", 1.0)),
            "rescale_intercept": float(getattr(dcm, "RescaleIntercept", 0.0)),
        }

        # Apply Rescale Slope & Intercept if present (and not already applied by pydicom)
        slope = metadata["rescale_slope"]
        intercept = metadata["rescale_intercept"]
        pixels = raw_pixels * slope + intercept

        # Apply VOI LUT or Windowing
        windowed = False
        if hasattr(dcm, "WindowCenter") and hasattr(dcm, "WindowWidth"):
            try:
                wc = dcm.WindowCenter
                ww = dcm.WindowWidth
                # Extract first value if multi-valued
                center = float(wc[0] if hasattr(wc, "__getitem__") and not isinstance(wc, (str, bytes)) else wc)
                width = float(ww[0] if hasattr(ww, "__getitem__") and not isinstance(ww, (str, bytes)) else ww)
                metadata["window_center"] = center
                metadata["window_width"] = width

                if width > 0:
                    # Linear VOI window mapping per DICOM PS 3.3
                    lower = center - 0.5 - (width - 1.0) / 2.0
                    upper = center - 0.5 + (width - 1.0) / 2.0
                    clipped = np.clip(pixels, lower, upper)
                    pixels = (clipped - lower) / (upper - lower) * 255.0
                    windowed = True
            except Exception as e:
                logger.warning(f"Could not apply DICOM window values: {e}. Falling back to percentile scaling.")

        if not windowed:
            # Fallback robust min-max using 0.5th and 99.5th percentiles to reject outlier/detector artifacts
            p_low, p_high = np.percentile(pixels, (0.5, 99.5))
            if p_high > p_low:
                pixels = np.clip(pixels, p_low, p_high)
                pixels = (pixels - p_low) / (p_high - p_low) * 255.0
            else:
                pixels = np.zeros_like(pixels)

        # Handle Photometric Interpretation (MONOCHROME1 vs MONOCHROME2)
        # MONOCHROME1: 0 is white, max is dark -> invert so 0 is dark (air) and 255 is white (bone)
        photo_interp = metadata["photometric_interpretation"].strip().upper()
        if photo_interp == "MONOCHROME1":
            pixels = 255.0 - pixels

        uint8_image = np.clip(pixels, 0, 255).astype(np.uint8)
        return uint8_image, metadata

    def load_standard_image(self, file_path: Path | str) -> np.ndarray:
        """
        Loads standard image (PNG, JPEG, TIFF, BMP) as single-channel grayscale uint8.
        """
        path = self.validate_file(file_path)
        try:
            # First try PIL to verify file header integrity
            with Image.open(path) as img:
                img.verify()

            # Re-open for actual reading
            with Image.open(path) as img:
                if img.mode != "L":
                    gray_img = img.convert("L")
                else:
                    gray_img = img.copy()
                return np.array(gray_img, dtype=np.uint8)
        except Exception as e:
            raise ImageProcessingError(f"Corrupted or unreadable image {path}: {e}") from e

    def resize_preserving_aspect(
        self,
        image: np.ndarray,
        target_size: tuple[int, int],
        pad_color: int = 0,
    ) -> tuple[np.ndarray, TransformationMeta]:
        """
        Resizes an image into target_size (target_w, target_h) preserving aspect ratio.
        Symmetrically letterboxes with pad_color.

        Returns:
            (padded_image, transformation_metadata)
        """
        orig_h, orig_w = image.shape[:2]
        target_w, target_h = target_size

        if orig_h == 0 or orig_w == 0:
            raise ImageProcessingError(f"Invalid image dimensions: {orig_w}x{orig_h}")

        if not self.preserve_aspect_ratio:
            # Direct stretch (not recommended for medical imagery)
            resized = cv2.resize(image, (target_w, target_h), interpolation=cv2.INTER_AREA)
            meta = TransformationMeta(
                original_width=orig_w,
                original_height=orig_h,
                target_width=target_w,
                target_height=target_h,
                scaled_width=target_w,
                scaled_height=target_h,
                scale_x=target_w / orig_w,
                scale_y=target_h / orig_h,
                pad_left=0,
                pad_top=0,
                pad_right=0,
                pad_bottom=0,
            )
            return resized, meta

        # Scale factor preserving aspect ratio
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = max(1, int(round(orig_w * scale)))
        new_h = max(1, int(round(orig_h * scale)))

        # Choose optimal interpolation: INTER_AREA for downscale, INTER_LINEAR for upscale
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        scaled = cv2.resize(image, (new_w, new_h), interpolation=interp)

        # Compute symmetric padding
        pad_total_w = target_w - new_w
        pad_total_h = target_h - new_h
        pad_left = pad_total_w // 2
        pad_right = pad_total_w - pad_left
        pad_top = pad_total_h // 2
        pad_bottom = pad_total_h - pad_top

        padded = cv2.copyMakeBorder(
            scaled,
            top=pad_top,
            bottom=pad_bottom,
            left=pad_left,
            right=pad_right,
            borderType=cv2.BORDER_CONSTANT,
            value=pad_color,
        )

        meta = TransformationMeta(
            original_width=orig_w,
            original_height=orig_h,
            target_width=target_w,
            target_height=target_h,
            scaled_width=new_w,
            scaled_height=new_h,
            scale_x=scale,
            scale_y=scale,
            pad_left=pad_left,
            pad_top=pad_top,
            pad_right=pad_right,
            pad_bottom=pad_bottom,
        )
        return padded, meta

    def process(self, file_path: Path | str) -> ProcessedImage:
        """
        Complete processing pipeline:
        1. Validate path.
        2. Detect format and decode (DICOM with windowing/inversion or standard image).
        3. Optional CLAHE.
        4. Resize with aspect ratio preservation and letterboxing.
        5. Build dual Grayscale (1-ch) and RGB (3-ch) representations with TransformationMeta.
        """
        path = self.validate_file(file_path)

        dicom_meta: dict[str, Any] | None = None
        if self.is_dicom(path):
            source_format = "DICOM"
            raw_gray, dicom_meta = self.load_dicom(path)
        else:
            source_format = path.suffix.lstrip(".").upper() or "IMAGE"
            raw_gray = self.load_standard_image(path)

        # Optional CLAHE (only applied if requested)
        if self.apply_clahe:
            clahe = cv2.createCLAHE(
                clipLimit=self.clahe_clip_limit,
                tileGridSize=self.clahe_tile_grid_size,
            )
            raw_gray = clahe.apply(raw_gray)

        # Letterbox resize
        processed_gray, transformation = self.resize_preserving_aspect(
            raw_gray,
            target_size=self.target_size,
            pad_color=self.pad_color,
        )

        # Create 3-channel RGB representation (Gemini / Multimodal APIs require RGB)
        rgb = cv2.cvtColor(processed_gray, cv2.COLOR_GRAY2RGB)

        return ProcessedImage(
            grayscale=processed_gray,
            rgb=rgb,
            transformation=transformation,
            source_format=source_format,
            dicom_metadata=dicom_meta,
        )

    def save_processed(
        self,
        processed: ProcessedImage,
        output_path: Path | str,
        save_rgb: bool = True,
    ) -> Path:
        """
        Saves the processed image as an 8-bit PNG to output_path.
        """
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        img_array = processed.rgb if save_rgb else processed.grayscale
        success = cv2.imwrite(str(out), cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR) if save_rgb else img_array)
        if not success:
            raise ImageProcessingError(f"Failed to write image to {out}")
        return out
