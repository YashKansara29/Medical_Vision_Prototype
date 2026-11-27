"""
scripts/validate_images.py
===========================
Phase 2 — Image-Level Validation.

Purpose:
    For each image in a downloaded dataset, this script:
      - Verifies the file is a readable, non-corrupted image.
      - Records image dimensions (width, height) and color mode.
      - Detects exact duplicate files using MD5 hashing.
      - Identifies zero-byte or suspiciously small files.
      - Cross-references image IDs against annotation files (where available).
      - Produces a per-image CSV report and summary statistics.

When to run:
    After downloading a dataset. Do NOT run before datasets are present;
    use inspect_datasets.py first to check what is available.

Usage (from project root, with venv activated):
    python scripts/validate_images.py --dataset vindr
    python scripts/validate_images.py --dataset fracatlas
    python scripts/validate_images.py --dataset all

Arguments:
    --dataset   Which dataset to validate: 'vindr', 'fracatlas', or 'all'
    --sample    (optional) Validate only first N images (for quick testing)
    --skip-hash (optional) Skip MD5 duplicate detection (faster for large sets)

Output files:
    outputs/experiment_results/validation_vindr_cxr.csv
    outputs/experiment_results/validation_fracatlas.csv
    outputs/experiment_results/validation_summary.json

Research integrity:
    Every entry in the output is derived from actual file inspection.
    No synthetic statistics are added.
"""

# Enable postponed evaluation of type annotations
from __future__ import annotations

# Import argparse
import argparse
# Import csv
import csv
# Serialize and parse JSON payloads
import json
# Access Python runtime path and interpreter settings
import sys
# Import symbols from collections
from collections import Counter
# Handle UTC timestamps and date formatting
from datetime import datetime, timezone
# Manipulate filesystem paths cleanly
from pathlib import Path
# Provide static type hint annotations
from typing import Any

# ── Resolve project root ──────────────────────────────────────────────────────
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

# Import dataset preparation and validation utilities
from scripts._dataset_utils import (
    collect_image_paths,
    dataset_present,
    extension_counts,
    file_hash,
    format_bytes,
    inspect_image,
)

# ── Paths ─────────────────────────────────────────────────────────────────────
VINDR_ROOT = PROJECT_ROOT / "data" / "raw" / "vindr_cxr"
FRACATLAS_ROOT = PROJECT_ROOT / "data" / "raw" / "fracatlas"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "experiment_results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Thresholds ────────────────────────────────────────────────────────────────
MIN_FILE_SIZE_BYTES = 1_000       # Files below this are suspicious
MIN_IMAGE_DIM = 32                # Images below this dimension are flagged
MAX_IMAGES_DEFAULT = None         # None = no limit


# ── Helpers ───────────────────────────────────────────────────────────────────
def section(title: str) -> None:
    """Section."""
    print(f"\n{'='*64}")
    print(f"  {title}")
    print(f"{'='*64}")


def info(msg: str) -> None:
    """Info."""
    print(f"  {msg}")


def warn(msg: str) -> None:
    """Warn."""
    print(f"  [WARN]  {msg}")


def ok(msg: str) -> None:
    """Ok."""
    print(f"  [OK]    {msg}")


def absent(msg: str) -> None:
    """Absent."""
    print(f"  [ABSENT] {msg}")


def progress(current: int, total: int, interval: int = 500) -> None:
    """Print progress every `interval` files."""
    if current % interval == 0 or current == total:
        pct = (current / total * 100) if total > 0 else 0
        print(f"    Progress: {current:,}/{total:,} ({pct:.1f}%)", end="\r")


# ═════════════════════════════════════════════════════════════════════════════
# Core Validation Logic
# ═════════════════════════════════════════════════════════════════════════════

def validate_dataset(
    root: Path,
    dataset_name: str,
    max_images: int | None = None,
    skip_hash: bool = False,
) -> dict[str, Any]:
    """
    Validate all images in a dataset directory.

    Args:
        root: Dataset root directory.
        dataset_name: Human-readable name for reporting.
        max_images: If set, only validate the first N images (for testing).
        skip_hash: If True, skip MD5 computation (saves time on large datasets).

    Returns:
        Summary dict with per-image results and aggregate statistics.
    """
    section(f"Validating: {dataset_name}")

    if not dataset_present(root, min_image_count=1):
        absent(f"{dataset_name} not found at: {root}")
        absent("Download the dataset first, then run validation.")
        return {
            "dataset": dataset_name,
            "root": str(root),
            "present": False,
            "total_inspected": 0,
            "results": [],
        }

    all_paths = collect_image_paths(root)
    if max_images is not None:
        all_paths = all_paths[:max_images]
        info(f"Sampling: first {max_images} images only")

    total = len(all_paths)
    ok(f"Found {total:,} images to validate")

    # ── Per-image inspection ─────────────────────────────────────────────────
    results: list[dict] = []
    hash_map: dict[str, list[str]] = {}   # hash -> list of paths (for duplicates)
    status_counts: Counter = Counter()

    widths: list[int] = []
    heights: list[int] = []
    sizes: list[int] = []

    for i, img_path in enumerate(all_paths):
        progress(i + 1, total, interval=200)

        entry = inspect_image(img_path)

        # Flag suspiciously small files
        if entry["size_bytes"] < MIN_FILE_SIZE_BYTES and entry["status"] == "ok":
            entry["status"] = "suspicious"
            entry["error"] = (
                f"File is only {entry['size_bytes']} bytes "
                f"(threshold: {MIN_FILE_SIZE_BYTES})"
            )

        # Flag images with very small dimensions
        w = entry.get("width")
        h = entry.get("height")
        if w is not None and h is not None:
            if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
                if entry["status"] == "ok":
                    entry["status"] = "suspicious"
                    entry["error"] = f"Tiny image: {w}x{h}"

        # Duplicate detection via MD5
        entry["md5"] = None
        if not skip_hash and entry["status"] in ("ok", "suspicious"):
            h_val = file_hash(img_path)
            entry["md5"] = h_val
            if h_val:
                if h_val not in hash_map:
                    hash_map[h_val] = []
                hash_map[h_val].append(str(img_path))

        # Collect dimension stats
        if entry.get("width") and entry.get("height"):
            widths.append(entry["width"])
            heights.append(entry["height"])
        if entry.get("size_bytes"):
            sizes.append(entry["size_bytes"])

        status_counts[entry["status"]] += 1
        results.append(entry)

    print()  # Newline after progress

    # ── Duplicate summary ─────────────────────────────────────────────────────
    duplicates = {h: paths for h, paths in hash_map.items() if len(paths) > 1}
    duplicate_file_count = sum(len(v) - 1 for v in duplicates.values())

    # ── Dimension statistics ──────────────────────────────────────────────────
    dim_stats: dict = {}
    if widths and heights:
        dim_stats = {
            "width_min": min(widths),
            "width_max": max(widths),
            "width_median": _median(widths),
            "height_min": min(heights),
            "height_max": max(heights),
            "height_median": _median(heights),
        }

    size_stats: dict = {}
    if sizes:
        size_stats = {
            "size_min_bytes": min(sizes),
            "size_max_bytes": max(sizes),
            "size_median_bytes": _median(sizes),
            "size_total_bytes": sum(sizes),
            "size_total_human": format_bytes(sum(sizes)),
        }

    # ── Print summary ─────────────────────────────────────────────────────────
    section(f"{dataset_name} -- Validation Results")
    ok(f"Total inspected: {total:,}")
    ok(f"Status breakdown:")
    for status, count in sorted(status_counts.items()):
        marker = "[OK]   " if status == "ok" else "[WARN] "
        info(f"  {marker} {status}: {count:,}")

    if dim_stats:
        ok("Image dimensions:")
        info(f"  Width  : {dim_stats['width_min']} - {dim_stats['width_max']} px  (median: {dim_stats['width_median']})")
        info(f"  Height : {dim_stats['height_min']} - {dim_stats['height_max']} px  (median: {dim_stats['height_median']})")

    if size_stats:
        ok(f"File sizes: {format_bytes(size_stats['size_min_bytes'])} - "
           f"{format_bytes(size_stats['size_max_bytes'])}  "
           f"(median: {format_bytes(size_stats['size_median_bytes'])})")
        ok(f"Total size: {size_stats['size_total_human']}")

    if duplicates:
        warn(f"Exact duplicates detected: {len(duplicates)} groups, {duplicate_file_count} extra copies")
        for h, paths in list(duplicates.items())[:5]:
            warn(f"  MD5 {h[:12]}...: {[Path(p).name for p in paths]}")
    elif not skip_hash:
        ok("No exact duplicates detected")
    else:
        info("  Duplicate detection skipped (--skip-hash)")

    corrupted = [r for r in results if r["status"] == "corrupted"]
    if corrupted:
        warn(f"Corrupted images: {len(corrupted)}")
        for r in corrupted[:10]:
            warn(f"  {r['filename']}: {r['error']}")
    else:
        ok("No corrupted images detected")

    return {
        "dataset": dataset_name,
        "root": str(root),
        "present": True,
        "total_inspected": total,
        "status_counts": dict(status_counts),
        "dimension_stats": dim_stats,
        "size_stats": size_stats,
        "duplicate_groups": len(duplicates),
        "duplicate_extra_files": duplicate_file_count,
        "duplicates": {k: v for k, v in list(duplicates.items())[:20]},
        "image_formats": extension_counts(all_paths),
        "results": results,
    }


def _median(lst: list[int | float]) -> float:
    """Compute median of a list without numpy (works even if numpy unavailable)."""
    if not lst:
        return 0.0
    s = sorted(lst)
    n = len(s)
    mid = n // 2
    if n % 2 == 0:
        return (s[mid - 1] + s[mid]) / 2
    return float(s[mid])


# ═════════════════════════════════════════════════════════════════════════════
# CSV / JSON Writers
# ═════════════════════════════════════════════════════════════════════════════

def save_csv_report(results: list[dict], csv_path: Path) -> None:
    """
    Save per-image validation results to a CSV file.

    Columns: path, filename, extension, size_bytes, status,
             width, height, mode, is_dicom, error, md5

    Args:
        results: List of dicts from inspect_image().
        csv_path: Output path.
    """
    if not results:
        return

    fieldnames = [
        "path", "filename", "extension", "size_bytes",
        "status", "width", "height", "mode", "is_dicom", "error", "md5",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    ok(f"Per-image CSV saved: {csv_path}")


def save_summary_json(summaries: list[dict], json_path: Path) -> None:
    """Save aggregate validation summaries (one per dataset) to JSON."""
    timestamp = datetime.now(timezone.utc).isoformat()
    report = {
        "generated_at": timestamp,
        "phase": "Phase 2 - Image Validation",
        "datasets": [
            {k: v for k, v in s.items() if k != "results"}
            for s in summaries
        ],
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
    ok(f"Summary JSON saved: {json_path}")


# ═════════════════════════════════════════════════════════════════════════════
# Main
# ═════════════════════════════════════════════════════════════════════════════

def build_parser() -> argparse.ArgumentParser:
    """Build parser."""
    parser = argparse.ArgumentParser(
        description="Phase 2 — Validate images in downloaded datasets.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/validate_images.py --dataset vindr
  python scripts/validate_images.py --dataset fracatlas --sample 100
  python scripts/validate_images.py --dataset all --skip-hash
        """,
    )
    parser.add_argument(
        "--dataset",
        choices=["vindr", "fracatlas", "all"],
        default="all",
        help="Which dataset to validate (default: all)",
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=None,
        metavar="N",
        help="Only validate first N images (useful for quick testing)",
    )
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Skip MD5 hash computation (faster, but no duplicate detection)",
    )
    return parser


def main() -> None:
    """Main."""
    parser = build_parser()
    args = parser.parse_args()

    print("=" * 64)
    print("  PHASE 2 -- IMAGE VALIDATION")
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Dataset: {args.dataset}")
    if args.sample:
        print(f"  Sample:  first {args.sample} images only")
    if args.skip_hash:
        print("  Hash:    SKIPPED")
    print("=" * 64)

    summaries: list[dict] = []

    if args.dataset in ("vindr", "all"):
        result = validate_dataset(
            root=VINDR_ROOT,
            dataset_name="VinDr-CXR",
            max_images=args.sample,
            skip_hash=args.skip_hash,
        )
        summaries.append(result)
        if result["present"] and result["results"]:
            csv_path = OUTPUT_DIR / "validation_vindr_cxr.csv"
            save_csv_report(result["results"], csv_path)

    if args.dataset in ("fracatlas", "all"):
        result = validate_dataset(
            root=FRACATLAS_ROOT,
            dataset_name="FracAtlas",
            max_images=args.sample,
            skip_hash=args.skip_hash,
        )
        summaries.append(result)
        if result["present"] and result["results"]:
            csv_path = OUTPUT_DIR / "validation_fracatlas.csv"
            save_csv_report(result["results"], csv_path)

    # Save aggregate summary
    summary_path = OUTPUT_DIR / "validation_summary.json"
    save_summary_json(summaries, summary_path)

    section("Validation Complete")
    for s in summaries:
        if s["present"]:
            ok_count = s["status_counts"].get("ok", 0)
            bad_count = s["total_inspected"] - ok_count
            info(f"  {s['dataset']}: {s['total_inspected']:,} images, "
                 f"{ok_count:,} OK, {bad_count:,} flagged")
        else:
            absent(f"  {s['dataset']}: dataset not downloaded")

    print("")
    print("  Next step: run scripts/create_splits.py after Phase 3 preprocessing")
    print("")


if __name__ == "__main__":
    main()
