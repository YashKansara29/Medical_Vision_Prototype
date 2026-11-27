"""
backend/core/dataset_splitter.py
================================
Phase 3 — Deterministic Dataset Splitting.

Purpose:
    Generates reproducible train/validation/test splits for VinDr-CXR and FracAtlas.

Scientific Protocols & Leakage Prevention:
    1. VinDr-CXR Official Split Preservation:
       VinDr-CXR defines an official 3,000-image test set. This test set is
       SACROSANCT: it is never used for prompt optimization, threshold selection,
       or engineering decisions. The official training set is deterministically
       partitioned into 80% train / 20% validation using a fixed random seed.
    2. FracAtlas Stratified Splitting:
       FracAtlas does not have official splits. We perform a deterministic
       stratified split (80% train, 10% val, 10% test) stratified by the composite
       key: `fracture_status + '_' + anatomical_region`.
    3. Patient-Level Leakage Caveat:
       FracAtlas does NOT supply patient IDs. As a consequence, images of the same
       subject taken at different angles or follow-ups cannot be guaranteed to
       reside in the same split. This research limitation is explicitly logged
       and reported in academic evaluations.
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

# Perform numerical array and matrix operations
import numpy as np
# Build tabular data frames for metrics and manifests
import pandas as pd
# Import symbols from sklearn.model_selection
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

DEFAULT_RANDOM_SEED = 42


@dataclass(frozen=True)
class SplitResult:
    """
    Summary of split allocation.
    """
    dataset_name: str
    total_samples: int
    train_count: int
    val_count: int
    test_count: int
    seed: int
    notes: str


class DatasetSplitter:
    """
    Orchestrates deterministic split assignment.
    """

    def __init__(self, random_seed: int = DEFAULT_RANDOM_SEED):
        """Initialize the instance."""
        self.random_seed = random_seed

    def split_vindr(
        self,
        train_image_ids: list[str],
        test_image_ids: list[str],
        val_ratio: float = 0.20,
    ) -> dict[str, str]:
        """
        Assigns splits for VinDr-CXR.
        - test_image_ids: ALWAYS assigned split='test'.
        - train_image_ids: Deterministically partitioned into 'train' and 'val'.

        Returns:
            Dict mapping image_id -> split ('train', 'val', 'test')
        """
        splits: dict[str, str] = {}

        # 1. Preserve official test split
        for img_id in test_image_ids:
            splits[img_id] = "test"

        # 2. Partition training images
        sorted_train = sorted(set(train_image_ids))
        if not sorted_train:
            return splits

        if val_ratio <= 0.0:
            for img_id in sorted_train:
                splits[img_id] = "train"
            return splits

        train_subset, val_subset = train_test_split(
            sorted_train,
            test_size=val_ratio,
            random_state=self.random_seed,
            shuffle=True,
        )

        for img_id in train_subset:
            splits[img_id] = "train"
        for img_id in val_subset:
            splits[img_id] = "val"

        return splits

    def split_fracatlas(
        self,
        sample_records: list[dict[str, Any]],
        train_ratio: float = 0.80,
        val_ratio: float = 0.10,
        test_ratio: float = 0.10,
    ) -> dict[str, str]:
        """
        Performs deterministic stratified split on FracAtlas records.

        Each record must contain at least:
            - 'image_id' or 'file_name'
            - 'is_fracture' (bool or int)
            - 'anatomy' (str, e.g. 'Hand', 'Leg', 'Hip', 'Shoulder')

        Returns:
            Dict mapping identifier -> split ('train', 'val', 'test')
        """
        if not sample_records:
            return {}

        df = pd.DataFrame(sample_records)
        id_col = "image_id" if "image_id" in df.columns else "file_name"

        # Construct stratification key
        fracture_key = df.get("is_fracture", False).astype(str)
        anatomy_key = df.get("anatomy", "unknown").astype(str).str.lower()
        strat_key = fracture_key + "_" + anatomy_key

        # If any stratum has fewer than 2 items, fallback to stratifying only by fracture_status
        value_counts = strat_key.value_counts()
        if (value_counts < 2).any():
            strat_key = fracture_key

        # Step 1: Split into train and temp (val + test)
        temp_ratio = val_ratio + test_ratio
        try:
            train_df, temp_df = train_test_split(
                df,
                test_size=temp_ratio,
                random_state=self.random_seed,
                stratify=strat_key,
                shuffle=True,
            )
        except ValueError:
            # Fallback to non-stratified deterministic split if extreme class imbalance prevents stratification
            train_df, temp_df = train_test_split(
                df,
                test_size=temp_ratio,
                random_state=self.random_seed,
                shuffle=True,
            )

        # Step 2: Split temp into val and test (proportional)
        if len(temp_df) == 0:
            val_df = temp_df
            test_df = temp_df
        elif len(temp_df) == 1:
            val_df = temp_df
            test_df = temp_df.iloc[0:0]
        else:
            relative_test_ratio = test_ratio / temp_ratio
            temp_strat = strat_key.loc[temp_df.index]
            try:
                val_df, test_df = train_test_split(
                    temp_df,
                    test_size=relative_test_ratio,
                    random_state=self.random_seed,
                    stratify=temp_strat if (temp_strat.value_counts() >= 2).all() else None,
                    shuffle=True,
                )
            except ValueError:
                val_df, test_df = train_test_split(
                    temp_df,
                    test_size=relative_test_ratio,
                    random_state=self.random_seed,
                    shuffle=True,
                )

        splits: dict[str, str] = {}
        for item in train_df[id_col]:
            splits[str(item)] = "train"
        for item in val_df[id_col]:
            splits[str(item)] = "val"
        for item in test_df[id_col]:
            splits[str(item)] = "test"

        return splits
