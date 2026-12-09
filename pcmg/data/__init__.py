"""Dataset preparation, leakage checks, padded loading and normalization."""
from .manifest import (ManifestDataset, collate_batch, fit_normalizer,
    infer_modality_dims, load_normalizer, save_normalizer, read_manifest)
from .splits import (split_trial_groups, temporal_assignments, constant_segments,
    window_ranges, validate_manifest)

__all__ = ["ManifestDataset", "collate_batch", "fit_normalizer", "infer_modality_dims",
    "load_normalizer", "save_normalizer", "read_manifest", "split_trial_groups",
    "temporal_assignments", "constant_segments", "window_ranges", "validate_manifest"]
