"""Safe per-sample NPZ loading, padded batches and train-only normalization."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import Dataset

REQUIRED = {"sample_id", "path", "label", "subject", "recording", "group", "split", "fold", "dataset"}
SPLITS = {"train", "val", "test"}


def read_manifest(path):
    path = Path(path).resolve()
    rows = []
    with path.open(encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            row.setdefault("fold", 0)
            missing = REQUIRED - row.keys()
            if missing:
                raise ValueError(f"Manifest line {line_no} missing fields: {sorted(missing)}")
            if row["split"] not in SPLITS:
                raise ValueError(f"Invalid split on line {line_no}: {row['split']}")
            if isinstance(row["label"], bool) or not isinstance(row["label"], int) or row["label"] < 0:
                raise ValueError("Labels must be nonnegative integers")
            if not isinstance(row["fold"], int) or row["fold"] < 0:
                raise ValueError("fold must be a nonnegative integer")
            for key in ["sample_id", "subject", "recording", "group", "dataset"]:
                if not isinstance(row[key], str) or not row[key]:
                    raise ValueError(f"{key} must be a nonempty string")
            relative = Path(row["path"])
            resolved = (path.parent / relative).resolve()
            if relative.is_absolute() or not resolved.is_relative_to(path.parent):
                raise ValueError("NPZ paths must be relative to and stay inside the manifest directory")
            if ("start" in row) != ("stop" in row):
                raise ValueError("start and stop must be supplied together")
            if "start" in row and not (0 <= float(row["start"]) < float(row["stop"])):
                raise ValueError("Require 0 <= start < stop, measured in original recording seconds")
            rows.append(row)
    if not rows:
        raise ValueError(f"Empty manifest: {path}")
    ids = [(r["fold"], r["sample_id"]) for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate sample_id within a fold")
    return rows


def load_normalizer(path):
    with Path(path).open(encoding="utf-8") as stream:
        state = json.load(stream)
    if state.get("version") != 1 or state.get("fit_split") != "train":
        raise ValueError("Unsupported normalizer or missing train-only provenance")
    return state


def save_normalizer(state, path):
    if state.get("fit_split") != "train":
        raise ValueError("Only train-fitted normalizers may be saved")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


class ManifestDataset(Dataset):
    def __init__(self, manifest_path, split=None, fold=None, subjects=None, normalizer=None):
        self.manifest_path = Path(manifest_path).resolve()
        if split is not None and split not in SPLITS:
            raise ValueError(f"Unknown split: {split}")
        subject_set = {str(s) for s in subjects} if subjects is not None else None
        self.records = [r for r in read_manifest(self.manifest_path)
            if (split is None or r["split"] == split)
            and (fold is None or r["fold"] == fold)
            and (subject_set is None or r["subject"] in subject_set)]
        if not self.records:
            raise ValueError("The requested manifest selection has no samples")
        self.normalizer = load_normalizer(normalizer) if isinstance(normalizer, (str, Path)) else normalizer
        if self.normalizer is not None and self.normalizer.get("fit_split") != "train":
            raise ValueError("Normalizer provenance must state fit_split='train'")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        row = self.records[index]
        inputs, masks, availability = {}, {}, {}
        with np.load(self.manifest_path.parent / row["path"], allow_pickle=False) as archive:
            for key in archive.files:
                if not key.startswith("x__"):
                    continue
                name = key[3:]
                x = archive[key]
                if x.ndim != 2 or x.shape[0] == 0 or x.shape[1] == 0 or x.dtype != np.float32:
                    raise ValueError(f"{row['sample_id']}/{key}: expected float32 [T,D]")
                mask_key = "mask__" + name
                mask = archive[mask_key] if mask_key in archive else np.ones(len(x), dtype=bool)
                if mask.dtype != np.bool_ or mask.shape != (len(x),):
                    raise ValueError(f"Invalid time mask for {name}")
                if not np.isfinite(x[mask]).all():
                    raise ValueError(f"Non-finite unmasked input: {row['sample_id']}/{name}")
                x = x.copy()
                if self.normalizer is not None:
                    stats = self.normalizer["modalities"].get(name)
                    if stats is None:
                        raise ValueError(f"No training normalization statistics for {name}")
                    mean, std = np.asarray(stats["mean"]), np.asarray(stats["std"])
                    if mean.shape != (x.shape[1],) or std.shape != mean.shape or np.any(std <= 0):
                        raise ValueError(f"Invalid normalizer dimensions for {name}")
                    x = ((x - mean) / std).astype(np.float32)
                x[~mask] = 0
                inputs[name], masks[name], availability[name] = x, mask.copy(), bool(mask.any())
        if not inputs:
            raise ValueError(f"No x__ modality arrays in {row['path']}")
        item = dict(row)
        item.update(inputs=inputs, masks=masks, availability=availability)
        return item


def infer_modality_dims(dataset):
    dims = {}
    for item in dataset:
        for name, x in item["inputs"].items():
            if name in dims and dims[name] != x.shape[1]:
                raise ValueError(f"Feature dimension changes for modality {name}")
            dims[name] = x.shape[1]
    return dict(sorted(dims.items()))


def fit_normalizer(train_dataset, output_path=None, eps=1e-6):
    if not isinstance(train_dataset, ManifestDataset):
        raise TypeError("fit_normalizer requires a ManifestDataset with split metadata")
    if any(r["split"] != "train" for r in train_dataset.records):
        raise ValueError("Refusing to fit normalization on validation/test samples")
    if len({r["fold"] for r in train_dataset.records}) != 1:
        raise ValueError("Fit one normalizer per evaluation fold; do not mix repeated folds")
    if train_dataset.normalizer is not None:
        raise ValueError("Fit the normalizer on an unnormalized training dataset")
    accum = {}
    for item in train_dataset:
        for name, x in item["inputs"].items():
            values = x[item["masks"][name]].astype(np.float64)
            if len(values) == 0:
                continue
            count, mean = len(values), values.mean(axis=0)
            m2 = ((values - mean) ** 2).sum(axis=0)
            if name not in accum:
                accum[name] = [count, mean, m2]
            else:
                old_count, old_mean, old_m2 = accum[name]
                if old_mean.shape != mean.shape:
                    raise ValueError(f"Feature dimension changes for {name}")
                total = old_count + count
                delta = mean - old_mean
                accum[name] = [total, old_mean + delta * count / total,
                    old_m2 + m2 + delta ** 2 * old_count * count / total]
    if not accum:
        raise ValueError("No valid training observations")
    state = {"version": 1, "fit_split": "train", "variance_ddof": 0,
        "fit_folds": sorted({r["fold"] for r in train_dataset.records}),
        "fit_sample_count": len(train_dataset), "modalities": {}}
    for name, (count, mean, m2) in sorted(accum.items()):
        std = np.maximum(np.sqrt(m2 / count), eps)
        state["modalities"][name] = {"mean": mean.tolist(), "std": std.tolist(), "count": count}
    if output_path is not None:
        save_normalizer(state, output_path)
    return state


def collate_batch(items):
    if not items:
        raise ValueError("Cannot collate an empty batch")
    names = sorted({n for item in items for n in item["inputs"]})
    inputs, masks, availability = {}, {}, {}
    for name in names:
        present = [item["inputs"][name] for item in items if name in item["inputs"]]
        dims = {x.shape[1] for x in present}
        if len(dims) != 1:
            raise ValueError(f"Feature dimension changes within batch for {name}")
        max_len, dim = max(len(x) for x in present), dims.pop()
        padded = torch.zeros((len(items), max_len, dim), dtype=torch.float32)
        valid = torch.zeros((len(items), max_len), dtype=torch.bool)
        for i, item in enumerate(items):
            if name not in item["inputs"]:
                continue
            x = torch.as_tensor(item["inputs"][name], dtype=torch.float32)
            mask = torch.as_tensor(item["masks"][name], dtype=torch.bool)
            padded[i, :len(x)] = x
            valid[i, :len(x)] = mask
        padded.masked_fill_(~valid.unsqueeze(-1), 0)
        inputs[name], masks[name], availability[name] = padded, valid, valid.any(dim=1)
    subjects = [item["subject"] for item in items]
    return {"inputs": inputs, "masks": masks, "availability": availability,
        "labels": torch.tensor([item["label"] for item in items], dtype=torch.long),
        "subjects": subjects, "subject_ids": subjects,
        "sample_ids": [item["sample_id"] for item in items],
        "metadata": [{k: v for k, v in item.items() if k not in {"inputs", "masks", "availability"}} for item in items]}
