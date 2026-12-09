"""Split raw groups/timelines before constructing overlapping training windows."""
from __future__ import annotations

from collections import defaultdict
import numpy as np

from .manifest import read_manifest


def _counts(n, ratios):
    ratios = np.asarray(ratios, dtype=float)
    if len(ratios) != 3 or np.any(ratios <= 0) or not np.isclose(ratios.sum(), 1):
        raise ValueError("Require three positive split ratios summing to one")
    if n < 3:
        raise ValueError("At least three complete trials per subject/class are required")
    out = np.floor(n * ratios).astype(int)
    out = np.maximum(out, 1)
    while out.sum() > n:
        candidates = np.where(out > 1)[0]
        out[candidates[np.argmax(out[candidates] - n * ratios[candidates])]] -= 1
    while out.sum() < n:
        out[np.argmax(n * ratios - out)] += 1
    return out.tolist()


def split_trial_groups(records, seed=42, fold=0, ratios=(.7, .1, .2)):
    """Stratify complete trials within each participant; augmentation happens later."""
    grouped = defaultdict(list)
    labels = {}
    for row in records:
        key = (str(row["subject"]), str(row.get("group", row.get("trialid"))))
        label = int(row["label"])
        if key in labels and labels[key] != label:
            raise ValueError("A trial group has conflicting labels")
        labels[key] = label
        grouped[key].append(row)
    strata = defaultdict(list)
    for key in sorted(grouped):
        strata[(key[0], labels[key])].append(key)
    rng = np.random.default_rng(int(seed) + int(fold) * 100003)
    result = []
    for stratum in sorted(strata):
        keys = strata[stratum]
        order = rng.permutation(len(keys))
        counts = _counts(len(keys), ratios)
        offset = 0
        for split, count in zip(["train", "val", "test"], counts):
            for index in order[offset:offset+count]:
                for original in grouped[keys[index]]:
                    row = dict(original)
                    row.update(split=split, fold=int(fold))
                    result.append(row)
            offset += count
    return result


def temporal_assignments(labels, sample_rate=100, ratios=(.7, .15, .15), buffer_seconds=15):
    """Per-label chronological splits; a total buffer gap is removed at each boundary.

    Invalid-label gaps inherit their nearest valid chronological assignment.
    Windows are accepted only within one resulting constant split segment.
    """
    labels = np.asarray(labels).reshape(-1)
    ratios = np.asarray(ratios, dtype=float)
    if len(ratios) != 3 or not np.isclose(ratios.sum(), 1) or np.any(ratios <= 0):
        raise ValueError("Invalid temporal split ratios")
    assignment = np.full(len(labels), -1, dtype=np.int8)
    for label in [1, 2, 3, 4]:
        indices = np.flatnonzero(labels == label)
        a, b = int(len(indices) * ratios[0]), int(len(indices) * ratios[:2].sum())
        assignment[indices[:a]], assignment[indices[a:b]], assignment[indices[b:]] = 0, 1, 2
    known = np.flatnonzero(assignment >= 0)
    if len(known) == 0:
        raise ValueError("No WESAD labels 1--4")
    positions = np.arange(len(labels))
    right = np.clip(np.searchsorted(known, positions), 0, len(known)-1)
    left = np.maximum(right - 1, 0)
    nearest = np.where(abs(known[right]-positions) < abs(known[left]-positions), right, left)
    assignment = assignment[known[nearest]]
    boundaries = np.flatnonzero(assignment[1:] != assignment[:-1]) + 1
    gap = int(round(buffer_seconds * sample_rate))
    if gap < 0:
        raise ValueError("buffer_seconds must be nonnegative")
    for boundary in boundaries:
        assignment[max(0, boundary-gap//2):min(len(labels), boundary+(gap-gap//2))] = -1
    return assignment


def constant_segments(assignment):
    assignment = np.asarray(assignment)
    if len(assignment) == 0:
        return []
    cuts = np.r_[0, np.flatnonzero(assignment[1:] != assignment[:-1]) + 1, len(assignment)]
    return [(int(a), int(b), int(assignment[a])) for a, b in zip(cuts[:-1], cuts[1:]) if assignment[a] >= 0]


def window_ranges(assignment, window_size, stride):
    """Yield half-open raw intervals; never cross split boundaries or buffers."""
    if window_size < 1 or stride < 1:
        raise ValueError("window_size and stride must be positive")
    for begin, end, split in constant_segments(assignment):
        for start in range(begin, end-window_size+1, stride):
            yield start, start+window_size, split


def validate_manifest(path, fold=None, allow_identity_group_split=False):
    rows = read_manifest(path)
    rows = [r for r in rows if fold is None or r["fold"] == fold]
    if not rows:
        raise ValueError("No rows for selected fold")
    groups = defaultdict(list)
    recordings = defaultdict(list)
    for row in rows:
        groups[(row["fold"], row["dataset"], row["subject"], row["group"])].append(row)
        recordings[(row["fold"], row["dataset"], row["subject"], row["recording"])].append(row)
    for key, group in groups.items():
        splits = {r["split"] for r in group}
        is_recording = key[1].upper() in {"C", "WESAD"}
        identity_allowed = allow_identity_group_split and key[1].upper() in {"A", "IDENTITY"}
        if len(splits) > 1 and not is_recording and not identity_allowed:
            raise ValueError(f"Trial/group leakage across splits: {key}")
        if len(splits) > 1 and key[1].upper() in {"A", "IDENTITY"} and not allow_identity_group_split:
            raise ValueError("Dataset A recording splits require explicit allow_identity_group_split=True")
    for key, group in recordings.items():
        split_names = {r["split"] for r in group}
        if len(split_names) < 2:
            continue
        if any("start" not in r for r in group):
            raise ValueError(f"Cannot rule out cross-split raw overlap without start/stop: {key}")
        intervals = sorted((float(r["start"]), float(r["stop"]), r["split"]) for r in group)
        # Keep the latest stop per split; overlap within a split is permitted.
        latest_stop = {}
        for start, stop, split in intervals:
            if any(end > start + 1e-9 for other, end in latest_stop.items() if other != split):
                raise ValueError(f"Raw recording intervals overlap across splits: {key}")
            latest_stop[split] = max(latest_stop.get(split, -1), stop)
    return {"samples": len(rows), "folds": sorted({r["fold"] for r in rows}),
        "splits": {s: sum(r["split"] == s for r in rows) for s in ["train", "val", "test"]}}
