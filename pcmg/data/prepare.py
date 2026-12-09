"""Dataset adapters for PCMG."""
from __future__ import annotations

from fractions import Fraction
import hashlib
import json
from pathlib import Path
import pickle
import re
import warnings

import numpy as np
from scipy import ndimage, signal

from .splits import constant_segments, split_trial_groups, temporal_assignments, validate_manifest


def _index(path):
    path = Path(path).resolve()
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError("The canonical input index is empty")
    for row in rows:
        if "path" not in row:
            raise ValueError("Each index row needs a local NPZ path")
        row["_path"] = str((path.parent / row["path"]).resolve())
    return rows


def _output(path):
    path = Path(path).resolve()
    path.mkdir(parents=True, exist_ok=True)
    if (path / "manifest.jsonl").exists():
        raise FileExistsError("Use a fresh output directory; manifest.jsonl already exists")
    return path


def _write_sample(output, row, inputs, masks=None):
    identifier = row["sample_id"]
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", identifier)[:100] + "_" + hashlib.sha256(identifier.encode()).hexdigest()[:10]
    path = output / "samples" / f"fold{row['fold']}" / (name + ".npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for modality, value in inputs.items():
        x = np.asarray(value, dtype=np.float32)
        if x.ndim != 2 or len(x) == 0:
            raise ValueError("Prepared modality arrays must have shape [T,D]")
        valid = np.isfinite(x).all(axis=1)
        if masks is not None and modality in masks:
            valid &= np.asarray(masks[modality], dtype=bool)
        x = x.copy(); x[~valid] = 0
        arrays["x__"+modality], arrays["mask__"+modality] = x, valid
    np.savez_compressed(path, **arrays)
    return dict(row, path=path.relative_to(output).as_posix())


def _finish(output, rows, info):
    if not rows:
        raise ValueError("No eligible samples were produced; check durations, splits and labels")
    manifest = output / "manifest.jsonl"
    manifest.write_text("".join(json.dumps(row, ensure_ascii=False)+"\n" for row in rows), encoding="utf-8")
    validation = validate_manifest(manifest, allow_identity_group_split=True)
    info.update(samples=len(rows), validation=validation)
    (output / "dataset_info.json").write_text(json.dumps(info, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    return manifest


def _matrix(x, name):
    x = np.asarray(x)
    if x.ndim == 1:
        x = x[:, None]
    if x.ndim != 2 or len(x) == 0 or not np.isfinite(x).all():
        raise ValueError(f"{name}: expected finite nonempty [T,D] signal")
    return x.astype(np.float64)


def resample_signal(x, source_rate, target_rate, target_length=None):
    """Polyphase resampling includes anti-alias filtering before decimation."""
    ratio = Fraction(str(target_rate)) / Fraction(str(source_rate))
    y = signal.resample_poly(x, ratio.numerator, ratio.denominator, axis=0)
    if target_length is not None:
        if len(y) < target_length:
            # Rounding differences are reconciled without inventing a signal.
            padded = np.zeros((target_length, y.shape[1]), dtype=y.dtype)
            valid = np.zeros(target_length, dtype=bool)
            padded[:len(y)], valid[:len(y)] = y, True
            return padded, valid
        y = y[:target_length]
    return y, np.ones(len(y), dtype=bool)


def bandpass(x, low, high, rate, order=3):
    if not 0 < low < high < rate / 2:
        raise ValueError("Bandpass cutoffs must lie below the source Nyquist frequency")
    sos = signal.butter(order, [low, high], btype="bandpass", fs=rate, output="sos")
    try:
        return signal.sosfiltfilt(sos, x, axis=0)
    except ValueError as error:
        raise ValueError("Signal too short for the requested zero-phase filter") from error


def _majority_vote(labels, sample_rate, seconds=3):
    size = max(1, int(round(seconds * sample_rate)))
    labels = np.where(np.isin(labels, [1, 2, 3, 4]), labels, 0)
    counts = np.stack([ndimage.uniform_filter1d((labels == k).astype(float), size=size, mode="nearest") for k in range(5)])
    return counts.argmax(axis=0)


def prepare_wesad(input_dir, output_dir, subjects=None, trust_pickle=False,
                  window_seconds=20, stride_seconds=5, buffer_seconds=15,
                  valid_ratio=.35, purity=.60, vote_seconds=3):
    """Read the explicit official local WESAD schema, never arbitrary remote pickle."""
    if not trust_pickle:
        raise ValueError("WESAD uses pickle: pass trust_pickle=True only for trusted official local files")
    warnings.warn("Loading pickle can execute code; use only trusted official WESAD local files.", RuntimeWarning)
    root, output = Path(input_dir).resolve(), _output(output_dir)
    requested = [str(s) if str(s).startswith("S") else "S"+str(s) for s in subjects] if subjects else None
    if requested:
        files = [root / subject / (subject + ".pkl") for subject in requested]
    else:
        files = sorted(root.glob("S*/S*.pkl"))
    if not files or any(not p.is_file() for p in files):
        raise FileNotFoundError("Expected official WESAD files under S*/S*.pkl")
    mapping = {"ecg": ("chest", "ECG", 700), "bvp": ("wrist", "BVP", 64),
        "eda": ("chest", "EDA", 700), "resp": ("chest", "Resp", 700),
        "acc": ("chest", "ACC", 700), "temp": ("chest", "Temp", 700),
        "emg": ("chest", "EMG", 700)}
    rate, rows = 100, []
    for file in files:
        with file.open("rb") as stream:
            raw = pickle.load(stream, encoding="latin1")
        if not isinstance(raw, dict) or "signal" not in raw or "label" not in raw:
            raise ValueError("Unrecognized WESAD schema; expected signal/chest, signal/wrist and label")
        subject = file.stem
        signals = {m: _matrix(raw["signal"][location][key], m) for m, (location, key, hz) in mapping.items()}
        if signals["acc"].shape[1] != 3:
            raise ValueError("Expected three chest ACC channels")
        labels_raw = np.asarray(raw["label"]).reshape(-1)
        if not np.issubdtype(labels_raw.dtype, np.number) or not np.isfinite(labels_raw).all() or np.any(labels_raw != np.floor(labels_raw)):
            raise ValueError("WESAD label codes must be finite integers; no fractional code truncation is allowed")
        duration = min(len(labels_raw)/700, *(len(signals[m])/hz for m, (_, _, hz) in mapping.items()))
        count = int(np.floor(duration * rate))
        label_indices = np.minimum((np.arange(count) * 700 / rate).astype(int), len(labels_raw)-1)
        labels = labels_raw[label_indices].astype(int)
        assignment = temporal_assignments(labels, sample_rate=rate, buffer_seconds=buffer_seconds)
        # Each resampling operation is confined to one split segment, so its
        # anti-alias filter cannot mix source samples from different splits.
        for begin, end, split_number in constant_segments(assignment):
            split = ["train", "val", "test"][split_number]
            length = end - begin
            if length < int(window_seconds * rate):
                continue
            segment_inputs, segment_masks = {}, {}
            for modality, (_, _, hz) in mapping.items():
                a, b = int(round(begin / rate * hz)), int(round(end / rate * hz))
                x, mask = resample_signal(signals[modality][a:b], hz, rate, length)
                segment_inputs[modality], segment_masks[modality] = x, mask
            segment_labels = labels[begin:end]
            smoothed = _majority_vote(segment_labels, rate, vote_seconds)
            window, stride = int(round(window_seconds * rate)), int(round(stride_seconds * rate))
            for local_start in range(0, length-window+1, stride):
                local_stop = local_start + window
                valid = np.isin(segment_labels[local_start:local_stop], [1, 2, 3, 4])
                if valid.mean() < valid_ratio:
                    continue
                voted = smoothed[local_start:local_stop]
                counts = np.bincount(voted[np.isin(voted, [1, 2, 3, 4])], minlength=5)[1:5]
                if counts.sum() == 0 or counts.max() / counts.sum() < purity:
                    continue
                start, stop = (begin+local_start)/rate, (begin+local_stop)/rate
                row = {"sample_id": f"C_{subject}_{begin+local_start:09d}", "label": int(counts.argmax()),
                    "subject": subject, "recording": subject, "group": subject,
                    "group_kind": "recording", "split": split, "fold": 0, "dataset": "C", "start": start, "stop": stop}
                rows.append(_write_sample(output, row,
                    {m: x[local_start:local_stop] for m, x in segment_inputs.items()},
                    {m: mask[local_start:local_stop] for m, mask in segment_masks.items()}))
    return _finish(output, rows, {"dataset": "C", "label_map": {"baseline": 0, "stress": 1, "amusement": 2, "meditation": 3},
        "official_label_codes": [1, 2, 3, 4], "modality_mapping": mapping,
        "output_rate_hz": rate, "window_seconds": window_seconds, "stride_seconds": stride_seconds,
        "valid_label_ratio": valid_ratio, "label_purity": purity, "vote_seconds": vote_seconds,
        "split_ratios": [.7, .15, .15], "boundary_gap_seconds_total": buffer_seconds,
        "choices": ["Explicit seven-modality mapping", "Split raw chronology per subject and label before windows", "Centered voting and anti-alias resampling confined to each split segment"]})


def prepare_b_trials(index_path, output_dir, eeg_mode="bandpower", folds=5, seed=42,
                     hrf_prior_seconds=5, fnirs_filter=True):
    """Canonical trial adapter, not an undocumented raw Figshare .mat loader.

    Canonical EEG starts at task onset and lasts >=10 s; fNIRS starts at the
    same onset and lasts >=15 s, with HbO/HbR conversion already performed.
    """
    if eeg_mode not in {"bandpower", "raw-antialias", "raw_antialias"}:
        raise ValueError("eeg_mode must be bandpower or raw-antialias")
    if folds < 1:
        raise ValueError("folds must be positive")
    if not np.isfinite(hrf_prior_seconds) or hrf_prior_seconds < 0:
        raise ValueError("hrf_prior_seconds must be finite and nonnegative")
    source, output, rows = _index(index_path), _output(output_dir), []
    identifiers, paths = set(), set()
    for record in source:
        for key in ["subject", "label", "trialid", "eeg_rate", "fnirs_rate"]:
            if key not in record:
                raise ValueError(f"Canonical B trial index missing {key}")
        record["subject"], record["group"] = str(record["subject"]), str(record["trialid"])
        if isinstance(record["label"], bool) or not isinstance(record["label"], int) or record["label"] < 0:
            raise ValueError("B labels must be nonnegative integers, not fractional values or booleans")
        if "recording" in record and "trial_start" not in record:
            raise ValueError("A continuous recording ID requires trial_start in original seconds")
        if "trial_start" in record and (not np.isfinite(float(record["trial_start"])) or float(record["trial_start"]) < 0):
            raise ValueError("trial_start must be finite and nonnegative")
        identity = (record["subject"], record["group"])
        if identity in identifiers:
            raise ValueError("trialid must uniquely identify one complete trial per subject")
        if record["_path"] in paths:
            raise ValueError("Use one canonical NPZ per complete trial; repeated input paths are ambiguous")
        identifiers.add(identity)
        paths.add(record["_path"])
    for fold in range(folds):
        for record in split_trial_groups(source, seed=seed, fold=fold):
            eeg_rate, fnirs_rate = float(record["eeg_rate"]), float(record["fnirs_rate"])
            if not np.isclose(eeg_rate, 250) or not np.isclose(fnirs_rate, 10):
                raise ValueError("This adapter expects canonical EEG 250 Hz and fNIRS 10 Hz")
            with np.load(record["_path"], allow_pickle=False) as archive:
                if "eeg" not in archive or "fnirs" not in archive:
                    raise ValueError("Canonical B NPZ requires eeg[T,C] and fnirs[T,F] concentration arrays")
                eeg, fnirs = _matrix(archive["eeg"], "eeg"), _matrix(archive["fnirs"], "fnirs")
            if len(eeg) < int(10 * eeg_rate) or len(fnirs) < int((10+hrf_prior_seconds) * fnirs_rate):
                raise ValueError("Canonical trials need 10 s EEG and 15 s onset-aligned fNIRS for the 5 s HRF prior")
            eeg = bandpass(eeg[:int(10*eeg_rate)], .5, 40, eeg_rate)
            if eeg_mode == "bandpower":
                powers = [np.abs(signal.hilbert(bandpass(eeg, low, high, eeg_rate), axis=0))**2 for low, high in [(8, 13), (13, 30)]]
                eeg = np.concatenate(powers, axis=1)
            eeg10, _ = resample_signal(eeg, eeg_rate, 10, 100)
            if eeg_mode == "bandpower":
                eeg10 = np.maximum(eeg10, 0)
            filtering_fnirs = fnirs_filter and not record.get("fnirs_filtered", False)
            if filtering_fnirs:
                fnirs = bandpass(fnirs, .01, .2, fnirs_rate)
            first = int(round(hrf_prior_seconds * fnirs_rate))
            fnirs10 = fnirs[first:first+100]
            eeg60, _ = resample_signal(eeg10, 10, 6, 60)
            fnirs60, _ = resample_signal(fnirs10, 10, 6, 60)
            starts = range(0, 31, 10) if record["split"] == "train" else [0]
            for frame_start in starts:
                frame_stop = frame_start+30 if record["split"] == "train" else 60
                raw_start = float(record.get("trial_start", 0))
                row = {"sample_id": f"B_{record['subject']}_{record['trialid']}_f{fold}_w{frame_start}",
                    "subject": record["subject"], "recording": str(record.get("recording", "trial:"+record["group"])),
                    "group": record["group"], "group_kind": "trial", "split": record["split"], "fold": fold,
                    "dataset": "B", "label": record["label"], "start": raw_start,
                    "stop": raw_start+max(10, len(fnirs)/fnirs_rate if filtering_fnirs else hrf_prior_seconds+10),
                    "window_start": raw_start+frame_start/6, "window_stop": raw_start+frame_stop/6,
                    "hrf_prior_seconds": hrf_prior_seconds, "fnirs_filter_applied": bool(filtering_fnirs),
                    "frame_rate_hz": 6, "eeg_mode": eeg_mode}
                rows.append(_write_sample(output, row, {"eeg": eeg60[frame_start:frame_stop], "fnirs": fnirs60[frame_start:frame_stop]}))
    return _finish(output, rows, {"dataset": "B", "adapter": "canonical onset-aligned trial NPZ, not raw Figshare schema",
        "eeg_mode": eeg_mode, "folds": folds, "seed": seed, "split_ratios": [.7, .1, .2],
        "fnirs_filter_requested": bool(fnirs_filter), "hrf_prior_seconds": hrf_prior_seconds,
        "eeg_bands_hz": [[8, 13], [13, 30]] if eeg_mode == "bandpower" else None,
        "choices": ["Bandpower mode resamples Hilbert power envelopes, not raw EEG", "Raw-antialias mode removes EEG content above the 5 Hz target Nyquist frequency", "5 s HRF crop is a preprocessing prior, not a learned residual", "Default fNIRS .01-.2 Hz filtering occurs within canonical trial; fnirs_filtered=true skips already continuous-filtered inputs", "No undocumented Gaussian HRF weighting is inferred", "Complete trials split before 30-frame training augmentation; val/test retain 60 frames"]})


def crop_pad(x, target_length):
    x = np.asarray(x, dtype=np.float32)
    if x.ndim != 2 or target_length < 1:
        raise ValueError("crop_pad expects [T,D] and positive target_length")
    output = np.zeros((target_length, x.shape[1]), dtype=np.float32)
    mask = np.zeros(target_length, dtype=bool)
    length = min(len(x), target_length)
    output[:length], mask[:length] = x[:length], np.isfinite(x[:length]).all(axis=1)
    output[~mask] = 0
    return output, mask


def prepare_a_records(index_path, identity_path, output_dir, cohort,
                      allow_nonstandard_cohort=False, apply_filter=True):
    """Import explicitly authorized local records; never guess a data provider/split."""
    if cohort not in {"pretrain", "downstream"}:
        raise ValueError("cohort must be pretrain or downstream")
    ids = json.loads(Path(identity_path).read_text(encoding="utf-8"))
    pretrain = [str(s) for s in ids["pretrain_subjects"]]
    downstream = [str(s) for s in ids["downstream_subjects"]]
    if len(set(pretrain)) != len(pretrain) or len(set(downstream)) != len(downstream) or set(pretrain) & set(downstream):
        raise ValueError("Explicit identity lists must be unique and disjoint")
    if not allow_nonstandard_cohort and (len(pretrain) != 134 or len(downstream) != 40):
        raise ValueError("The default cohort requires explicit 134/40 identity lists; use allow_nonstandard_cohort for declared subsets")
    selected = pretrain if cohort == "pretrain" else downstream
    if not selected:
        raise ValueError("Selected identity cohort is empty")
    class_map = {s: i for i, s in enumerate(selected)}
    records, output, rows = _index(index_path), _output(output_dir), []
    rates = {"ecg": 500, "ppg": 100, "acc": 100}
    filters = {"ecg": (.5, 45), "ppg": (.5, 8), "acc": (.5, 20)}
    for record in records:
        subject = str(record["subject"])
        if subject not in class_map:
            continue
        if record.get("split") not in {"train", "val", "test"} or "recording" not in record:
            raise ValueError("A index must explicitly provide recording and split; the adapter does not invent them")
        with np.load(record["_path"], allow_pickle=False) as archive:
            signals = {m: _matrix(archive[m], m) for m in rates}
        if signals["acc"].shape[1] != 3:
            raise ValueError("Expected three ACC channels")
        if signals["ecg"].shape[1] != 1 or signals["ppg"].shape[1] != 1:
            raise ValueError("A canonical ECG and PPG each require one feature column")
        duration = min(len(signals[m])/rates[m] for m in rates)
        start, stop = float(record.get("start", 0)), float(record.get("stop", duration))
        if not 0 <= start < stop <= duration+1e-9:
            raise ValueError("A start/stop must be valid seconds in the unpadded source recording")
        stop = min(stop, start+110)
        inputs, masks = {}, {}
        for modality, rate in rates.items():
            x = signals[modality][int(round(start*rate)):int(round(stop*rate))]
            if apply_filter:
                x = bandpass(x, *filters[modality], rate)
            inputs[modality], masks[modality] = crop_pad(x, 55000 if modality == "ecg" else 11000)
        row = {"sample_id": str(record.get("sample_id", f"A_{subject}_{record['recording']}_{record['split']}_{start:.6f}")),
            "subject": subject, "recording": str(record["recording"]), "group": str(record["recording"]),
            "group_kind": "recording", "split": record["split"], "fold": int(record.get("fold", 0)),
            "label": class_map[subject], "dataset": "A", "start": start, "stop": stop, "cohort": cohort}
        rows.append(_write_sample(output, row, inputs, masks))
    return _finish(output, rows, {"dataset": "A", "cohort": cohort, "class_map": class_map,
        "pretrain_subjects": pretrain, "downstream_subjects": downstream,
        "nonstandard_cohort_explicitly_allowed": allow_nonstandard_cohort,
        "source_access": "Authorized local data accessed through the Huawei Research Portal",
        "apply_filter": bool(apply_filter),
        "choices": ["Index split/start/stop is explicit; no undocumented pretraining split generated", "Filters applied within each selected split interval" if apply_filter else "Filtering explicitly skipped; inputs must already be appropriately conditioned", "Crop to 110 s and zero-pad with explicit masks", "Masking alone does not prove padding/length contains no identity cue"]})
