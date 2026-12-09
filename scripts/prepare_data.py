"""Prepare explicit local datasets into safe per-sample NPZ + JSONL manifests."""
from pathlib import Path
import argparse
import json
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pcmg.data.prepare import prepare_a_records, prepare_b_trials, prepare_wesad


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    wesad = sub.add_parser("wesad", help="Trusted official local WESAD S*/S*.pkl")
    wesad.add_argument("--input-dir", required=True)
    wesad.add_argument("--output-dir", required=True)
    wesad.add_argument("--subjects", nargs="+")
    wesad.add_argument("--trust-pickle", action="store_true", help="Explicitly trust official local pickle files; loading can execute code")
    trial = sub.add_parser("trials-b", help="Canonical EEG/fNIRS trial NPZ index; not a raw Figshare loader")
    trial.add_argument("--index", required=True)
    trial.add_argument("--output-dir", required=True)
    trial.add_argument("--eeg-mode", choices=["bandpower", "raw-antialias"], required=True)
    trial.add_argument("--folds", type=int, default=5)
    trial.add_argument("--seed", type=int, default=42)
    trial.add_argument("--skip-fnirs-filter", action="store_true", help="Inputs already filtered continuously at .01-.2 Hz")
    identity = sub.add_parser("records-a", help="Authorized explicit local record NPZs and 134/40 identity lists")
    identity.add_argument("--index", required=True)
    identity.add_argument("--identities", required=True)
    identity.add_argument("--output-dir", required=True)
    identity.add_argument("--cohort", choices=["pretrain", "downstream"], required=True)
    identity.add_argument("--allow-nonstandard-cohort", action="store_true")
    identity.add_argument("--skip-filter", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "wesad":
        path = prepare_wesad(args.input_dir, args.output_dir, subjects=args.subjects, trust_pickle=args.trust_pickle)
    elif args.command == "trials-b":
        path = prepare_b_trials(args.index, args.output_dir, eeg_mode=args.eeg_mode,
            folds=args.folds, seed=args.seed, fnirs_filter=not args.skip_fnirs_filter)
    else:
        path = prepare_a_records(args.index, args.identities, args.output_dir, args.cohort,
            allow_nonstandard_cohort=args.allow_nonstandard_cohort, apply_filter=not args.skip_filter)
    print(json.dumps({"manifest": str(path)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
