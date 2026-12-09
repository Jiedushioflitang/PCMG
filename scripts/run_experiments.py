"""Run explicitly separated seeds/folds/subjects; no dataset downloads."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import yaml


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', required=True)
    p.add_argument('--manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--seeds', default='42,43,44')
    p.add_argument('--folds', default='0')
    p.add_argument('--subjects', help='Comma-separated; per-subject configs expand into separate runs')
    p.add_argument('--device', default='auto')
    p.add_argument('--dry-run', action='store_true')
    args = p.parse_args()
    config = yaml.safe_load(Path(args.config).read_text(encoding='utf-8'))
    if config.get('data', {}).get('training_scope') == 'closed_set_adaptation':
        raise ValueError('Use scripts/run_identity.py for each seed so adaptation has its matching pretraining checkpoint')
    folds = [int(x) for x in args.folds.split(',')]
    seeds = [int(x) for x in args.seeds.split(',')]
    per_subject = config.get('data',{}).get('training_scope') == 'per_subject'
    if per_subject:
        if args.subjects:
            subjects = args.subjects.split(',')
        else:
            records = [json.loads(line) for line in Path(args.manifest).read_text(encoding='utf-8').splitlines() if line.strip()]
            subjects = sorted({str(r['subject']) for r in records})
        selections = subjects
    else:
        selections = [args.subjects]
    for subject in selections:
        for fold in folds:
            for seed in seeds:
                target = Path(args.output) / (subject or 'pooled') / f'fold-{fold}' / f'seed-{seed}'
                command = [sys.executable, '-m', 'pcmg.cli', 'train', '--config', args.config,
                           '--manifest', args.manifest, '--output', str(target), '--seed', str(seed),
                           '--fold', str(fold), '--device', args.device]
                if subject:
                    command.extend(['--subjects', subject])
                print('RUN', command, flush=True)
                if not args.dry_run:
                    subprocess.run(command, check=True)


if __name__ == '__main__':
    main()
