"""Command line interface: python -m pcmg.cli train/evaluate."""
from __future__ import annotations
import argparse
from pathlib import Path
import yaml


def main(argv=None):
    parser = argparse.ArgumentParser(description='PCMG training and evaluation')
    commands = parser.add_subparsers(dest='command', required=True)
    train = commands.add_parser('train', help='Fit normalization on train only and select checkpoints on validation')
    train.add_argument('--config', required=True)
    train.add_argument('--manifest', required=True)
    train.add_argument('--output', required=True)
    train.add_argument('--seed', type=int, default=42)
    train.add_argument('--fold', type=int)
    train.add_argument('--subjects', help='Comma-separated subjects; required for a per-subject configuration')
    train.add_argument('--device', default='auto')
    train.add_argument('--init-checkpoint', help='Transfer compatible backbone weights, allowing only head shape changes')
    train.add_argument('--resume', help='Continue the original run with matching manifest, fold, seed and config')
    train.add_argument('--num-classes', type=int)
    train.add_argument('--max-epochs', type=int, help='Explicit run-length override, useful for software checks')
    evaluate = commands.add_parser('evaluate', help='Export sample-level probabilities and independently computed metrics')
    evaluate.add_argument('--checkpoint', required=True)
    evaluate.add_argument('--manifest', required=True)
    evaluate.add_argument('--output', required=True)
    evaluate.add_argument('--split', choices=['train','val','test'], default='test')
    evaluate.add_argument('--fold', type=int)
    evaluate.add_argument('--subjects')
    evaluate.add_argument('--device', default='auto')
    evaluate.add_argument('--identity-eer', action='store_true', help='Explicit pooled classification-score OvR EER, not template verification')
    args = parser.parse_args(argv)
    from .engine import train_run, evaluate_run
    if args.command == 'train':
        with Path(args.config).open(encoding='utf-8') as f:
            config = yaml.safe_load(f)
        if not isinstance(config, dict):
            raise ValueError('Configuration must be a YAML mapping')
        result = train_run(config, args.manifest, args.output, seed=args.seed, fold=args.fold,
            subjects=args.subjects, device=args.device, init_checkpoint=args.init_checkpoint,
            resume=args.resume, num_classes=args.num_classes, max_epochs=args.max_epochs)
    else:
        result = evaluate_run(args.checkpoint, args.manifest, args.output, split=args.split, fold=args.fold,
                              subjects=args.subjects, device=args.device, identity_eer=args.identity_eer)
    print('balanced_accuracy=', result['balanced_accuracy'], 'macro_ovr_auc=', result['macro_ovr_auc'])


if __name__ == '__main__':
    main()
