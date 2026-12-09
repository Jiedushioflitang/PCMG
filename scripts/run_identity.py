"""Explicit pretraining then closed-set adaptation with separate manifests."""
import argparse
from pathlib import Path
import subprocess
import sys


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pretrain-manifest', required=True)
    p.add_argument('--adapt-manifest', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--pretrain-config', default='configs/identity_pretrain.yaml')
    p.add_argument('--adapt-config', default='configs/identity.yaml')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--device', default='auto')
    args = p.parse_args()
    # The 134/40 identity cohorts must be supplied explicitly.
    import json
    identities = []
    for path in [args.pretrain_manifest,args.adapt_manifest]:
        rows = [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]
        identities.append({str(r['subject']) for r in rows})
    if identities[0] & identities[1]:
        raise ValueError('Pretraining and downstream identities must be disjoint')
    pretrain, adapt = Path(args.output)/'pretrain', Path(args.output)/'adapt'
    common = ['--seed',str(args.seed),'--device',args.device]
    subprocess.run([sys.executable,'-m','pcmg.cli','train','--config',args.pretrain_config,
        '--manifest',args.pretrain_manifest,'--output',str(pretrain),*common], check=True)
    subprocess.run([sys.executable,'-m','pcmg.cli','train','--config',args.adapt_config,
        '--manifest',args.adapt_manifest,'--output',str(adapt),'--init-checkpoint',str(pretrain/'best.pt'),*common], check=True)


if __name__ == '__main__':
    main()
