"""Training/evaluation with explicit fold identity and prediction provenance."""
from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import hashlib
import json
import os
import platform
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from .data import ManifestDataset, collate_batch, fit_normalizer, infer_modality_dims, validate_manifest
from .losses import supervised_contrastive
from .metrics import classification_metrics
from .models import PCMG
from .utils import digest_file, restore_rng, rng_state, seed_everything, write_json


def choose_device(name: str) -> torch.device:
    if name == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    if name.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; install an appropriate PyTorch build or use --device cpu')
    return torch.device(name)


def load_checkpoint(path: str | Path, device='cpu') -> dict:
    # Only load checkpoints produced by this code (and obtained from a trusted source).
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get('format_version') != 1:
        raise ValueError('Unsupported checkpoint; expected a PCMG format_version=1 checkpoint')
    return checkpoint


def _save_checkpoint(checkpoint: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + '.tmp')
    torch.save(checkpoint, temporary)
    os.replace(temporary, path)


def _ids_fingerprint(records: list[dict]) -> str:
    payload = '\n'.join(sorted(str(r['sample_id']) for r in records))
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _data_fingerprint(manifest: Path, datasets: dict) -> dict:
    paths = sorted({str(r['path']) for ds in datasets.values() for r in ds.records})
    files = {name: digest_file(manifest.parent / name) for name in paths}
    payload = json.dumps(files, sort_keys=True, separators=(',', ':'))
    return {'sha256': hashlib.sha256(payload.encode('utf-8')).hexdigest(), 'files': files}


def _experiment_fingerprint(config: dict) -> str:
    settings = deepcopy(config)
    for key in ['fold', 'subjects']:
        settings.get('data', {}).pop(key, None)
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(',', ':')).encode('utf-8')).hexdigest()


def _select_datasets(manifest, fold, subjects, normalizer=None):
    return {split: ManifestDataset(manifest, split=split, fold=fold, subjects=subjects, normalizer=normalizer)
            for split in ['train', 'val', 'test']}


def _move(batch, device):
    return ({k: v.to(device) for k, v in batch['inputs'].items()},
            {k: v.to(device) for k, v in batch['masks'].items()},
            {k: v.to(device) for k, v in batch['availability'].items()},
            batch['labels'].to(device))


def _drop_modalities(availability: dict, probability: float) -> dict:
    if not 0 <= probability < 1:
        raise ValueError('modality_dropout must be in [0,1)')
    if probability == 0:
        return availability
    names = list(availability)
    present = torch.stack([availability[n] for n in names], dim=1).bool()
    keep = present & (torch.rand(present.shape, device=present.device) >= probability)
    lost = ~keep.any(1)
    if lost.any():
        keep[lost, present[lost].int().argmax(1)] = True
    return {name: keep[:, i] for i, name in enumerate(names)}


@torch.no_grad()
def predict(model, dataset, *, device, batch_size=32, num_workers=0) -> dict:
    if len(dataset) == 0:
        raise ValueError('Cannot evaluate an empty split')
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers,
                        collate_fn=collate_batch, pin_memory=device.type == 'cuda')
    labels, scores, ids, subjects, metadata = [], [], [], [], []
    loss_sum, n = 0.0, 0
    for batch in loader:
        inputs, masks, availability, y = _move(batch, device)
        out = model(inputs, masks=masks, availability=availability)
        logits = out['logits']
        if not torch.isfinite(logits).all():
            raise FloatingPointError('Non-finite predictions; inspect inputs and checkpoint')
        loss_sum += float(F.cross_entropy(logits, y, reduction='sum').item())
        n += len(y)
        labels.append(y.cpu().numpy())
        scores.append(logits.softmax(-1).cpu().numpy())
        ids.extend(batch['sample_ids'])
        subjects.extend(batch['subjects'])
        metadata.extend(batch.get('metadata', [{} for _ in range(len(y))]))
    return {'labels': np.concatenate(labels), 'probabilities': np.concatenate(scores),
            'sample_ids': ids, 'subject_ids': subjects, 'metadata': metadata,
            'cross_entropy': loss_sum / n}


def _write_predictions(result, output: Path, provenance: dict, *, identity_eer=False):
    output.mkdir(parents=True, exist_ok=True)
    metrics = classification_metrics(result['labels'], result['probabilities'], identity_eer=identity_eer)
    metrics['cross_entropy'] = result['cross_entropy']
    metrics['provenance'] = provenance
    write_json(output / 'metrics.json', metrics)
    per_subject = {}
    subject_array = np.asarray(result['subject_ids'])
    for subject in sorted(set(result['subject_ids'])):
        indices = subject_array == subject
        per_subject[subject] = classification_metrics(result['labels'][indices], result['probabilities'][indices])
    write_json(output / 'per_subject_metrics.json', {'provenance': provenance, 'subjects': per_subject,
        'note': 'Single-identity subsets do not define a full closed-set macro classification evaluation; undefined metrics remain null.'})
    np.savez_compressed(output / 'predictions.npz', labels=result['labels'], probabilities=result['probabilities'],
                        sample_ids=np.asarray(result['sample_ids'], dtype=str), subject_ids=np.asarray(result['subject_ids'], dtype=str))
    with (output / 'predictions.jsonl').open('w', encoding='utf-8') as stream:
        for i, sample_id in enumerate(result['sample_ids']):
            row = {**provenance, **result['metadata'][i], 'sample_id': sample_id,
                   'subject': result['subject_ids'][i], 'label': int(result['labels'][i]),
                   'prediction': int(result['probabilities'][i].argmax()),
                   'probabilities': result['probabilities'][i].tolist()}
            # Provenance must not be overridden by stale metadata from another fold.
            row.update(provenance)
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
    return metrics


def train_run(config: dict, manifest: str | Path, output: str | Path, *, seed=42, fold=None,
              subjects=None, device='auto', init_checkpoint=None, resume=None,
              num_classes=None, max_epochs=None) -> dict:
    config = deepcopy(config)
    training = config.setdefault('training', {})
    data_cfg = config.setdefault('data', {})
    fold = int(data_cfg.get('fold', 0) if fold is None else fold)
    subjects = subjects if subjects is not None else data_cfg.get('subjects')
    if isinstance(subjects, str):
        subjects = [s.strip() for s in subjects.split(',') if s.strip()]
    if init_checkpoint and resume:
        raise ValueError('Use --init-checkpoint for transfer OR --resume for continuation, not both')
    if data_cfg.get('training_scope') == 'closed_set_adaptation' and not (init_checkpoint or resume):
        raise ValueError('Closed-set adaptation requires a pretraining checkpoint; use scripts/run_identity.py')
    manifest, output = Path(manifest).resolve(), Path(output).resolve()
    if (output / 'run_metadata.json').exists() and not resume:
        raise FileExistsError(f'Run directory already exists: {output}; use a new directory or --resume')
    if resume and Path(resume).resolve().parent != output:
        raise ValueError('Resume must use a checkpoint in the original run directory; use --init-checkpoint for a new run')
    if resume and Path(resume).name != 'last.pt':
        raise ValueError('Resume requires last.pt; use --init-checkpoint to branch from an older/best checkpoint')
    device = choose_device(device)
    seed_everything(seed, bool(training.get('deterministic', False)))
    torch.set_num_threads(int(training.get('cpu_threads', 4)))
    validate_manifest(manifest, fold=fold, allow_identity_group_split=bool(data_cfg.get('allow_group_split', False)))
    datasets = _select_datasets(manifest, fold, subjects)
    if any(len(datasets[s]) == 0 for s in ['train', 'val', 'test']):
        raise ValueError('The selected fold/subjects must contain nonempty train, val and test splits')
    train_subjects = sorted({str(r['subject']) for r in datasets['train'].records})
    selected_subjects = sorted({str(r['subject']) for ds in datasets.values() for r in ds.records})
    if data_cfg.get('training_scope') == 'per_subject' and len(train_subjects) != 1:
        raise ValueError('This configuration trains one model per subject; select exactly one with --subjects S1')
    # Exact identifiers supplement the interval/group validation performed above.
    id_sets = {s: {str(r['sample_id']) for r in ds.records} for s, ds in datasets.items()}
    if any(id_sets[a] & id_sets[b] for a,b in [('train','val'),('train','test'),('val','test')]):
        raise ValueError('Sample identifiers overlap across splits')
    output.mkdir(parents=True, exist_ok=True)
    manifest_sha = digest_file(manifest)
    fingerprints = {s: _ids_fingerprint(ds.records) for s, ds in datasets.items()}
    data_fingerprint = _data_fingerprint(manifest, datasets)
    restored = load_checkpoint(resume) if resume else None
    if restored:
        history_file = output / 'train_history.jsonl'
        if not history_file.exists():
            raise ValueError('Resume requires the original training history')
        history_rows = [json.loads(s) for s in history_file.read_text(encoding='utf-8').splitlines() if s.strip()]
        if not history_rows or int(history_rows[-1]['epoch']) != int(restored['epoch']):
            raise ValueError('Training history and last.pt disagree; preserve the run and reconcile the interrupted write before resuming')
        previous = restored['run_metadata']
        if previous['manifest_sha256'] != manifest_sha or previous['fold'] != fold or previous['split_fingerprints'] != fingerprints:
            raise ValueError('Resume requires the same manifest, fold and selected samples')
        if previous['data_sha256'] != data_fingerprint['sha256']:
            raise ValueError('Input NPZ contents changed since training; resume requires the original data')
        if previous['seed'] != seed:
            raise ValueError('Resume requires the original seed')
        normalizer = restored['normalizer']
    else:
        normalizer = fit_normalizer(datasets['train'], output / 'normalizer.json') if data_cfg.get('normalize', True) else None
    if normalizer is not None:
        write_json(output / 'normalizer.json', normalizer)
    datasets = _select_datasets(manifest, fold, subjects, normalizer)
    model_cfg = deepcopy(config.setdefault('model', {}))
    dims = model_cfg.get('modality_dims') or infer_modality_dims(datasets['train'])
    model_cfg['modality_dims'] = {name: int(dims[name]) for name in sorted(dims)}
    if num_classes is not None:
        model_cfg['num_classes'] = int(num_classes)
    n_classes = int(model_cfg['num_classes'])
    label_counts = np.bincount([int(r['label']) for r in datasets['train'].records], minlength=n_classes)
    if len(label_counts) != n_classes or np.any(label_counts == 0):
        raise ValueError('Training labels must cover all configured classes 0..K-1')
    domain_key = str(training.get('domain_key', 'subject'))
    domain_weight = float(training.get('domain_weight', 0))
    domains = sorted({str(r[domain_key]) for r in datasets['train'].records}) if domain_weight else []
    if domain_weight and len(domains) < 2:
        raise ValueError('Domain-adversarial training requires at least two training domains; explicitly disable it for a single-domain run')
    domain_map = {name: i for i, name in enumerate(domains)}
    model_cfg['num_domains'] = len(domains)
    if restored and restored['model_config'] != model_cfg:
        raise ValueError('Resume model configuration differs from saved checkpoint')
    model = PCMG(**model_cfg).to(device)
    config['model'], config['data']['fold'], config['data']['subjects'] = model_cfg, fold, subjects
    experiment_sha = _experiment_fingerprint(config)
    if restored and restored['run_metadata']['experiment_sha256'] != experiment_sha:
        raise ValueError('Resume experiment configuration differs from the checkpoint')
    lr = float(training.get('learning_rate', 1e-3))
    backbone_mult = float(training.get('backbone_lr_multiplier', 1))
    groups = [{'params': [p for n,p in model.named_parameters() if not n.startswith(('classifier.', 'domain_head.'))], 'lr': lr * backbone_mult},
              {'params': [p for n,p in model.named_parameters() if n.startswith(('classifier.', 'domain_head.'))], 'lr': lr}]
    optimizer = torch.optim.AdamW(groups, weight_decay=float(training.get('weight_decay', .01)))
    planned_epochs = int(training.get('epochs', 80))
    epochs = int(min(max_epochs, planned_epochs) if max_epochs is not None else planned_epochs)
    if epochs < 1 or planned_epochs < 1:
        raise ValueError('epochs must be positive')
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=planned_epochs)
    transferred = []
    if init_checkpoint:
        initial = load_checkpoint(init_checkpoint)
        if data_cfg.get('training_scope') == 'closed_set_adaptation':
            if initial['run_metadata']['training_scope'] != 'identity_pretrain':
                raise ValueError('Identity adaptation requires an identity_pretrain checkpoint')
            if set(initial['run_metadata']['selected_subject_ids']) & set(selected_subjects):
                raise ValueError('Pretraining and downstream identity cohorts must be disjoint')
        if list(initial['model_config']['modality_dims']) != list(model_cfg['modality_dims']):
            raise ValueError('Transfer checkpoint modality names/order differ from this configuration')
        current = model.state_dict()
        accepted = {}
        for name, tensor in initial['model'].items():
            if name in current and tensor.shape == current[name].shape:
                accepted[name] = tensor
            elif name.startswith(('classifier.', 'domain_head.')):
                transferred.append({'omitted_head': name})
            else:
                raise ValueError(f'Incompatible transfer parameter: {name}')
        missing, unexpected = model.load_state_dict(accepted, strict=False)
        if any(not n.startswith(('classifier.', 'domain_head.')) for n in missing) or unexpected:
            raise ValueError('Transfer checkpoint lacks compatible backbone parameters')
    start_epoch, best, stale_epochs = 0, -float('inf'), 0
    if restored:
        if restored['config']['training'] != training:
            raise ValueError('Resume training settings differ from the checkpoint; keep the original configuration')
        model.load_state_dict(restored['model'])
        optimizer.load_state_dict(restored['optimizer'])
        scheduler.load_state_dict(restored['scheduler'])
        start_epoch, best = int(restored['epoch']) + 1, float(restored['best_val_balacc'])
        stale_epochs = int(restored.get('stale_epochs', 0))
        transferred = restored['run_metadata'].get('transfer_omissions', [])
        restore_rng(restored['rng_state'])
    initial_sha = (restored['run_metadata'].get('initial_checkpoint_sha256') if restored else
                   digest_file(init_checkpoint) if init_checkpoint else None)
    metadata = {'seed': int(seed), 'fold': fold, 'subjects': subjects,
        'training_scope': data_cfg.get('training_scope', 'pooled'),
        'selected_subject_ids': selected_subjects,
        'manifest_sha256': manifest_sha, 'split_fingerprints': fingerprints,
        'data_sha256': data_fingerprint['sha256'], 'experiment_sha256': experiment_sha,
        'split_counts': {s: len(ds) for s,ds in datasets.items()}, 'domain_key': domain_key, 'domain_map': domain_map,
        'device': str(device), 'python': platform.python_version(), 'torch': str(torch.__version__),
        'parameters': sum(p.numel() for p in model.parameters()), 'transfer_omissions': transferred,
        'initial_checkpoint_sha256': initial_sha,
        'modality_order': list(model_cfg['modality_dims']), 'planned_epochs': planned_epochs}
    write_json(output / 'resolved_config.json', config)
    write_json(output / 'run_metadata.json', metadata)
    write_json(output / 'data_fingerprint.json', data_fingerprint)
    write_json(output / 'split_fingerprint.json', {'fold': fold, 'seed': seed, 'manifest_sha256': manifest_sha,
        'split_fingerprints': fingerprints, 'sample_id_overlap': False, 'interval_group_validation': 'passed'})
    class_weights = None
    if training.get('class_balanced', False):
        inverse = 1.0 / label_counts
        class_weights = torch.tensor(inverse / inverse.mean(), device=device, dtype=torch.float32)
    batch_size, num_workers = int(training.get('batch_size', 32)), int(training.get('num_workers', 0))
    elapsed_start = time.monotonic()
    if restored and stale_epochs >= int(training.get('patience', 15)):
        epochs = start_epoch  # An already early-stopped run stays stopped when resumed.
    for epoch in range(start_epoch, epochs):
        warmup = epoch < int(training.get('freeze_backbone_epochs', 0))
        for name, parameter in model.named_parameters():
            parameter.requires_grad_(not warmup or name.startswith(('classifier.', 'domain_head.')))
        generator = torch.Generator().manual_seed(seed + epoch)
        loader = DataLoader(datasets['train'], batch_size=batch_size, shuffle=True, generator=generator,
                            num_workers=num_workers, collate_fn=collate_batch, pin_memory=device.type == 'cuda')
        model.train()
        totals = {'loss': 0., 'classification': 0., 'diversity': 0., 'domain': 0., 'contrastive': 0.}
        seen = 0
        for batch in loader:
            inputs, masks, availability, y = _move(batch, device)
            availability = _drop_modalities(availability, float(training.get('modality_dropout', 0)))
            optimizer.zero_grad(set_to_none=True)
            out = model(inputs, masks=masks, availability=availability, grl_lambda=float(training.get('grl_lambda', 1)))
            ce = F.cross_entropy(out['logits'], y, weight=class_weights, label_smoothing=float(training.get('label_smoothing', 0)))
            div = out['diversity_loss']
            domain = ce * 0
            if domain_weight:
                raw_domains = [str(r[domain_key]) for r in batch['metadata']]
                domain_y = torch.tensor([domain_map[v] for v in raw_domains], device=device)
                domain = F.cross_entropy(out['domain_logits'], domain_y)
            cont = supervised_contrastive(out['embedding'], y, float(training.get('contrastive_temperature', .1))) if training.get('contrastive_weight', 0) else ce * 0
            loss = ce + float(training.get('diversity_weight', 0)) * div + domain_weight * domain + float(training.get('contrastive_weight', 0)) * cont
            if not torch.isfinite(loss):
                raise FloatingPointError('Non-finite training loss; run was stopped instead of publishing invalid metrics')
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], float(training.get('gradient_clip', 1.)), error_if_nonfinite=True)
            optimizer.step()
            n = len(y)
            for key,tensor in [('loss',loss),('classification',ce),('diversity',div),('domain',domain),('contrastive',cont)]:
                totals[key] += float(tensor.detach()) * n
            seen += n
        val = predict(model, datasets['val'], device=device, batch_size=batch_size, num_workers=num_workers)
        vm = classification_metrics(val['labels'], val['probabilities'])
        score = vm['balanced_accuracy']
        if score is None:
            raise ValueError('Validation split lacks configured classes; repair the split instead of selecting on a partial macro score')
        scheduler.step()
        improved = score > best
        best, stale_epochs = (score, 0) if improved else (best, stale_epochs + 1)
        row = {'epoch': epoch, 'train': {k:v/seen for k,v in totals.items()}, 'val': vm,
               'val_cross_entropy': val['cross_entropy'], 'elapsed_seconds': time.monotonic() - elapsed_start}
        with (output / 'train_history.jsonl').open('a', encoding='utf-8') as f:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')
        checkpoint = {'format_version': 1, 'epoch': epoch, 'best_val_balacc': best, 'stale_epochs': stale_epochs,
            'model': {k:v.detach().cpu() for k,v in model.state_dict().items()}, 'model_config': model_cfg,
            'optimizer': optimizer.state_dict(), 'scheduler': scheduler.state_dict(), 'rng_state': rng_state(),
            'normalizer': normalizer, 'config': config, 'run_metadata': metadata}
        _save_checkpoint(checkpoint, output / 'last.pt')
        if improved:
            _save_checkpoint(checkpoint, output / 'best.pt')
        print(f'epoch={epoch + 1}/{epochs} loss={totals["loss"]/seen:.5f} val_balacc={score:.5f}', flush=True)
        if stale_epochs >= int(training.get('patience', 15)):
            break
    if not (output / 'best.pt').exists():
        raise FileNotFoundError('No best checkpoint exists in this output directory; resume into the original run directory')
    return evaluate_run(output / 'best.pt', manifest, output / 'test', split='test', device=str(device))


def evaluate_run(checkpoint_path, manifest, output, *, split='test', fold=None, subjects=None,
                 device='auto', identity_eer=False) -> dict:
    device = choose_device(device)
    checkpoint = load_checkpoint(checkpoint_path)
    torch.set_num_threads(int(checkpoint['config']['training'].get('cpu_threads', 4)))
    metadata = checkpoint['run_metadata']
    fold = metadata['fold'] if fold is None else int(fold)
    if fold != metadata['fold']:
        raise ValueError('Evaluation fold must match the checkpoint; do not mix folds')
    manifest = Path(manifest).resolve()
    if digest_file(manifest) != metadata['manifest_sha256']:
        raise ValueError('Evaluation manifest differs from training provenance; use the original manifest')
    original_selection = _select_datasets(manifest, fold, metadata['subjects'])
    if _data_fingerprint(manifest, original_selection)['sha256'] != metadata['data_sha256']:
        raise ValueError('Input NPZ contents changed since training; evaluation requires the original data')
    if subjects is None:
        subjects = metadata['subjects']
    elif isinstance(subjects, str):
        subjects = [s.strip() for s in subjects.split(',') if s.strip()]
    dataset = ManifestDataset(manifest, split=split, fold=fold, subjects=subjects, normalizer=checkpoint['normalizer'])
    if split in metadata['split_fingerprints'] and _ids_fingerprint(dataset.records) != metadata['split_fingerprints'][split]:
        raise ValueError('Selected evaluation samples differ from the checkpoint split fingerprint')
    model = PCMG(**checkpoint['model_config']).to(device)
    model.load_state_dict(checkpoint['model'])
    result = predict(model, dataset, device=device, batch_size=int(checkpoint['config']['training'].get('batch_size', 32)))
    provenance = {'seed': metadata['seed'], 'fold': fold, 'split': split,
                  'manifest_sha256': metadata['manifest_sha256'], 'checkpoint_sha256': digest_file(checkpoint_path),
                  'data_sha256': metadata['data_sha256'], 'experiment_sha256': metadata['experiment_sha256'],
                  'dataset': checkpoint['config'].get('dataset', 'unspecified'),
                  'training_scope': metadata['training_scope']}
    return _write_predictions(result, Path(output), provenance, identity_eer=identity_eer)
