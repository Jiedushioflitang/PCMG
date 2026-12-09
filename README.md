# PCMG: A Progressive Cross-Modal Generalization Transformer for Physiological Signal Classification

<p align="center">
  <img src="img/pcmg.png" width="100%" alt="PCMG overview">
</p>

PCMG combines progressive temporal adaptation, configured cross-modal
interaction, signed modality fusion, and hierarchical multi-stage aggregation
for multimodal physiological signal classification.

## Installation

```bash
conda create -n pcmg python=3.10
conda activate pcmg
pip install -e .
```

## Data

- Identity: [Huawei Research Portal](https://research.cloud.huawei.com.cn/researchportal/)
- EEG–fNIRS: [S1–S8](https://figshare.com/articles/dataset/EEG_fNIRShybrid_SMR_BCI_data_S1_S8/1619640), [S9–S15](https://figshare.com/articles/dataset/EEG_fNIRS_hybrid_SMR_BCI_data_S9_S15/1619641)
- WESAD: [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection)

## Training and evaluation

```bash
python scripts/prepare_data.py --help

python -m pcmg.cli train \
  --config configs/wesad.yaml \
  --manifest <manifest.jsonl> \
  --output <run>

python -m pcmg.cli evaluate \
  --checkpoint <best.pt> \
  --manifest <manifest.jsonl> \
  --output <result>
```
