# Rebuilding Model Checkpoints

The [quickstart workflow](README.md#quickstart) evaluates or refits personal
embeddings using the released checkpoints. This guide documents how to rebuild
the upstream training stages (enrichment refinement, PMN, and prototype
initializations).

All commands assume you have installed the package, downloaded the checkpoints
from [`lilvjosephtang/maia4all`](https://huggingface.co/datasets/lilvjosephtang/maia4all),
and extracted both `data/unseen.tar.zst` and `data/prototype.tar.zst`:

```bash
hf download lilvjosephtang/maia4all --repo-type dataset \
  data/prototype.tar.zst --local-dir .
mkdir -p data/prototype
tar --zstd -xf data/prototype.tar.zst -C data/prototype
```

Outputs below are written to `checkpoints/rebuilt/` so the released checkpoints
remain untouched. CUDA runs enable TF32 while keeping weights and Adam states
in float32; exact numbers may vary slightly across GPU and PyTorch versions.

## 1. Enrichment refinement

Refines `checkpoints/enrichment_parent.pt` for 10,000 steps with Adam
(`lr = 1e-5`, `weight_decay = 0`, global batch 8,192, `seed = 42`) on one GPU.
Both the shared policy and the 1,100 prototype embeddings are updated, while
the original Maia2 population Elo table remains frozen. Prototype validation
selected step 10,000 (CE `1.4049`).

```bash
python scripts/prepare_data.py data/prototype data/prototype_cache --workers 8

OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/train_enrichment.py \
  --data data/prototype \
  --cache data/prototype_cache \
  --maia2 checkpoints/maia2.pt \
  --initial checkpoints/enrichment_parent.pt \
  --device cuda:0 \
  --steps 10000 \
  --learning-rate 1e-5 \
  --weight-decay 0 \
  --output checkpoints/rebuilt/enrichment.pt
```

## 2. Prototype Matching Network (PMN)

Trains PMN to classify prototype identity from 400-position before/after move
histories using AdamW (`lr = 1e-4`, `weight_decay = 1e-7`, `label_smoothing = 0.1`,
batch size 32 histories). Both the CNN (with per-history `HistoryNorm`) and the
matching transformer are trained.

```bash
python scripts/prepare_data.py data/prototype data/prototype_history_cache \
  --include-after --splits train validation --workers 8

python scripts/train_pmn.py \
  --data data/prototype \
  --cache data/prototype_history_cache \
  --validation-cache data/prototype_history_cache \
  --maia2 checkpoints/maia2.pt \
  --output checkpoints/rebuilt/pmn.pt \
  --gpus 0 1
```

Training runs for 22,000 steps, evaluating identity cross-entropy every 1,000
steps on the first 400 validation positions of each of the 110 prototype
validation players and saving the lowest-CE checkpoint as `pmn_best.pt`. The
released `checkpoints/pmn.pt` corresponds to step 21,000 (CE `1.0072`, 88/110
correct). To resume an interrupted run, pass
`--resume checkpoints/rebuilt/pmn.resume.pt` with the same arguments.

## 3. Prototype initializations and adaptation

Compute top-10 PMN initializations for the 110 unseen players across all five
history prefixes:

```bash
python scripts/prepare_data.py data/unseen data/unseen_history_cache \
  --include-after --workers 8

python scripts/make_prototype_init.py \
  --data data/unseen \
  --cache data/unseen_history_cache \
  --enrichment checkpoints/rebuilt/enrichment.pt \
  --pmn checkpoints/rebuilt/pmn_best.pt \
  --output checkpoints/rebuilt
```

This writes five `prototype_init_m<M>.pt` files using complete, non-overlapping
400-position windows within each player's first `M` training positions (pass
`--holdout-positions 400` for validation-only runs).

Finally, copy `configs/paper.json`, point its checkpoint paths to
`checkpoints/rebuilt/`, set a new `output_dir`, and run:

```bash
python scripts/reproduce.py all --config configs/rebuilt.json \
  --gpus 0 1 --jobs-per-gpu 2
```
