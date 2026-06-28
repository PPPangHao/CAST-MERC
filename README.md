# CAST-MERC Code Release

This repository contains the code needed to reproduce the CAST-MERC training,
evaluation, and conflict-audit protocol used in the submission. It is a
code-only release: paper source files, generated PDFs, cached model checkpoints,
feature files, and local logs are intentionally omitted.

## Contents

- `model_cast.py`, `modules/`: CAST-MERC model, conflict evidence encoder,
  reliability-aware router, calibration head, and risk head.
- `cast_data.py`: MELD/IEMOCAP feature loading and clean/perturbed view
  construction, including seen and held-out conflict manifests.
- `train_cast.py`: CAST-MERC training and checkpoint evaluation.
- `eval_conflict_protocol.py`: protocol-level evaluation for clean, seen, and
  held-out conflict views.
- `cast_metrics.py`: weighted F1, ECE, adaptive ECE, CIR, AURC, and related
  audit metrics.
- `scripts/`: experiment builders and protocol reproduction helpers.
- `my-paper/paper/scripts/`: revision-stage diagnostic scripts that are kept in
  their original path so their project-root inference remains valid.
- `train.py`, `model*.py`, `dataloader.py`: original M3Net-style baseline code
  used by the controlled comparisons.

## Data

The repository expects pre-extracted multimodal features under:

```text
MELD_features/
```

The feature files and trained checkpoints are not included in this GitHub code
release because they are large artifacts. Place the required feature files under
`MELD_features/` before running the full experiments.

## Environment

Install the minimal dependencies with:

```bash
pip install -r requirements_cast.txt
```

`torch-geometric` is required only for the original M3Net baseline path.

## Quick Smoke Test

The raw-text mode is only a smoke test for code execution. It is not the setting
used for reported paper results.

```bash
python train_cast.py --feature_mode raw_text --epochs 1 --batch_size 8 --stage cast
```

## Main CAST-MERC Training

```bash
python train_cast.py --feature_mode m3net --require_m3net_features --stage cast --epochs 15 --batch_size 16
```

## Evaluation

```bash
python test_cast.py --checkpoint runs/cast_full/best_cast.pt --feature_mode m3net --require_m3net_features
python eval_conflict_protocol.py --checkpoint runs/cast_full/best_cast.pt --feature_mode m3net --require_m3net_features
```

## Revision Protocol Scripts

The revision-stage rerun scripts are preserved under `my-paper/paper/scripts/`.
For example:

```bash
python my-paper/paper/scripts/evaluate_revision_protocol.py --help
python my-paper/paper/scripts/bootstrap_heldout_ci.py --help
```

## Omitted Artifacts

The following are intentionally excluded from this code-only repository:

- `runs/` checkpoints and prediction caches
- `MELD_features/` and other local feature directories
- generated LaTeX/PDF files
- local audit pages, screenshots, and temporary logs
- Python bytecode caches
