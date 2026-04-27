# Steam Market ML/DL Course Project

This repository is a course-focused subset of my larger Steam market project.
It includes only the machine learning and deep learning code paths used for
experimentation, evaluation, and report writing.

## Learning Goals

- Build a practical tabular ML baseline for market return prediction.
- Implement a sequence model (LSTM) for temporal pattern learning.
- Compare models fairly under reproducible train/test splits.
- Evaluate model quality with both prediction and ranking metrics.

## What Is Included

- `ml/`
  - Tabular model pipeline (`price_predictor.py`, diagnostics, feature logic)
  - Deep learning pipeline in `ml/deep_learning/` (dataset, buckets, model, losses, normalization)
- `nlp/`
  - Supporting NLP/sentiment modules used in the course experiments
- `scripts/`
  - ML baseline training/evaluation scripts
  - LSTM training, validation, ablation, and comparison scripts
- `docs/`
  - Course-specific progress and evaluation notes only

## Core Course Workflow

1. Validate data pipeline and shapes:

```bash
python scripts/validate_dl_pipeline.py --max-items 50
```

2. Train LSTM with item holdout split (recommended for course reporting):

```bash
python scripts/train_lstm.py --max-items 50 --epochs 20 --split-mode item_holdout --holdout-fraction 0.2 --holdout-seed 42 --loss focal --save-dir models_lstm_report
```

3. Compare LSTM against tabular baselines:

```bash
python scripts/compare_lstm_vs_tabular.py --max-items 50 --holdout-seed 42 --lstm-checkpoint models_lstm_report/best_model.pt
```

4. Optional ranking evaluation (lift):

```bash
python scripts/eval_lift_lstm.py --checkpoint models_lstm_report/best_model.pt
```

## Project Organization for Grading

- Use `docs/COURSE_PROJECT_PROGRESS.md` for implementation summary.
- Use `docs/COURSE_EVALUATION.md` for evaluation methodology and limitations.
- Use script commands/seeds in your report appendix for reproducibility.

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+ is recommended.
