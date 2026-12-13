# AI Usage

This project used Claude (Anthropic) and Claude Code as coding assistants, under human
direction and review, per the course AI Use Policy.

## What AI was used for

- **Project scaffolding & setup** (repo structure, `.gitignore`, `requirements.txt`,
  README/AI_USAGE skeleton) — AI-assisted.
- **Data pipeline** (`src/data/`: `make_splits.py`, `vocab.py`, `preprocess_captions.py`,
  `extract_features.py`, `explore.py`) — AI-assisted.
- **Training loops** (`src/training/train_baseline.py`, `src/training/train_attention.py`)
  — AI-assisted.
- **Evaluation code** (`src/evaluation/evaluate.py`, `visualize_attention.py`,
  `error_analysis.py`) — AI-assisted.
- **Repo finalization for submission** (organizing `report/`, updating README/AI_USAGE,
  final commit and push) — AI-assisted (Claude Code).

## What AI was NOT used for

- **Model architectures** (`src/models/baseline.py`, `src/models/attention.py`, and their
  tests) — written by hand.
- **Final written report** (`report/main.tex` / `CISC5800_Final_Report_Rushi_Prajapati.pdf`)
  — written by hand, no AI assistance.

All AI-assisted code was written under human direction and reviewed before use.

## Log

- 2026-11-15: Project scaffolding and environment setup.
- 2026-11-15: Data pipeline (splits, vocab, caption encoding, cached ResNet50 features).
- 2026-11-15: Baseline and attention model training loops.
- 2026-11-15: BLEU/CIDEr evaluation, attention heatmap visualization, error analysis.
- 2026-12-13: Finalized repo for submission (report folder, README, AI_USAGE, commit/push).
