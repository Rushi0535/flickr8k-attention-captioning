# Attention vs. No-Attention Image Captioning on Flickr8k

This project investigates how much attention mechanisms improve image captioning quality
compared to a standard encoder-decoder baseline. We train and compare two models on the
Flickr8k dataset: a baseline CNN encoder + LSTM decoder, and a CNN encoder + attention-based
LSTM decoder that learns to focus on different image regions while generating each word.
Model quality is evaluated quantitatively with BLEU and CIDEr scores, and qualitatively by
visualizing the attention heatmaps produced during caption generation.

## Setup

1. Create and activate a virtual environment:

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Project Structure

```
data/              # Raw and processed data (gitignored, except .gitkeep)
src/
  data/            # Data loading, preprocessing, vocab building
  models/          # Baseline CNN+LSTM and attention CNN+LSTM model definitions
  training/        # Training loop scripts
  evaluation/      # BLEU/CIDEr scoring, attention heatmap generation
notebooks/         # Exploratory work
reports/           # Final written report, figures
outputs/           # Model checkpoints, logs (gitignored)
```

Note: the Flickr8k dataset itself is not included in this repository and must be downloaded
separately into `data/`.
