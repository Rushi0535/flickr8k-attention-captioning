# Attention vs. No-Attention Image Captioning on Flickr8k

This project investigates how much attention mechanisms improve image captioning quality
compared to a standard encoder-decoder baseline. We train and compare two models on the
Flickr8k dataset: a baseline CNN encoder + LSTM decoder, and a CNN encoder + attention-based
LSTM decoder that learns to focus on different image regions while generating each word.
Both models share a ResNet50 encoder (ImageNet-pretrained, frozen) and an LSTM decoder, and
are trained on the same 85/5/10 train/val/test split. Model quality is evaluated
quantitatively with BLEU-1 through BLEU-4 and CIDEr on the held-out test split, and
qualitatively by visualizing the attention heatmaps produced during caption generation.

Full write-up: [report/CISC5800_Final_Report_Rushi_Prajapati.pdf](report/CISC5800_Final_Report_Rushi_Prajapati.pdf)
(LaTeX source in [report/main.tex](report/main.tex) and [report/figures/](report/figures/)).

## Results

Test-set scores ([reports/results_table.md](reports/results_table.md)):

| Metric | Baseline | Attention |
|---|---|---|
| BLEU-1 | 0.4951 | 0.5867 |
| BLEU-2 | 0.3265 | 0.4133 |
| BLEU-3 | 0.2051 | 0.2782 |
| BLEU-4 | 0.1297 | 0.1827 |
| CIDEr  | 0.2981 | 0.4853 |

The attention model outperforms the baseline on every metric. See
[reports/error_analysis.md](reports/error_analysis.md) and
[reports/figures/](reports/figures/) for qualitative failure-mode analysis and attention
heatmap visualizations.

## Project Structure

```
data/              # Raw and processed data (gitignored, except .gitkeep)
  raw/             # captions.txt + Images/ (downloaded, not committed)
  processed/       # splits.json, vocab.json, captions.json, image_features.pt
src/
  data/            # Data loading, preprocessing, vocab building
  models/          # Baseline CNN+LSTM and attention CNN+LSTM model definitions
  training/        # Training loop scripts
  evaluation/      # BLEU/CIDEr scoring, attention heatmap generation, error analysis
notebooks/         # Exploratory work
reports/           # Metrics, results table, error analysis, figures
report/            # Final written report (PDF + LaTeX source)
outputs/           # Model checkpoints, logs (gitignored)
```

## Reproduce

1. **Install dependencies**

   ```bash
   python3 -m venv venv
   source venv/bin/activate
   pip install -r requirements.txt
   ```

2. **Download the data**

   Download the [Flickr8k dataset](https://www.kaggle.com/datasets/adityajn105/flickr8k) via
   the Kaggle CLI and extract it into `data/raw/` so that you end up with
   `data/raw/captions.txt` and `data/raw/Images/`:

   ```bash
   kaggle datasets download -d adityajn105/flickr8k -p data/raw --unzip
   ```

3. **Build splits, vocab, and extract features** (run from the repo root):

   ```bash
   python src/data/make_splits.py
   python src/data/vocab.py
   python src/data/preprocess_captions.py
   python src/data/extract_features.py
   ```

4. **Train both models**

   ```bash
   python src/training/train_baseline.py
   python src/training/train_attention.py
   ```

5. **Evaluate**

   ```bash
   python src/evaluation/evaluate.py             # BLEU/CIDEr -> reports/
   python src/evaluation/visualize_attention.py  # attention heatmaps -> reports/figures/
   python src/evaluation/error_analysis.py       # failure-mode tagging -> reports/
   ```
