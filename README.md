# AI Spam Detection for Cybersecurity

This project detects spam in SMS and email messages using two branches:

- Baseline ML: `TF-IDF + Naive Bayes/SVM`
- Transformer ML: `DistilBERT`

The workflow is designed for cybersecurity-focused evaluation, with special attention to **False Negative Rate (FNR)** (missed spam).

## Project Pipeline

Run the scripts in this exact order:

1. `data_preprocessing.py`
2. `baseline_models.py`
3. `distilbert_model.py`
4. `predict.py`

## Folder Structure

```text
cyberSecurity/
├── data/
│   ├── emails.csv
│   ├── spam.csv
│   ├── modern_spam.csv (optional)
│   ├── train.csv        (generated)
│   ├── val.csv          (generated)
│   └── test.csv         (generated)
├── data_preprocessing.py
├── baseline_models.py
├── distilbert_model.py
├── predict.py
├── baseline_metrics_comparison.png      (generated)
├── baseline_confusion_matrices.png      (generated)
├── distilbert_training_metrics.png      (generated)
└── distilbert_confusion_matrix.png      (generated)
```

## 1) Setup

Use Python 3.10+ (recommended).

Install dependencies:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn nltk torch transformers datasets streamlit
```

## 2) Data Preparation

Place input datasets inside `data/`:

- `emails.csv` (must include `text` and `spam` columns)
- `spam.csv` (SMS dataset with `v1`/`v2` format)
- `modern_spam.csv` (optional, must include `text` and `label`)

Then run:

```bash
python data_preprocessing.py
```

What this does:

- Loads and standardizes dataset schemas
- Cleans text (lowercase, HTML removal, punctuation removal, stopword removal)
- Creates stratified splits: `train.csv`, `val.csv`, `test.csv` in `data/`

## 3) Baseline Models

Run:

```bash
python baseline_models.py
```

This trains:

- `MultinomialNB` (Naive Bayes)
- `LinearSVC` (SVM)

Metrics printed:

- Accuracy, Precision, Recall, F1, FNR

Generated figures:

- `baseline_metrics_comparison.png`
- `baseline_confusion_matrices.png`

## 4) DistilBERT Model

Run:

```bash
python distilbert_model.py
```

This script:

- Tokenizes with `distilbert-base-uncased`
- Fine-tunes `DistilBertForSequenceClassification`
- Evaluates on test split with Accuracy/Precision/Recall/F1/FNR
- Saves visualization outputs:
  - `distilbert_training_metrics.png`
  - `distilbert_confusion_matrix.png`

Note:

- Training uses GPU if available (`cuda`), otherwise CPU.
- The script currently trains for `num_train_epochs=1`. Increase epochs in `distilbert_model.py` for stronger performance.

## 5) Run the Prediction App

Start the Streamlit interface:

```bash
streamlit run predict.py
```

The app expects a trained model at:

- `./distilbert_final_model`

If your fine-tuned model is saved under a different folder, update `checkpoint_path` in `predict.py`.

## Evaluation Focus

Because this is a cybersecurity project, prioritize:

- **FNR (False Negative Rate)**: lower is better (fewer missed spam/phishing messages)
- F1-score: balanced performance measure

## Common Issues

- Missing NLTK stopwords:
  - Re-run `python data_preprocessing.py` (it downloads stopwords automatically).
- `modern_spam.csv` missing:
  - Safe to ignore; preprocessing continues without it.
- Model loading error in `predict.py`:
  - Ensure the fine-tuned model folder exists and contains Hugging Face model files.
- Slow DistilBERT training:
  - Use GPU runtime for faster fine-tuning.

## Author

Seifulla Yanikov  
Department of Computer Science, Istanbul Ticaret University

