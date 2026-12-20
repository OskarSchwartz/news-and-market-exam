# Distilling LLM news sentiment into a small model (FNSPID)

This repository is the exam project for DS821/DSK822 in the News and Market Sentiment Analytics, using data source C, picking the idea "Distillation".

The goal of the project is to answer the following research question:

**Question:** Can a small, fast model trained on LLM labels match the LLM (and beat FinBERT) on
headline sentiment, and does any of them predict next-day returns?

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Download from https://huggingface.co/datasets/Zihan1004/FNSPID into `data/raw/`:

- `Stock_news/All_external.csv` (5.7 GB)
- `Stock_price/full_history.zip` (0.6 GB), unzipped to `data/raw/full_history/`

Only `All_external.csv` is needed: the sample is 2015-2019, so the 23 GB 2020-2023 file is never opened.

## Pipeline

Results are summarised in [RESULTS.md](RESULTS.md).

| Step | Script | Output |
|---|---|---|
| 1 | `src/01_sample_headlines.py` | `data/processed/sample_all.csv` (3,000 train + 300 test headlines) |
| 2 | `src/02_make_labelling_sheet.py` | `data/processed/hand_labels_test.xlsx` (you fill in the labels) |
| 3 | `src/03_label_with_llm.py` (`--trial 50`, then `--full`; needs [Ollama](https://ollama.com) and `ollama pull qwen3:8b`) | `data/processed/llm_labels.csv`, `llm_run_info.json` |
| 4a | `src/04_train_small_model.py` (TF-IDF + logistic regression, trained on the LLM labels) | `small_model.joblib`, `small_model_labels.csv`, `small_model_info.json` in `data/processed/` |
| 4b | `src/05_label_with_finbert.py` | `finbert_labels.csv`, `finbert_info.json` |
| 4c | `src/06_score_models.py` (all models against the hand labels) | `scores_test.csv`, `scores_test_details.json`, `test_predictions.csv` |
| 4d | `src/07_make_relabel_sheet.py`, `src/08_relabel_agreement.py` (consistency of the hand labels) | `relabel_50.xlsx`, `relabel_agreement.json` |
| 5 | `src/09_next_day_returns.py` | `returns_by_headline.csv`, `return_results.json` |
| 6 | `src/10_draw_extra_sample.py`, then `03_label_with_llm.py --extra`, `05_label_with_finbert.py --extra`, `09_next_day_returns.py --extra` | `sample_extra.csv`, `*_extra.csv`, `return_results_extra.json` |
| 7 | `src/11_make_figures.py` (only reads saved results, so it runs on any computer) | `figures/fig_return_gap.png`, `figures/fig_accuracy_speed.png`, `figures/table_speed_cost.md` |

Run scripts from the `src/` folder, for example `cd src && python 01_sample_headlines.py`.
All settings (years, sample sizes, seed) are in `src/config.py`.

## Sampling design (text for the data section of the paper)

- **Period 2015-2019.** Five full years in one file, before COVID-19's extreme volatility
  and away from the mid-2020 switch between FNSPID's two news files.
- **Only tickers with price data**, so every headline can later be matched to a return.
- **Only company-specific headlines.** Headlines filed under more than one ticker (e.g.
  "Benzinga's Top Upgrades") are dropped, because they have no single company to judge them for.
- **Exact duplicate headlines removed.** The earliest copy is kept. Duplicates would leak between train and test.
- **Stratified by year** in proportion to news volume, with a fixed seed (42) so it is reproducible.
- **3,000 train headlines** are enough to train a TF-IDF or small transformer classifier, and
  LLM labelling them costs only a few dollars at most. **300 test headlines** are labelled by
  hand; with 300 items a 95 % confidence interval on accuracy is about ±5 percentage points.
- **Test set labelled blind:** the sheet shows only the headline and ticker, with no date,
  no prices and no model labels.

## Use of generative AI

Code scaffolding was written with Claude (Anthropic) and checked and run by the author.
*(Expand this in the paper as SDU requires.)*
