# Project notes and handoff

Notes for continuing this project on another computer or in a new AI session.
Last updated 15 December 2026.

## The project
- Exam in DS821/DSK822 News and Market Sentiment Analytics, data source C (FNSPID), idea "Distillation".
- Deadline: 20 December 2026, 12:00. One PDF, at most 15 normal pages (2,400 characters each); aim for 6-8.
- Compare an LLM, a small model trained on its labels, and FinBERT on (1) accuracy against
  300 hand labels, (2) speed and cost, (3) how well each predicts next-day returns.
- Framing: a hedge fund deciding whether to pay for LLM news sentiment.
- The exam wants the student to decide and draft, and AI to check, correct and extend.
  AI use must be declared in the paper.

## Decisions so far
- Sample: 2015-2019, 3,000 training and 300 test headlines, seed 42.
- Headlines filed under more than one ticker are dropped, so results cover company-specific news only.
- Hand labels: one annotator (the student), labelled before seeing any model output.
  Guidelines were drafted with AI. Counts: 153 neutral, 95 positive, 52 negative,
  so always guessing neutral scores 51%. Report macro-F1 as well as accuracy.
- LLM: Qwen3 8B through Ollama on the home PC. Chosen because it is free and the exact model can
  be kept and rerun. Fallback if the trial goes poorly: Claude.
- Never use the 300 test headlines to choose a model or improve a prompt. Use training headlines.
- Time all models on the same computer (the home PC).

## Data facts for the paper
- Rows: 13,057,514 in the file; 2,076,544 with a ticker in 2015-2019; 789,415 with only one ticker;
  613,471 with price data; 610,771 with at least 4 words; 572,024 unique.
- 99.5% of headlines from 2015-2019 for tickers with price data are stamped 00:00:00 (measured before
  the multi-ticker filter), so publication time is unknown. Plan: use the next trading day's
  open-to-close return.
- Some tickers are wrong: 2 of 25 headlines inspected were about another company.

## Limitations to discuss
- One annotator. Plan: relabel 50 headlines after a day or two and report Cohen's kappa.
- Look-ahead bias: the LLM may have read later news about these companies.
- Results concern one 8B open model, not LLMs in general. No paid model has been tested.

## Status
- [x] Step 1: sample drawn
- [x] Step 2: 300 test headlines labelled by hand
- [ ] Step 3: `03_label_with_llm.py` is written. Run the trial, check it by hand, then do the full run
- [ ] Step 4: FinBERT, TF-IDF + logistic regression, optionally DistilBERT
- [ ] Step 5: returns (needs `data/raw/full_history`; `candidates.csv.gz` is the pool for a larger test)
- [ ] Paper

## Warnings
- Do not rerun `02_make_labelling_sheet.py`: it overwrites the hand labels.
- Do not rerun `01_sample_headlines.py`: the sample is final.
