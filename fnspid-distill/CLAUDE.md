# Project notes and handoff

Notes for continuing this project on another computer or in a new AI session.
Last updated 18 December 2026. Results and where they are stored: see RESULTS.md.
**Start here on 19-20 December: NEXT_STEPS.md** (the plan for finishing the paper). The student
is ill and tired: give one step at a time, keep replies short, and do not write the paper for them.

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
  Guidelines were drafted with AI. Counts: 151 neutral, 97 positive, 52 negative,
  so always guessing neutral scores 50%. Two labels (h00137, h00186) were corrected to follow the
  buyback guideline before any model labelled the test set. Report macro-F1 as well as accuracy.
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
- One annotator. 50 headlines were relabelled: 92% agreement, kappa 0.85 (see RESULTS.md).
- Look-ahead bias: the LLM may have read later news about these companies.
- Results concern one 8B open model, not LLMs in general. No paid model has been tested.

## Status
- [x] Step 1: sample drawn
- [x] Step 2: 300 test headlines labelled by hand
- [x] Step 3: all 3,300 headlines labelled by Qwen. The prompt is final
- [x] Step 4: TF-IDF + logistic regression, FinBERT, and scoring against the hand labels
- [x] Step 5: next-day returns on the 3,300 headlines: no predictive power found. Prices are in
  `D:\fnspid\full_history`. Repeated on 20,000 new headlines
  (step 6): still no predictive power; gaps above about 0.2 points ruled out
- [x] Step 7: figures and the speed-and-cost table in `figures/` (`src/11_make_figures.py`)
- [ ] Paper: the student is drafting it (Word). AI checks text against RESULTS.md; it must not
  write the paper for the student. Still to do: fill Results, Discussion, Conclusion, references,
  appendix with the prompt; fix "train an LLM" wording; add GitHub link, name and SDU email.

## Working from the laptop (from 19 December 2026)
- Everything needed for the paper is in git: results, figures, labels, code.
- Not in git and not needed for the paper: raw FNSPID files, price files (`D:\fnspid`),
  `candidates.csv.gz`, Ollama and Qwen. Reruns of steps 1-6 only work on the home PC.
- Laptop setup: `git clone`, `git checkout labelling-and-models`, then in `fnspid-distill`:
  `python -m venv .venv`, `.venv\Scripts\pip install pandas numpy matplotlib openpyxl`
  (enough for step 7; torch and transformers are not needed).

## Warnings
- Ollama must stay at 0.40.22 if Qwen is rerun (it auto-updates on restart). Qwen labels are not
  exactly reproducible: 98.3% match on rerun.
- Do not change the hand labels or the prompt: the test results have been seen.
- Ollama is in `D:\Ollama`, models in `D:\ollama-models`. C: is nearly full, so put price data on D:.
- Do not rerun `02_make_labelling_sheet.py`: it overwrites the hand labels.
- Do not rerun `01_sample_headlines.py`: the sample is final.
