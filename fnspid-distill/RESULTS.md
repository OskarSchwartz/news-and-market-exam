# Results so far

Last updated 18 December 2026. Every number comes from the files listed at the bottom.

## Accuracy against the 300 hand labels

95% bootstrap intervals in brackets.

| | Qwen3 8B | Small model | FinBERT | Always neutral |
|---|---|---|---|---|
| Accuracy | 75.0% [70.0, 79.7] | 70.3% [65.0, 75.3] | 68.3% [63.0, 73.3] | 50.3% |
| Macro-F1 | 0.740 [0.686, 0.791] | 0.670 [0.609, 0.728] | 0.677 [0.618, 0.730] | 0.223 |
| F1 positive | 0.683 | 0.618 | 0.629 | 0 |
| F1 neutral | 0.781 | 0.763 | 0.713 | 0.670 |
| F1 negative | 0.757 | 0.629 | 0.689 | 0 |
| Opposite label (positive/negative mixed up) | 2 | 7 | 8 | 0 |

## Are the differences real?

| Pair | Accuracy difference | McNemar p | Macro-F1 difference [95% interval] |
|---|---|---|---|
| Qwen - small model | +4.7 points | 0.070 | +0.070 [0.015, 0.129] |
| Qwen - FinBERT | +6.7 points | 0.042 | +0.063 [-0.004, 0.131] |
| Small model - FinBERT | +2.0 points | 0.610 | -0.007 [-0.078, 0.064] |

Qwen scores highest, but its lead is borderline: each comparison is significant on one measure
and not on the other. P-values are not adjusted for making three comparisons. The small model and
FinBERT cannot be told apart with 300 headlines, which does not prove that they are equally good.

## Speed (milliseconds per headline, home PC with an RTX 4060)

| | One at a time | In batches | Runs on |
|---|---|---|---|
| Qwen3 8B | 199 | not tested | graphics card |
| FinBERT | 9.1 | 1.4 | graphics card |
| FinBERT | 30 | 34 | processor |
| Small model | 0.9 | 0.04 | processor |

## Speed and cost per million headlines

Fastest way each model runs on the home PC. Made by `src/11_make_figures.py` and saved as
`figures/table_speed_cost.md`. Energy is an upper bound for the graphics card (115 W) or
processor (65 W) alone. Qwen used 281 input and 7 output tokens per headline on average, so
281M and 7M tokens per million headlines; multiply by an API's price per token to compare.

| Model | Runs on | Hours per 1M headlines | kWh per 1M (upper bound) |
|---|---|---|---|
| Qwen3 8B | graphics card, one at a time | 56.5 | 6.5 |
| FinBERT | graphics card, batches | 0.38 | 0.044 |
| FinBERT | processor, batches | 9.3 | 0.61 |
| Small model | processor, batches | 0.01 | 0.001 |

Figures for the paper: `figures/fig_return_gap.png` and `figures/fig_accuracy_speed.png`.

## Extra check: do the hand labels line up with returns? (300 test headlines)

Added after the main results (`src/12_hand_label_returns.py`, `hand_label_returns.json`).
Same method as the returns test below. Gap in percentage points, 95% CI.

| Labels | Headline's own day | Next day |
|---|---|---|
| Hand labels | 3.1 [0.8, 5.4] | -1.2 [-2.5, 0.0] |
| Qwen3 8B | 2.7 [0.3, 5.1] | -0.9 [-2.4, 0.6] |
| Small model | 3.7 [1.3, 6.1] | -1.4 [-3.2, 0.3] |
| FinBERT | 2.9 [0.6, 5.1] | -0.8 [-2.1, 0.6] |

- The hand labels track the market on the headline's day as well as the models do: outside
  evidence that they capture real good and bad news. 300 headlines are too few to rank anyone.
- Hand "positive" averaged +2.5% that day, but hand "negative" (-0.65%) barely differs from
  neutral (-0.50%): the positive labels carry most of the signal.
- Where the author said positive and Qwen said neutral (39 headlines), the stock rose about 2.0%
  that day, so the market mostly sides with the author there.
- The negative next-day gaps on 300 headlines are noise from a small sample (negative headlines
  bounced back); the 3,300 and 20,000 samples show no next-day gap.

## Do the labels predict next-day returns?

Average return after positive minus average return after negative headlines ("gap"), in percentage
points, with 95% intervals. The method was fixed before any result was seen (see the top of
`src/09_next_day_returns.py`). 3,267 of 3,300 headlines have a next-day price, on 1,116 trading days.

| | Qwen3 8B | Small model | FinBERT |
|---|---|---|---|
| **Next trading day, open to close, minus SPY** | 0.06 [-0.33, 0.45] | 0.05 [-0.39, 0.49] | 0.15 [-0.20, 0.50] |
| p-value | 0.77 | 0.83 | 0.41 |
| Check: returns not capped | 0.21 [-0.26, 0.67] | 0.20 [-0.32, 0.73] | 0.29 [-0.12, 0.71] |
| Check: SPY not subtracted | 0.05 [-0.35, 0.45] | 0.02 [-0.43, 0.47] | 0.12 [-0.24, 0.48] |
| Headline's own day (not a prediction) | 4.06 [3.37, 4.75] | 3.46 [2.73, 4.19] | 2.60 [1.95, 3.24] |

- No model's labels predict next-day returns in this sample, and no model is better than another.
- This does not show that the effect is zero: gaps of up to roughly 0.5 points are not ruled out.
- The own-day row shows that headlines and prices are matched correctly. It cannot be traded on: the
  time of day is unknown, and some headlines simply report a price move that already happened.
- The small model labelled each training headline with a version not trained on it.

## Larger test: 20,000 new headlines

Added after the 3,300 results were seen, to narrow the intervals. Same method, unchanged; same model
versions and settings. None of the headlines was used to train or check any model. 19,799 have a
next-day price, on 1,259 trading days.

| | Qwen3 8B | Small model | FinBERT |
|---|---|---|---|
| **Next trading day, open to close, minus SPY** | -0.03 [-0.19, 0.13] | 0.09 [-0.09, 0.26] | 0.07 [-0.07, 0.21] |
| p-value | 0.72 | 0.33 | 0.31 |
| Check: returns not capped | -0.06 [-0.25, 0.12] | 0.06 [-0.13, 0.26] | 0.05 [-0.12, 0.21] |
| Check: SPY not subtracted | -0.02 [-0.19, 0.15] | 0.09 [-0.09, 0.27] | 0.09 [-0.06, 0.23] |
| Headline's own day (not a prediction) | 4.14 [3.86, 4.42] | 3.43 [3.14, 3.73] | 2.72 [2.47, 2.97] |

Differences in gap between models (95% interval, resampling trading days): Qwen - small model
-0.12 [-0.26, 0.02]; Qwen - FinBERT -0.10 [-0.25, 0.04]; small model - FinBERT 0.02 [-0.16, 0.19].

- The first result is confirmed: no model's labels predict next-day returns, and now gaps larger
  than about 0.2-0.26 points can be ruled out.
- On the headline's own day, the ranking matches accuracy: Qwen's labels separate the returns most
  clearly, then the small model, then FinBERT.
- Qwen labelled the 20,000 at 204 ms per headline (68 minutes in total).

## Reproducibility of the Qwen labels

Rerunning Qwen on the 300 test headlines with the same model, settings and prompt reproduced 295 of
300 labels (98.3%); two reruns agreed with each other exactly. Accuracy changed from 75.0% to 74.7%.
The changed headlines were mostly mixed earnings news ("EPS beats, sales miss"). With Ollama
0.40.23, 297 of 300 matched. All reported labels come from Ollama 0.40.22. See `llm_rerun_check.json`.

## Where the models go wrong

- **Qwen is too cautious.** 39 of 97 positive and 13 of 52 negative headlines were called neutral.
  The prompt's "if torn, choose neutral" rule may contribute. This was not tested.
- **The small model cannot compare numbers.** 4 of its 7 opposite labels are earnings misses written
  as "EPS $3.35 vs $3.54 Est.", which it calls positive. All numbers are replaced by "num".
- **The small model mostly copies Qwen:** they agree on 81% of the test headlines (79% in
  cross-validation on the training headlines).
- **Some hand labels look inconsistent with the guidelines**, e.g. two raised guidances labelled
  neutral (h00268, h00281). They were left unchanged because the model labels had been seen by then.
- All three models disagree with the hand label on 30 headlines.

## Label corrections

h00137 and h00186 were changed from neutral to positive to follow the buyback guideline, before any
model had labelled the test set. With the original labels, accuracy is 75.0% (Qwen), 69.7% (small
model) and 69.0% (FinBERT), so the ranking is the same.

## How consistent are the hand labels?

The author labelled 50 randomly chosen test headlines a second time: 46 of 50 matched the first round
(92% [84, 98], kappa 0.85 [0.70, 0.97]). All 4 changes were between neutral and a direction, never
positive to negative. This measures consistency, not correctness. The file with the
first labels was open in the editor in the background during the second round. The author
did not consult it. The second round does not change
any score above. Five headlines whose labels had been discussed were left out of the draw.

## Prompt check (training headlines)

First trial: 40 of 50 labels matched the author's (80%, kappa 0.68). One rule about acquisitions was
then added. Second trial, same headlines: 42 of 50 (84%, kappa 0.74).

## Where everything is stored (`data/processed/`)

| File | Contents |
|---|---|
| `test_predictions.csv` | The 300 test headlines with the hand label and every model's label side by side |
| `scores_test.csv` | All scores and speeds, one row per model |
| `scores_test_details.json` | Confusion matrices and pairwise tests |
| `llm_labels.csv`, `llm_run_info.json` | Qwen's 3,300 labels; model version, settings and prompt |
| `small_model_labels.csv`, `small_model_info.json`, `small_model.joblib` | Its test labels; settings, training scores and top words; the model itself |
| `finbert_labels.csv`, `finbert_info.json` | FinBERT's 3,300 labels; model version and speed |
| `returns_by_headline.csv`, `return_results.json` | Labels and returns for every headline; all return results |
| `sample_extra.csv` | The 20,000 extra headlines |
| `llm_labels_extra.csv`, `finbert_labels_extra.csv` | Qwen's and FinBERT's labels for them |
| `returns_by_headline_extra.csv`, `return_results_extra.json` | Returns and results for the extra sample |
| `llm_rerun_check.json` | Reruns of Qwen on the 300 test headlines |
| `relabel_50.xlsx`, `relabel_agreement.json` | Second round of hand labels; agreement with the first |
| `llm_trial_1.xlsx`, `llm_trial.xlsx` | First trial with the author's labels; second trial |
