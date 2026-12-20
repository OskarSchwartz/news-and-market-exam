"""
Step 4c: score every model against the 300 hand labels.

Reports accuracy and macro-F1 with 95% bootstrap intervals, F1 per label, confusion
matrices and speed. Models are compared in pairs on the same headlines: a paired
bootstrap for macro-F1 and an exact McNemar test for accuracy.

Run:  python 06_score_models.py   (after steps 3, 4a and 4b)
"""
import json
from itertools import combinations
from math import comb

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix, f1_score

import config as C

MODELS = {"Qwen3 8B": C.LLM_LABELS_CSV, "Small model": C.SMALL_LABELS_CSV, "FinBERT": C.FINBERT_LABELS_CSV}
BASELINE = "Always neutral"
# Two hand labels were corrected to follow the buyback guideline before any model had labelled
# the test set. Scores with the original labels are reported too, to show it makes no difference.
ORIGINAL_LABELS = {"h00137": "neutral", "h00186": "neutral"}


def load() -> pd.DataFrame:
    """Hand labels and every model's label for the test headlines, one column each."""
    hand = pd.read_excel(C.TEST_SHEET_XLSX, sheet_name="labels")
    data = hand[["id", "ticker", "headline"]].assign(hand=hand["label"].str.strip().str.lower())
    for name, path in MODELS.items():
        labels = pd.read_csv(path)[["id", "label"]].rename(columns={"label": name})
        data = data.merge(labels, on="id", how="left", validate="one_to_one")
    data[BASELINE] = "neutral"
    columns = ["hand", *MODELS, BASELINE]
    if len(data) != C.N_TEST or not data[columns].isin(C.LABELS).all().all():
        raise SystemExit("Some test headlines have a missing or invalid label.")
    return data


def macro_f1(truth, predicted) -> float:
    return f1_score(truth, predicted, labels=C.LABELS, average="macro", zero_division=0)


def fast_macro_f1(truth: np.ndarray, predicted: np.ndarray) -> np.ndarray:
    """Macro-F1 for many resamples at once. Inputs are (resamples, headlines) label codes."""
    f1 = []
    for k in range(len(C.LABELS)):
        hits = ((truth == k) & (predicted == k)).sum(axis=1)
        total = (truth == k).sum(axis=1) + (predicted == k).sum(axis=1)
        f1.append(2 * hits / np.maximum(total, 1))
    return np.mean(f1, axis=0)


def interval(values: np.ndarray) -> list[float]:
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def mcnemar(a_right: np.ndarray, b_right: np.ndarray) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on the headlines only one of the two models got right."""
    only_a, only_b = int((a_right & ~b_right).sum()), int((~a_right & b_right).sum())
    n = only_a + only_b
    tail = sum(comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2 ** n
    return only_a, only_b, min(1.0, 2 * tail)


def speeds() -> dict[str, dict]:
    """Milliseconds per headline when headlines are sent one at a time, and in batches."""
    small = json.loads(C.SMALL_INFO_JSON.read_text(encoding="utf-8"))["seconds_per_headline"]
    fin = json.loads(C.FINBERT_INFO_JSON.read_text(encoding="utf-8"))["seconds_per_headline"]
    fin_best = fin.get("gpu", fin["cpu"])
    return {"Qwen3 8B": {"ms_single": pd.read_csv(C.LLM_LABELS_CSV)["seconds"].mean() * 1000},
            "Small model": {"ms_single": small["one_at_a_time"] * 1000, "ms_batch": small["batch"] * 1000},
            "FinBERT": {"ms_single": fin_best["one_at_a_time"] * 1000, "ms_batch": fin_best["batch"] * 1000}}


def main():
    data = load()
    code = {label: k for k, label in enumerate(C.LABELS)}
    codes = {c: data[c].map(code).to_numpy() for c in ["hand", *MODELS, BASELINE]}
    truth = codes["hand"]
    original = data["id"].map(ORIGINAL_LABELS).fillna(data["hand"])

    # The same resampled headlines are used for every model, which makes the comparisons paired.
    draws = np.random.default_rng(C.SEED).integers(len(data), size=(C.N_BOOTSTRAP, len(data)))
    boot = {m: fast_macro_f1(truth[draws], codes[m][draws]) for m in [*MODELS, BASELINE]}

    rows, confusion, speed = [], {}, speeds()
    for m in [*MODELS, BASELINE]:
        right = codes[m] == truth
        acc_ci, f1_ci = interval(right[draws].mean(axis=1)), interval(boot[m])
        f1s = f1_score(data["hand"], data[m], labels=C.LABELS, average=None, zero_division=0)
        rows.append({"model": m, "accuracy": right.mean(), "acc_low": acc_ci[0], "acc_high": acc_ci[1],
                     "macro_f1": macro_f1(data["hand"], data[m]), "f1_low": f1_ci[0], "f1_high": f1_ci[1],
                     "kappa": cohen_kappa_score(data["hand"], data[m]),
                     **{f"f1_{label}": v for label, v in zip(C.LABELS, f1s)},
                     "opposite": int((((truth == code["positive"]) & (codes[m] == code["negative"])) |
                                      ((truth == code["negative"]) & (codes[m] == code["positive"]))).sum()),
                     "accuracy_original_labels": (data[m] == original).mean(),
                     "macro_f1_original_labels": macro_f1(original, data[m]),
                     **speed.get(m, {})})
        confusion[m] = confusion_matrix(data["hand"], data[m], labels=C.LABELS).tolist()

    pairs = []
    for a, b in combinations(MODELS, 2):
        only_a, only_b, p = mcnemar(codes[a] == truth, codes[b] == truth)
        pairs.append({"pair": f"{a} - {b}",
                      "accuracy_difference": float((codes[a] == truth).mean() - (codes[b] == truth).mean()),
                      "only_first_right": only_a, "only_second_right": only_b, "mcnemar_p": p,
                      "macro_f1_difference": macro_f1(data["hand"], data[a]) - macro_f1(data["hand"], data[b]),
                      "macro_f1_difference_95ci": interval(boot[a] - boot[b])})

    scores = pd.DataFrame(rows)
    scores.to_csv(C.SCORES_CSV, index=False, float_format="%.4f")
    data.drop(columns=BASELINE).to_csv(C.PREDICTIONS_CSV, index=False, encoding="utf-8-sig")
    C.SCORES_JSON.write_text(json.dumps({"label_order": C.LABELS, "confusion_rows_are_hand_labels": confusion,
                                         "pairwise": pairs}, indent=2), encoding="utf-8")

    print("=== Scores against the 300 hand labels ===")
    print(scores.set_index("model").T.round(3).to_string())
    print("\n=== Confusion matrices (rows: hand label, columns: model label) ===")
    for m in MODELS:
        print(f"\n{m}\n{pd.DataFrame(confusion[m], C.LABELS, C.LABELS).to_string()}")
    print("\n=== Pairwise comparisons ===")
    print(pd.DataFrame(pairs).set_index("pair").T.to_string())
    print(f"\nSaved {C.SCORES_CSV.name}, {C.SCORES_JSON.name} and {C.PREDICTIONS_CSV.name}")


if __name__ == "__main__":
    main()
