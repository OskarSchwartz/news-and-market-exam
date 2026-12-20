"""
Compare the second round of hand labels with the first: agreement, Cohen's kappa and a
95% bootstrap interval. Also scores the models on the same 50 headlines, for context.

Run:  python 08_relabel_agreement.py
"""
import json

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

import config as C

MODELS = ["Qwen3 8B", "Small model", "FinBERT"]


def main():
    second = pd.read_excel(C.RELABEL_XLSX, sheet_name="labels")[["id", "label"]]
    second["label"] = second["label"].str.strip().str.lower()
    if len(second) != C.N_RELABEL or not second["label"].isin(C.LABELS).all():
        raise SystemExit("Some headlines have a missing or invalid label.")
    first = pd.read_csv(C.PREDICTIONS_CSV, encoding="utf-8-sig")
    data = second.rename(columns={"label": "second"}).merge(first, on="id", validate="one_to_one")

    same = (data["hand"] == data["second"]).to_numpy()
    draws = np.random.default_rng(C.SEED).integers(len(data), size=(C.N_BOOTSTRAP, len(data)))
    a, b = data["hand"].to_numpy(), data["second"].to_numpy()
    kappas = [cohen_kappa_score(a[d], b[d]) for d in draws[:2000]]
    info = {
        "n": len(data), "agreements": int(same.sum()), "agreement": float(same.mean()),
        "agreement_95ci": [float(v) for v in np.percentile(same[draws].mean(axis=1), [2.5, 97.5])],
        "kappa": float(cohen_kappa_score(a, b)),
        "kappa_95ci": [float(v) for v in np.nanpercentile(kappas, [2.5, 97.5])],
        "label_order": C.LABELS,
        "confusion_rows_are_first_round": confusion_matrix(a, b, labels=C.LABELS).tolist(),
        "model_accuracy_on_these_headlines": {
            m: {"first_round": float((data[m] == data["hand"]).mean()),
                "second_round": float((data[m] == data["second"]).mean())} for m in MODELS},
    }
    C.RELABEL_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print("\nLabelled differently the second time:")
    for r in data[~same].itertuples():
        print(f"  {r.id} {r.ticker}: {r.hand} -> {r.second} | {r.headline}")


if __name__ == "__main__":
    main()
