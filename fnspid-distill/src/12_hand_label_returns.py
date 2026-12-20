"""Step 12 (extra check, added after the main results): do the hand labels line up with returns?

Runs the same-day and next-day return gap from step 5 on the 300 test headlines, using the
author's hand labels and each model's labels, so the hand labels can be checked against the
market. Only reads saved results. Prints the table and saves data/processed/hand_label_returns.json.
"""
import importlib
import json

import pandas as pd

import config as C

returns = importlib.import_module("09_next_day_returns")
COLUMNS = {"Hand labels": "hand", "Qwen3 8B": "qwen", "Small model": "small", "FinBERT": "finbert"}


def main():
    data = pd.read_csv(C.RETURNS_CSV)
    hand = pd.read_csv(C.PREDICTIONS_CSV, encoding="utf-8-sig")[["id", "hand"]]
    data = data.merge(hand, on="id")
    out = {}
    for day_name, ret_col, day_col in [("headline_day", "same_excess", "same_day"),
                                       ("next_day", "next_excess", "next_day")]:
        d = data.dropna(subset=[ret_col])
        out[day_name] = {name: returns.gap(d, col, returns.cap(d[ret_col]), d[day_col])
                         for name, col in COLUMNS.items()}
    C.OUT_DIR.joinpath("hand_label_returns.json").write_text(json.dumps(out, indent=2))
    for day_name, res in out.items():
        print(f"\n{day_name} (percentage points)")
        for name, r in res.items():
            print(f"  {name:12s} gap {r['gap']:5.2f}  [{r['low']:5.2f}, {r['high']:5.2f}]  "
                  f"pos {r['mean_positive']:5.2f}  neu {r['mean_neutral']:5.2f}  neg {r['mean_negative']:5.2f}")


if __name__ == "__main__":
    main()
