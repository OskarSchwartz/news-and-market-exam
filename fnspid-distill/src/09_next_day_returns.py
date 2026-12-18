"""
Step 5: do the models' labels predict next-day returns?

Method, fixed before any result was seen
----------------------------------------
- Return: open to close on the first trading day AFTER the headline's date, minus the same
  return for SPY. Almost all headlines lack a time of day, so the headline's own day is not used:
  the price may have moved before the news came out.
- Returns are capped at the 0.5th and 99.5th percentiles, so a few extreme days cannot decide
  the result.
- Main measure: average return after positive minus average return after negative headlines (the
  "gap"), from a regression on label dummies with standard errors clustered by trading day.
- Models are compared by resampling whole trading days (paired bootstrap of the gap).
- The small model labels each training headline with a version that was not trained on it.
- Checks: uncapped returns, returns without subtracting SPY, and the return on the headline's
  own day. The last one is not a prediction. It should be clearly positive if headlines and
  prices are matched correctly.

Run:  python 09_next_day_returns.py
      python 09_next_day_returns.py --extra   (same method on the 20,000 extra headlines)

The extra sample was added after the results for the 3,300 headlines were seen, to narrow the
intervals. The method above was not changed for it.
"""
import argparse
import json

import joblib
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from sklearn.model_selection import StratifiedKFold, cross_val_predict

import config as C

MODELS = {"qwen": "Qwen3 8B", "small": "Small model", "finbert": "FinBERT"}


def read_prices(ticker: str) -> pd.DataFrame:
    """Daily prices, oldest first, with open-to-close and close-to-close returns."""
    p = pd.read_csv(C.PRICE_DIR / f"{ticker}.csv", parse_dates=["date"])
    p = p.drop_duplicates("date").sort_values("date").reset_index(drop=True)
    p = p[(p["open"] > 0) & (p["close"] > 0)].reset_index(drop=True)
    p["open_close"] = p["close"] / p["open"] - 1
    p["close_close"] = p["adj close"].pct_change(fill_method=None)
    return p


def add_returns(data: pd.DataFrame) -> pd.DataFrame:
    """Attach the next day's and the headline day's return, with the market's return on that day."""
    market = read_prices(C.MARKET_TICKER).set_index("date")
    rows = []
    for ticker, group in data.groupby("ticker"):
        prices = read_prices(ticker)
        for r in group.itertuples():
            row = {"id": r.id}
            # side="right": first trading day after the date. side="left": that day or the first after it.
            for name, side, column in [("next", "right", "open_close"), ("same", "left", "close_close")]:
                i = prices["date"].searchsorted(r.day, side=side)
                if i < len(prices) and (prices["date"][i] - r.day).days <= C.MAX_GAP_DAYS:
                    day = prices["date"][i]
                    row |= {f"{name}_day": day, f"{name}_raw": prices[column][i],
                            f"{name}_market": market[column].get(day, np.nan)}
            rows.append(row)
    out = data.merge(pd.DataFrame(rows), on="id", validate="one_to_one")
    for name in ["next", "same"]:
        out[f"{name}_excess"] = out[f"{name}_raw"] - out[f"{name}_market"]
    return out


def load_labels(extra: bool = False) -> pd.DataFrame:
    """All headlines with the three models' labels."""
    data = pd.read_csv(C.EXTRA_CSV if extra else C.SAMPLE_CSV)
    data["day"] = pd.to_datetime(data["date"], utc=True).dt.tz_localize(None).dt.normalize()
    paths = ([("qwen", C.LLM_LABELS_EXTRA_CSV), ("finbert", C.FINBERT_LABELS_EXTRA_CSV)] if extra
             else [("qwen", C.LLM_LABELS_CSV), ("finbert", C.FINBERT_LABELS_CSV)])
    for name, path in paths:
        labels = pd.read_csv(path)[["id", "label"]].rename(columns={"label": name})
        data = data.merge(labels, on="id", validate="one_to_one")
    if len(data) != (C.N_EXTRA if extra else C.N_TRAIN + C.N_TEST):
        raise SystemExit("Some headlines have no label from Qwen or FinBERT.")
    model = joblib.load(C.SMALL_MODEL_FILE)
    if extra:                                   # none of these headlines was used for training
        return data.assign(small=model.predict(data["title"]))
    train = data["split"] == "train"
    folds = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    data.loc[train, "small"] = cross_val_predict(model, data.loc[train, "title"], data.loc[train, "qwen"], cv=folds)
    data.loc[~train, "small"] = model.predict(data.loc[~train, "title"])
    return data


def cap(x: pd.Series) -> pd.Series:
    return x.clip(x.quantile(C.CAP), x.quantile(1 - C.CAP))


def gap(data: pd.DataFrame, model: str, returns: pd.Series, day: pd.Series) -> dict:
    """Positive-minus-negative gap in percentage points, with day-clustered uncertainty."""
    d = pd.DataFrame({"y": returns * 100, "pos": (data[model] == "positive").astype(int),
                      "neg": (data[model] == "negative").astype(int), "day": day}).dropna()
    fit = smf.ols("y ~ pos + neg", d).fit(cov_type="cluster", cov_kwds={"groups": d["day"].factorize()[0]})
    test = fit.t_test("pos - neg = 0")
    low, high = np.ravel(test.conf_int())
    return {"n": len(d), "n_positive": int(d["pos"].sum()), "n_negative": int(d["neg"].sum()),
            "gap": float(np.squeeze(test.effect)), "se": float(np.squeeze(test.sd)),
            "low": float(low), "high": float(high), "p": float(np.squeeze(test.pvalue)),
            "mean_positive": float(d.loc[d["pos"] == 1, "y"].mean()),
            "mean_neutral": float(d.loc[(d["pos"] == 0) & (d["neg"] == 0), "y"].mean()),
            "mean_negative": float(d.loc[d["neg"] == 1, "y"].mean())}


def compare_models(data: pd.DataFrame, returns: pd.Series) -> list[dict]:
    """Difference in gap between models, resampling whole trading days."""
    days = data["next_day"].factorize()[0]
    n_days = days.max() + 1
    y = returns.to_numpy() * 100
    weights = np.random.default_rng(C.SEED).multinomial(n_days, np.ones(n_days) / n_days, size=C.N_BOOTSTRAP)

    def resampled_mean(mask):
        total = np.bincount(days[mask], y[mask], minlength=n_days)
        count = np.bincount(days[mask], minlength=n_days)
        return (weights @ total) / (weights @ count)

    boot = {m: resampled_mean((data[m] == "positive").to_numpy())
            - resampled_mean((data[m] == "negative").to_numpy()) for m in MODELS}
    point = {m: y[(data[m] == "positive").to_numpy()].mean() - y[(data[m] == "negative").to_numpy()].mean()
             for m in MODELS}
    out = []
    for a, b in [("qwen", "small"), ("qwen", "finbert"), ("small", "finbert")]:
        low, high = np.percentile(boot[a] - boot[b], [2.5, 97.5])
        out.append({"pair": f"{MODELS[a]} - {MODELS[b]}", "difference": float(point[a] - point[b]),
                    "low": float(low), "high": float(high)})
    return out


def main():
    parser = argparse.ArgumentParser(description="Do the labels predict next-day returns?")
    parser.add_argument("--extra", action="store_true", help="use the 20,000 extra headlines")
    args = parser.parse_args()
    returns_csv, results_json = ((C.RETURNS_EXTRA_CSV, C.RETURN_RESULTS_EXTRA_JSON) if args.extra
                                 else (C.RETURNS_CSV, C.RETURN_RESULTS_JSON))
    data = add_returns(load_labels(args.extra))
    usable = data.dropna(subset=["next_excess"]).reset_index(drop=True)
    same = data.dropna(subset=["same_excess"]).reset_index(drop=True)
    print(f"{len(usable):,} of {len(data):,} headlines have a next-day return, "
          f"on {usable['next_day'].nunique():,} trading days")

    versions = {
        "main": (usable, cap(usable["next_excess"]), "next_day"),
        "check_uncapped": (usable, usable["next_excess"], "next_day"),
        "check_without_market": (usable, cap(usable["next_raw"]), "next_day"),
        "headline_day_not_a_prediction": (same, cap(same["same_excess"]), "same_day"),
    }
    results = {v: {MODELS[m]: gap(d, m, y, d[day]) for m in MODELS} for v, (d, y, day) in versions.items()}
    pairs = compare_models(usable, cap(usable["next_excess"]))
    results_json.write_text(json.dumps({"unit": "percentage points", "results": results,
                                                 "model_comparisons": pairs}, indent=2), encoding="utf-8")
    data.drop(columns=["date", "publisher"]).to_csv(returns_csv, index=False, float_format="%.6f")

    for version, by_model in results.items():
        print(f"\n=== {version} (percentage points) ===")
        print(pd.DataFrame(by_model).T.round(3).to_string())
    print("\n=== Difference in gap between models ===")
    print(pd.DataFrame(pairs).round(3).to_string(index=False))
    print(f"\nSaved {returns_csv.name} and {results_json.name}")


if __name__ == "__main__":
    main()
