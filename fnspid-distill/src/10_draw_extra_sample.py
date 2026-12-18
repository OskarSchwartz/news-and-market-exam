"""
Step 6a: draw 20,000 new headlines for a larger test of next-day returns.

They come from the same cleaned pool as the first sample (candidates.csv.gz, made by
01_sample_headlines.py) and are stratified by year in the same way. None of the 3,300
headlines already sampled can be drawn again, so no model has been trained or checked on them.

Run:  python 10_draw_extra_sample.py   (refuses to overwrite an existing sample)
"""
import numpy as np
import pandas as pd

import config as C


def main():
    if C.EXTRA_CSV.exists():
        raise SystemExit(f"{C.EXTRA_CSV.name} already exists. The sample is final; not overwriting it.")
    pool = pd.read_csv(C.CANDIDATES_CSV)
    used = set(pd.read_csv(C.SAMPLE_CSV)["title"].str.lower())
    pool = pool[~pool["title"].str.lower().isin(used)]
    print(f"{len(pool):,} headlines in the pool after removing the first sample")

    shares = pool["year"].value_counts(normalize=True)
    quotas = (shares * C.N_EXTRA).round().astype(int)
    quotas.iloc[0] += C.N_EXTRA - quotas.sum()                      # fix rounding so totals match
    rng = np.random.default_rng(C.SEED + 1)                         # a different stream from the first sample
    extra = pd.concat(pool[pool["year"] == y].sample(q, random_state=int(rng.integers(1e9)))
                      for y, q in quotas.items())
    extra = extra.sample(frac=1, random_state=C.SEED + 1).reset_index(drop=True)
    extra.insert(0, "id", [f"x{i:05d}" for i in range(len(extra))])
    extra[["id", "date", "year", "ticker", "publisher", "title"]].to_csv(C.EXTRA_CSV, index=False)
    print(extra["year"].value_counts().sort_index().to_string())
    print(f"{extra['ticker'].nunique():,} tickers. Saved {C.EXTRA_CSV}")


if __name__ == "__main__":
    main()
