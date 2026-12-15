"""
Step 1: draw the headline sample from FNSPID.

What it does
------------
1. Reads the list of tickers that have price data (file names in full_history/).
2. Streams All_external.csv in chunks (never loads 5.7 GB into memory) and keeps
   rows with a headline and a ticker that fall in YEAR_MIN..YEAR_MAX.
3. Cleans the pool: drops headlines filed under more than one ticker, tickers
   without price data, very short headlines and exact duplicate headlines.
4. Draws N_TRAIN + N_TEST headlines, stratified by year so every year is
   represented in proportion to its news volume, and splits them into a
   train set (LLM labels) and a held-out test set (hand labels).

Run:  python src/01_sample_headlines.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

import config as C


def tickers_with_prices(price_dir: Path) -> set[str]:
    """Ticker symbols = file names in the price folder (e.g. full_history/AAPL.csv -> AAPL)."""
    tickers = {p.stem.upper() for p in price_dir.glob("*.csv")}
    if not tickers:
        raise SystemExit(f"No price files found in {price_dir}. Unzip full_history.zip there.")
    return tickers


def resolve_columns(csv_path: Path) -> dict[str, str]:
    """Find the real column names case-insensitively, so small header differences don't break us."""
    header = pd.read_csv(csv_path, nrows=0).columns
    lower = {c.lower().strip(): c for c in header}
    wanted = {"date": "date", "title": "article_title", "ticker": "stock_symbol", "publisher": "publisher"}
    found = {}
    for key, name in wanted.items():
        if name in lower:
            found[key] = lower[name]
        elif key != "publisher":
            raise KeyError(f"Column '{name}' not found. Header is: {list(header)}")
    return found


def build_candidates() -> tuple[pd.DataFrame, int]:
    """Stream the news file and keep every row with a headline and ticker in the sample years."""
    cols = resolve_columns(C.NEWS_CSV)
    keep, n_read, n_kept = [], 0, 0
    reader = pd.read_csv(
        C.NEWS_CSV, usecols=list(cols.values()), chunksize=C.CHUNK_ROWS,
        dtype=str, on_bad_lines="skip", engine="c",
    )
    for i, chunk in enumerate(reader):
        n_read += len(chunk)
        chunk = chunk.rename(columns={v: k for k, v in cols.items()})
        chunk = chunk.dropna(subset=["title", "ticker", "date"])
        chunk["ticker"] = chunk["ticker"].str.strip().str.upper()
        chunk["date"] = pd.to_datetime(chunk["date"], errors="coerce", utc=True)
        chunk = chunk[chunk["date"].dt.year.between(C.YEAR_MIN, C.YEAR_MAX)]
        n_kept += len(chunk)
        keep.append(chunk)
        if i % 10 == 0:
            print(f"  read {n_read:,} rows | in period {n_kept:,}")
    return pd.concat(keep, ignore_index=True), n_read


def clean(pool: pd.DataFrame, price_tickers: set[str]) -> pd.DataFrame:
    """Keep unique, company-specific headlines for tickers with prices, printing each step."""
    print(f"In period {C.YEAR_MIN}-{C.YEAR_MAX}: {len(pool):,} rows")
    pool["title"] = pool["title"].str.replace(r"\s+", " ", regex=True).str.strip()
    pool["title_key"] = pool["title"].str.lower()

    # A headline filed under several tickers (e.g. "Benzinga's Top Upgrades") has no single
    # company to judge it for. Count tickers before the price filter, so that tickers
    # without price data still count.
    n_tickers = pool.groupby("title_key")["ticker"].transform("nunique")
    pool = pool[n_tickers == 1]
    print(f"After dropping headlines with more than one ticker: {len(pool):,} rows")

    pool = pool[pool["ticker"].isin(price_tickers)]
    print(f"After keeping tickers with price data: {len(pool):,} rows")

    pool = pool[pool["title"].str.split().str.len() >= 4]          # drop fragments like "AAPL"
    print(f"After dropping headlines under 4 words: {len(pool):,} rows")

    # Keep the earliest copy of a repeated headline: that is when the news first came out.
    pool = pool.sort_values("date", kind="stable").drop_duplicates("title_key")
    print(f"After removing duplicates: {len(pool):,} unique headlines")
    return pool.drop(columns="title_key").assign(year=lambda d: d["date"].dt.year)


def stratified_sample(pool: pd.DataFrame, n: int, rng: np.random.Generator) -> pd.DataFrame:
    """Sample n rows with each year's share equal to its share of the pool."""
    shares = pool["year"].value_counts(normalize=True)
    quotas = (shares * n).round().astype(int)
    quotas.iloc[0] += n - quotas.sum()                              # fix rounding so totals match
    parts = [pool[pool["year"] == y].sample(q, random_state=int(rng.integers(1e9)))
             for y, q in quotas.items()]
    return pd.concat(parts).sample(frac=1, random_state=C.SEED).reset_index(drop=True)


def main():
    C.OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(C.SEED)

    price_tickers = tickers_with_prices(C.PRICE_DIR)
    print(f"{len(price_tickers):,} tickers have price data")

    pool, n_read = build_candidates()
    pool = clean(pool, price_tickers)
    pool.to_csv(C.CANDIDATES_CSV, index=False)

    n_total = C.N_TRAIN + C.N_TEST
    if len(pool) < n_total:
        raise SystemExit(f"Pool has only {len(pool)} rows; widen the years in config.py")

    sample = stratified_sample(pool, n_total, rng)
    sample["split"] = ["test"] * C.N_TEST + ["train"] * C.N_TRAIN
    sample.insert(0, "id", [f"h{i:05d}" for i in range(len(sample))])
    sample = sample[["id", "split", "date", "year", "ticker", "publisher", "title"]
                    if "publisher" in sample else ["id", "split", "date", "year", "ticker", "title"]]
    sample.to_csv(C.SAMPLE_CSV, index=False)

    # Numbers for the data section of the paper
    print("\n=== For the paper ===")
    print(f"Rows read: {n_read:,}; unique company-specific headlines in pool: {len(pool):,}")
    print(f"Sample: {C.N_TRAIN} train + {C.N_TEST} test, {sample['ticker'].nunique()} distinct tickers")
    print(sample.groupby(["year", "split"]).size().unstack(fill_value=0))
    print(f"\nSaved {C.SAMPLE_CSV}")


if __name__ == "__main__":
    main()
