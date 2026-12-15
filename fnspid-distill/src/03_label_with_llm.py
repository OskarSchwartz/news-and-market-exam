"""
Step 3: label headlines with a local LLM served by Ollama.

Each headline is sent in its own request, so no answer can influence another. The
model sees only the instructions in llm_prompt.txt, the ticker and the headline.
Ollama is forced to answer with one of the three labels.

Trial (training headlines only, for checking and improving the prompt):
    python 03_label_with_llm.py --trial 50
Full run (all 3,300 headlines; run the same command again to resume):
    python 03_label_with_llm.py --full

The full run stores its model version, settings and prompt in llm_run_info.json and
refuses to resume if any of them changed, so the labels can never be a mix of setups.
"""
import argparse
import csv
import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

import config as C

PROMPT = (Path(__file__).parent / "llm_prompt.txt").read_text(encoding="utf-8").strip()
SCHEMA = {"type": "object", "properties": {"label": {"type": "string", "enum": C.LABELS}},
          "required": ["label"]}
FIELDS = ["id", "label", "seconds", "prompt_tokens", "output_tokens"]


def ollama(path: str, body: dict | None = None) -> dict:
    """Call the Ollama API: POST if there is a body, otherwise GET."""
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(C.OLLAMA_URL + path, data=data,
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Ollama returned an error: {e.read().decode(errors='replace')}")
    except (urllib.error.URLError, TimeoutError) as e:
        raise SystemExit(f"No answer from Ollama at {C.OLLAMA_URL} ({e}). Is it running?")


def run_info() -> dict:
    """Everything needed to reproduce the labels."""
    models = {m["name"]: m["digest"] for m in ollama("/api/tags")["models"]}
    if C.LLM_MODEL not in models:
        raise SystemExit(f"Model not found. Run: ollama pull {C.LLM_MODEL}")
    return {"model": C.LLM_MODEL, "digest": models[C.LLM_MODEL],
            "ollama_version": ollama("/api/version")["version"],
            "options": C.LLM_OPTIONS, "prompt": PROMPT}


def label_one(ticker: str, title: str) -> dict:
    """Label one headline and return the label, time and token counts."""
    start = time.perf_counter()
    reply = ollama("/api/chat", {
        "model": C.LLM_MODEL, "stream": False, "think": False,
        "format": SCHEMA, "options": C.LLM_OPTIONS, "keep_alive": "30m",
        "messages": [{"role": "system", "content": PROMPT},
                     {"role": "user", "content": f"Ticker: {ticker}\nHeadline: {title}"}],
    })
    seconds = time.perf_counter() - start
    content = reply["message"]["content"]
    try:
        label = json.loads(content)["label"]
    except (json.JSONDecodeError, KeyError, TypeError):
        label = None
    if label not in C.LABELS:
        raise SystemExit(f"Unexpected answer for '{title}': {content!r}")
    return {"label": label, "seconds": round(seconds, 4),
            "prompt_tokens": reply.get("prompt_eval_count"),
            "output_tokens": reply.get("eval_count")}


def warm_up() -> None:
    """Load the model before timing starts, and report whether it fits on the GPU."""
    print(f"Loading {C.LLM_MODEL} ...")
    label_one("TEST", "Company schedules annual shareholder meeting")
    for m in ollama("/api/ps")["models"]:
        if m["name"] == C.LLM_MODEL:
            print(f"Share of model on GPU: {m.get('size_vram', 0) / m['size']:.0%}")


def run_trial(n: int) -> None:
    """Label n training headlines and save them in a sheet for checking by hand."""
    run_info()
    sample = pd.read_csv(C.SAMPLE_CSV)
    rows = sample[sample["split"] == "train"].sample(n, random_state=C.SEED)
    warm_up()
    labels = [label_one(r.ticker, r.title) for r in rows.itertuples()]
    out = rows[["id", "ticker", "title"]].assign(llm_label=[x["label"] for x in labels],
                                                 my_label="", comment="")
    out.to_excel(C.LLM_TRIAL_XLSX, index=False)
    print(out["llm_label"].value_counts().to_string())
    print(f"Average {sum(x['seconds'] for x in labels) / n:.2f} s per headline")
    print(f"Saved {C.LLM_TRIAL_XLSX}")


def run_full() -> None:
    """Label every headline in the sample, saving after each one."""
    info = run_info()
    sample = pd.read_csv(C.SAMPLE_CSV)
    done = set()
    if C.LLM_LABELS_CSV.exists():
        if not C.LLM_INFO_JSON.exists() or json.loads(C.LLM_INFO_JSON.read_text(encoding="utf-8")) != info:
            raise SystemExit("The model, settings or prompt changed since the last run. Move "
                             f"{C.LLM_LABELS_CSV.name} somewhere else to start again.")
        done = set(pd.read_csv(C.LLM_LABELS_CSV)["id"])
    else:
        C.LLM_INFO_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")
        with open(C.LLM_LABELS_CSV, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, FIELDS).writeheader()

    todo = sample[~sample["id"].isin(done)]
    print(f"{len(done):,} already labelled, {len(todo):,} to go")
    if len(todo):
        warm_up()
    with open(C.LLM_LABELS_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, FIELDS)
        for i, r in enumerate(todo.itertuples(), 1):
            writer.writerow({"id": r.id, **label_one(r.ticker, r.title)})
            f.flush()
            if i % 100 == 0:
                print(f"  {i:,} / {len(todo):,}")

    # Accuracy is deliberately not shown here: it belongs in the evaluation step.
    out = pd.read_csv(C.LLM_LABELS_CSV)
    print("\n=== For the paper ===")
    print(out["label"].value_counts().to_string())
    print(f"Seconds per 1,000 headlines: {out['seconds'].mean() * 1000:.0f}")
    print(f"Tokens per 1,000 headlines: {out['prompt_tokens'].mean() * 1000:.0f} in, "
          f"{out['output_tokens'].mean() * 1000:.0f} out")
    print(f"Saved {C.LLM_LABELS_CSV}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description="Label headlines with a local LLM")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--trial", type=int, metavar="N", help="label N training headlines for checking")
    mode.add_argument("--full", action="store_true", help="label the whole sample")
    args = parser.parse_args()
    if args.full:
        run_full()
    else:
        run_trial(args.trial)


if __name__ == "__main__":
    main()
