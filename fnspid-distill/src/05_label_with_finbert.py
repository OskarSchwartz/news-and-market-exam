"""
Step 4b: label all 3,300 headlines with FinBERT, used as published (no further training).

FinBERT sees only the headline. Unlike the LLM it cannot be told the ticker or the
labelling guidelines, which is part of what "off the shelf" means in the comparison.

Run:  python 05_label_with_finbert.py
      python 05_label_with_finbert.py --extra   (extra sample for the returns test; no timing)
"""
import argparse
import json
import time

import pandas as pd
import torch
import transformers
from transformers import AutoModelForSequenceClassification, AutoTokenizer

import config as C

BATCH = 64


def predict(titles: list[str], tokenizer, model, device: str, batch: int) -> tuple[list[str], list[float]]:
    """Return the most likely label and its probability for each headline."""
    labels, probs = [], []
    for i in range(0, len(titles), batch):
        inputs = tokenizer(titles[i:i + batch], return_tensors="pt", padding=True,
                           truncation=True, max_length=512).to(device)
        with torch.inference_mode():
            p = model(**inputs).logits.softmax(dim=-1).max(dim=-1)
        labels += [model.config.id2label[k].lower() for k in p.indices.tolist()]
        probs += p.values.tolist()
    return labels, probs


def time_model(titles: list[str], tokenizer, model, device: str) -> dict[str, float]:
    """Seconds per headline, one at a time (as the LLM was run) and in batches."""
    model.to(device)
    predict(titles, tokenizer, model, device, BATCH)                # warm-up, not timed
    predict(titles[:20], tokenizer, model, device, 1)
    out = {}
    for name, batch in [("one_at_a_time", 1), ("batch", BATCH)]:
        start = time.perf_counter()
        predict(titles, tokenizer, model, device, batch)
        out[name] = (time.perf_counter() - start) / len(titles)
    return out


def label_extra(tokenizer, model) -> None:
    """Label the extra sample with the same FinBERT version. Speed was measured in the main run."""
    extra = pd.read_csv(C.EXTRA_CSV)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    labels, probs = predict(extra["title"].tolist(), tokenizer, model.to(device), device, BATCH)
    out = extra[["id"]].assign(label=labels, probability=[round(p, 4) for p in probs])
    out.to_csv(C.FINBERT_LABELS_EXTRA_CSV, index=False)
    print(out["label"].value_counts().to_string())
    print(f"Saved {C.FINBERT_LABELS_EXTRA_CSV.name}")


def main():
    parser = argparse.ArgumentParser(description="Label headlines with FinBERT")
    parser.add_argument("--extra", action="store_true", help="label the extra sample instead")
    args = parser.parse_args()
    sample = pd.read_csv(C.SAMPLE_CSV)
    tokenizer = AutoTokenizer.from_pretrained(C.FINBERT_MODEL, revision=C.FINBERT_REVISION)
    model = AutoModelForSequenceClassification.from_pretrained(C.FINBERT_MODEL, revision=C.FINBERT_REVISION).eval()
    names = {name.lower() for name in model.config.id2label.values()}
    if names != set(C.LABELS):
        raise SystemExit(f"Unexpected FinBERT labels: {names}")
    if args.extra:
        label_extra(tokenizer, model)
        return

    test_titles = sample.loc[sample["split"] == "test", "title"].tolist()
    speed = {"cpu": time_model(test_titles, tokenizer, model, "cpu")}
    device = "cpu"
    if torch.cuda.is_available():
        device = "cuda"
        speed["gpu"] = time_model(test_titles, tokenizer, model, device)

    labels, probs = predict(sample["title"].tolist(), tokenizer, model, device, BATCH)
    out = sample[["id"]].assign(label=labels, probability=[round(p, 4) for p in probs])
    out.to_csv(C.FINBERT_LABELS_CSV, index=False)

    info = {"model": C.FINBERT_MODEL, "revision": C.FINBERT_REVISION,
            "torch_version": torch.__version__, "transformers_version": transformers.__version__,
            "device_for_labels": torch.cuda.get_device_name() if device == "cuda" else "cpu",
            "parameters": sum(p.numel() for p in model.parameters()),
            "seconds_per_headline": speed}
    C.FINBERT_INFO_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")
    print(json.dumps(info, indent=2))
    print(out["label"].value_counts().to_string())
    print(f"Saved {C.FINBERT_LABELS_CSV.name} and {C.FINBERT_INFO_JSON.name}")


if __name__ == "__main__":
    main()
