"""
Step 4a: distil the LLM into a small model (TF-IDF + logistic regression).

The model learns from the LLM's labels for the 3,000 training headlines. Its settings are
chosen by 5-fold cross-validation on those headlines only. It then labels the 300 test
headlines. The hand labels are never read here: all models are scored against them together
in a later step, so the test set cannot influence any choice made in this script.

Run:  python 04_train_small_model.py
"""
import json
import time

import joblib
import pandas as pd
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, cohen_kappa_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline

import config as C
from text_features import mark_moves

# Every combination is tried. "mark_moves" is compared with plain lowercasing to see if it helps.
GRID = {
    "tfidf__preprocessor": [None, mark_moves],
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 2],
    "clf__alpha": [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1],         # higher = simpler model
    "clf__class_weight": [None, "balanced"],
}
SCORES = ["accuracy", "f1_macro"]


def build_pipeline() -> Pipeline:
    """Word weights (TF-IDF) followed by a linear classifier. Stop words such as 'down' are kept."""
    return Pipeline([
        ("tfidf", TfidfVectorizer(sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=5000)),
    ])


def readable(params: dict) -> dict:
    """Make the chosen settings printable and storable as JSON."""
    return {k: getattr(v, "__name__", v) for k, v in params.items()}


def top_words(model: Pipeline, n: int = 12) -> dict[str, list[str]]:
    """The words and phrases that push hardest towards each label."""
    words = model["tfidf"].get_feature_names_out()
    return {label: [words[i] for i in weights.argsort()[::-1][:n]]
            for label, weights in zip(model["clf"].classes_, model["clf"].coef_)}


def time_model(model: Pipeline, titles: pd.Series, repeats: int = 20) -> dict[str, float]:
    """Seconds per headline, one at a time (as the LLM was run) and all at once."""
    model.predict(titles[:1])                                       # warm-up, not timed
    start = time.perf_counter()
    for title in titles:
        model.predict([title])
    single = (time.perf_counter() - start) / len(titles)
    start = time.perf_counter()
    for _ in range(repeats):
        model.predict(titles)
    batch = (time.perf_counter() - start) / (repeats * len(titles))
    return {"one_at_a_time": single, "batch": batch}


def main():
    sample = pd.read_csv(C.SAMPLE_CSV)
    llm = pd.read_csv(C.LLM_LABELS_CSV)[["id", "label"]]
    train = sample[sample["split"] == "train"].merge(llm, on="id", validate="one_to_one")
    test = sample[sample["split"] == "test"]
    if len(train) != C.N_TRAIN or len(test) != C.N_TEST:
        raise SystemExit("Some headlines have no LLM label. Finish 03_label_with_llm.py --full first.")
    X, y = train["title"], train["label"]

    # Choose settings. Macro-F1 counts the three labels equally, although neutral is most common.
    folds = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    search = GridSearchCV(build_pipeline(), GRID, scoring="f1_macro", cv=folds, n_jobs=-1)
    search.fit(X, y)
    model = search.best_estimator_
    print(f"Chosen settings: {readable(search.best_params_)}")

    # Nested cross-validation repeats the whole search inside each outer fold, so this estimate
    # is not flattered by picking the best of many settings.
    outer = StratifiedKFold(5, shuffle=True, random_state=C.SEED + 1)
    predicted = cross_val_predict(search, X, y, cv=outer)
    report = classification_report(y, predicted, output_dict=True)
    baseline = cross_validate(DummyClassifier(strategy="most_frequent"), X, y, cv=outer, scoring=SCORES)

    results = pd.DataFrame(search.cv_results_)
    by_cleanup = results.groupby(results["param_tfidf__preprocessor"].map(
        lambda f: getattr(f, "__name__", "plain lowercase")))["mean_test_score"].max()

    speed = time_model(model, test["title"])
    joblib.dump(model, C.SMALL_MODEL_FILE)
    test[["id"]].assign(label=model.predict(test["title"])).to_csv(C.SMALL_LABELS_CSV, index=False)

    info = {
        "sklearn_version": sklearn.__version__,
        "settings": readable(search.best_params_),
        "n_features": len(model["tfidf"].vocabulary_),
        "agreement_with_llm_nested_cv": {
            "accuracy": report["accuracy"], "macro_f1": report["macro avg"]["f1-score"],
            "kappa": cohen_kappa_score(y, predicted),
            "f1_by_label": {label: report[label]["f1-score"] for label in C.LABELS}},
        "always_neutral_baseline": {"accuracy": baseline["test_accuracy"].mean(),
                                    "macro_f1": baseline["test_f1_macro"].mean()},
        "best_cv_macro_f1_by_cleanup": by_cleanup.to_dict(),
        "seconds_per_headline": speed,
        "model_size_mb": C.SMALL_MODEL_FILE.stat().st_size / 1e6,
        "top_words": top_words(model),
    }
    C.SMALL_INFO_JSON.write_text(json.dumps(info, indent=2), encoding="utf-8")

    print("\n=== For the paper ===")
    print("These scores measure agreement with the LLM, not accuracy against the hand labels.")
    print(json.dumps(info, indent=2))
    print(f"\nSaved {C.SMALL_MODEL_FILE.name}, {C.SMALL_LABELS_CSV.name} and {C.SMALL_INFO_JSON.name}")


if __name__ == "__main__":
    main()
