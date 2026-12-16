"""Shared settings for the whole project. Change paths here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Raw FNSPID files (download from https://huggingface.co/datasets/Zihan1004/FNSPID) ---
RAW_DIR = ROOT / "data" / "raw"
NEWS_CSV = RAW_DIR / "All_external.csv"          # 5.7 GB, 2009 to mid-2020
PRICE_DIR = RAW_DIR / "full_history"           # unzipped full_history.zip, one CSV per ticker

# --- Outputs ---
OUT_DIR = ROOT / "data" / "processed"
CANDIDATES_CSV = OUT_DIR / "candidates.csv.gz"
SAMPLE_CSV = OUT_DIR / "sample_all.csv"           # train + test, with split column
TEST_SHEET_XLSX = OUT_DIR / "hand_labels_test.xlsx"

# --- Sampling design ---
SEED = 42
YEAR_MIN, YEAR_MAX = 2015, 2019   # pre-COVID, well-covered years, clear of the 2020 file switch
N_TRAIN = 3000                    # labelled by the LLM, used to train the small model
N_TEST = 300                      # labelled by hand (and by every model) for evaluation
CHUNK_ROWS = 200_000

LABELS = ["positive", "neutral", "negative"]

# --- LLM labelling (step 3) ---
OLLAMA_URL = "http://127.0.0.1:11434"
LLM_MODEL = "qwen3:8b"
LLM_OPTIONS = {"temperature": 0, "seed": SEED, "num_ctx": 2048, "num_predict": 50}
LLM_TRIAL_XLSX = OUT_DIR / "llm_trial.xlsx"       # trial on training headlines, checked by hand
LLM_LABELS_CSV = OUT_DIR / "llm_labels.csv"       # one label per headline, with timing
LLM_INFO_JSON = OUT_DIR / "llm_run_info.json"     # exact model version, settings and prompt

# --- Small model trained on the LLM labels (step 4) ---
SMALL_MODEL_FILE = OUT_DIR / "small_model.joblib"           # the trained model
SMALL_LABELS_CSV = OUT_DIR / "small_model_labels.csv"       # its labels for the 300 test headlines
SMALL_INFO_JSON = OUT_DIR / "small_model_info.json"         # chosen settings, training scores, speed
