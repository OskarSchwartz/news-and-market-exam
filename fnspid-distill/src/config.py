"""Shared settings for the whole project. Change paths here, not in the scripts."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# --- Raw FNSPID files (download from https://huggingface.co/datasets/Zihan1004/FNSPID) ---
RAW_DIR = ROOT / "data" / "raw"
NEWS_CSV = RAW_DIR / "All_external.csv"          # 5.7 GB, 2009 to mid-2020
PRICE_DIR = RAW_DIR / "full_history"           # unzipped full_history.zip, one CSV per ticker
if not PRICE_DIR.exists():                     # kept on another drive on the home PC
    PRICE_DIR = Path("D:/fnspid/full_history")

# --- Outputs ---
OUT_DIR = ROOT / "data" / "processed"
CANDIDATES_CSV = OUT_DIR / "candidates.csv.gz"
SAMPLE_CSV = OUT_DIR / "sample_all.csv"           # train + test, with split column
TEST_SHEET_XLSX = OUT_DIR / "hand_labels_test.xlsx"

FIG_DIR = ROOT / "figures"                         # figures and tables for the paper (step 11)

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

# --- FinBERT (step 4b) ---
FINBERT_MODEL = "ProsusAI/finbert"
FINBERT_REVISION = "0bc2ac10dda6929bcb1f77ccc43c7ec5c424f031"   # exact version used
FINBERT_LABELS_CSV = OUT_DIR / "finbert_labels.csv"         # its labels for all 3,300 headlines
FINBERT_INFO_JSON = OUT_DIR / "finbert_info.json"           # exact model version and speed

# --- Scoring against the hand labels (step 4c) ---
SCORES_CSV = OUT_DIR / "scores_test.csv"                    # accuracy, macro-F1, speed per model
SCORES_JSON = OUT_DIR / "scores_test_details.json"          # confusion matrices, pairwise tests
PREDICTIONS_CSV = OUT_DIR / "test_predictions.csv"          # every label side by side, for reading errors
N_BOOTSTRAP = 10_000

# --- Relabelling check (how consistent are the hand labels?) ---
RELABEL_XLSX = OUT_DIR / "relabel_50.xlsx"
N_RELABEL = 50
RELABEL_JSON = OUT_DIR / "relabel_agreement.json"

# --- Next-day returns (step 5) ---
MARKET_TICKER = "SPY"             # S&P 500 fund, subtracted from every return
MAX_GAP_DAYS = 5                  # drop a headline if the next price is further away than this
CAP = 0.005                       # cap returns at the 0.5th and 99.5th percentiles
RETURNS_CSV = OUT_DIR / "returns_by_headline.csv"
RETURN_RESULTS_JSON = OUT_DIR / "return_results.json"

# --- Extra sample for the returns test (step 6) ---
N_EXTRA = 20_000                  # new headlines, none of them among the 3,300
EXTRA_CSV = OUT_DIR / "sample_extra.csv"
LLM_LABELS_EXTRA_CSV = OUT_DIR / "llm_labels_extra.csv"
FINBERT_LABELS_EXTRA_CSV = OUT_DIR / "finbert_labels_extra.csv"
RETURNS_EXTRA_CSV = OUT_DIR / "returns_by_headline_extra.csv"
RETURN_RESULTS_EXTRA_JSON = OUT_DIR / "return_results_extra.json"
