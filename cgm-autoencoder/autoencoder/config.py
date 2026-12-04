"""All constants for the GlucoBench autoencoder: paths, thresholds, seeds, model, training, figures."""
import os
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
GLUCOBENCH_ENV = "GLUCOBENCH_DIR"  # folder of the GlucoBench clone (read-only); its raw_data/ holds the CSVs
GLUCOBENCH_RAW_SUBDIR = "raw_data"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "autoencoder"
FIGURE_DIR = OUTPUT_DIR / "figures"
DAYS_NPZ = OUTPUT_DIR / "glucobench_days.npz"
DAY_INDEX_CSV = OUTPUT_DIR / "day_index.csv"
NORM_STATS_JSON = OUTPUT_DIR / "norm_stats.json"
PREP_SUMMARY_JSON = OUTPUT_DIR / "prep_summary.json"
TRAIN_LOG_CSV = OUTPUT_DIR / "train_log.csv"
TRAIN_SUMMARY_JSON = OUTPUT_DIR / "train_summary.json"
CHECKPOINT_PATH = OUTPUT_DIR / "ae_seed2026.pt"
LOSS_CURVE_PNG = FIGURE_DIR / "loss_curve.png"
RECONSTRUCTIONS_PNG = FIGURE_DIR / "reconstructions.png"

# Encoder variants. "primary" is the pre-registered encoder (all sources, Part A normalization).
# "hallbroll" is a sensitivity encoder without Colas (rebased Colas timestamps), same split,
# normalization recomputed from its own train subset. Output names get the suffix.
PRIMARY_VARIANT = "primary"
VARIANTS = {
    "primary": {"sources": ("colas", "hall", "broll"), "suffix": "", "label": "all sources"},
    "hallbroll": {"sources": ("hall", "broll"), "suffix": "_hallbroll", "label": "Hall and Broll only"},
}


def variant_path(path: Path, variant: str) -> Path:
    """Insert the variant suffix before the file extension."""
    return path.with_name(path.stem + VARIANTS[variant]["suffix"] + path.suffix)

# Sources: source label -> CSV file name. Non-T1D only; iglu.csv is the Broll dataset.
SOURCES = {"colas": "colas.csv", "hall": "hall.csv", "broll": "iglu.csv"}
EXCLUDED_T1D_FILES = ("weinstock.csv", "dubosson.csv")
RAW_COLUMNS = ["id", "time", "gl"]
TIME_FORMAT = "%Y-%m-%d %H:%M:%S"
ID_SEPARATOR = "_"

# Preprocessing
GL_MIN = 40.0  # mg/dL
GL_MAX = 400.0  # mg/dL
BIN_MINUTES = 15
MINUTES_PER_DAY = 24 * 60
SLOTS_PER_DAY = MINUTES_PER_DAY // BIN_MINUTES  # 96
MIN_OBSERVED_SLOTS = 68
SD_DDOF = 1  # sample SD for the normalization statistics
MISSING_FILL_VALUE = 0.0  # normalized value written into unobserved slots

# Split
SEED = 2026
VAL_FRACTION = 0.15

# Sanity check against expected counts
EXPECTED_PARTICIPANTS = 270
EXPECTED_DAYS = 785
EXPECTED_DAYS_BY_SOURCE = {"colas": 399, "hall": 341, "broll": 45}
SANITY_TOLERANCE = 0.05

# Model (pre-registered)
IN_CHANNELS = 2  # normalized glucose, mask
CONV_CHANNELS = (32, 64, 128)
KERNEL_SIZE = 5
STRIDE = 2
PADDING = 2
OUTPUT_PADDING = 1
LATENT_DIM = 32
OUT_CHANNELS = 1

# Training (pre-registered)
LR = 1e-3
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 128
MAX_EPOCHS = 200
PATIENCE = 20
DIVERGENCE_FACTOR = 10.0  # halt if train loss exceeds this multiple of the first epoch train loss
CUBLAS_WORKSPACE_CONFIG = ":4096:8"  # required by torch deterministic mode on CUDA

# Figures
FIG_DPI = 200
FIG_FONT_FAMILY = "sans-serif"
FIG_TITLE_WEIGHT = "bold"
FIG_FRAME_LINEWIDTH = 1.0
LOSS_FIGSIZE = (7, 4.5)
RECON_FIGSIZE = (13, 7)
RECON_GRID = (2, 3)
N_RECON_EXAMPLES = 6
RECON_MARKER_SIZE = 3
LINE_WIDTH = 1.4
BEST_EPOCH_LINESTYLE = "--"
MINUTES_PER_HOUR = 60
X_TICK_STEP_H = 4
SOURCE_DISPLAY = {"colas": "Colas", "hall": "Hall", "broll": "Broll"}
RECON_X_LABEL = "Hours from window start (h)"  # Colas timestamps are rebased, so not clock time
RECON_Y_LABEL = "Glucose (mg/dL)"
COLOR_OBSERVED = "#000000"
COLOR_RECON = "#5BBABA"
COLOR_TRAIN_LOSS = "#888888"
COLOR_VAL_LOSS = "#003366"
COLOR_AXIS_FRAME = "#000000"

# AI-READI embedding (read-only data; locations taken from paper1-clinical-profiles/config/paper1.yaml)
AIREADI_DATA_ENV = "AIREADI_DATA_DIR"
AIREADI_PARQUET = "enriched_multimodal/final_multimodal_dataset_20260515_184339.parquet"
AIREADI_PARQUET_SHA256 = "1ee72b66689d2a7afdbfda5297670b74182c36612c98940e189bcfad0c08e446"
AIREADI_SPLIT = "experiment_c_split_adapt6h_seed42/split_participants.csv"
AIREADI_COL_PID = "participant_id"
AIREADI_COL_TIME = "timestamp_local"
AIREADI_COL_GLUCOSE = "cgm_glucose_mean"
AIREADI_COL_TIMEZONE = "timezone"
AIREADI_COL_STUDY_GROUP = "participants_study_group"
AIREADI_STUDY_GROUP_TO_STRATUM = {
    "healthy": "healthy",
    "pre_diabetes_lifestyle_controlled": "pre_diabetes",
    "oral_medication_and_or_non_insulin_injectable_medication_controlled": "t2d_oral_non_insulin",
    "insulin_dependent": "insulin_dependent",
}
AIREADI_STRATA = ("healthy", "pre_diabetes", "t2d_oral_non_insulin", "insulin_dependent")
AIREADI_EXPECTED_STRATUM_N = {"healthy": 564, "pre_diabetes": 405, "t2d_oral_non_insulin": 458, "insulin_dependent": 164}
STRATUM_DISPLAY = {"healthy": "Healthy", "pre_diabetes": "Prediabetes",
                   "t2d_oral_non_insulin": "Non-insulin T2D", "insulin_dependent": "Insulin-treated T2D"}
MIN_VALID_DAYS = 5
EMBED_SD_DDOF = 1
DOMAIN_SHIFT_RATIO = 2.0
HIGH_CORRELATION = 0.7
IQR_QUANTILES = (0.25, 0.75)
SMALL_CELL_MAX = 4  # counts of 1 to 4 are shown as "<5" in printed reports (paper1 small-cell policy)
HASH_CHUNK_BYTES = 1 << 20

AIREADI_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "aireadi"
AIREADI_FIGURE_DIR = AIREADI_OUTPUT_DIR / "figures"
AIREADI_EMBEDDINGS_CSV = AIREADI_OUTPUT_DIR / "embeddings.csv"  # variant suffix added: embeddings_primary.csv
AIREADI_DAYS_CSV = AIREADI_OUTPUT_DIR / "aireadi_days.csv"
AIREADI_RECON_TABLE_CSV = AIREADI_OUTPUT_DIR / "reconstruction_by_stratum.csv"
AIREADI_SUMMARY_JSON = AIREADI_OUTPUT_DIR / "embed_summary.json"
AIREADI_RMSE_FIG = AIREADI_FIGURE_DIR / "reconstruction_rmse_by_stratum.png"
AIREADI_EXAMPLES_FIG = AIREADI_FIGURE_DIR / "example_days_by_stratum.png"
AIREADI_RMSE_FIGSIZE = (8, 4.8)
AIREADI_EXAMPLE_FIGSIZE = (11, 7)
AIREADI_EXAMPLE_GRID = (2, 2)
AIREADI_X_LABEL = "Time of day (h)"  # AI-READI days are clock-aligned in each participant's time zone
COLOR_ENCODER = {"primary": "#003366", "hallbroll": "#5BBABA"}
REFERENCE_LINESTYLE = "--"
BOX_WIDTH = 0.7


def embeddings_path(variant: str) -> Path:
    return AIREADI_EMBEDDINGS_CSV.with_name(f"{AIREADI_EMBEDDINGS_CSV.stem}_{variant}{AIREADI_EMBEDDINGS_CSV.suffix}")
ENCODER_DISPLAY = {"primary": "Primary (all sources)", "hallbroll": "Hall and Broll only"}


def env_dir(name: str) -> Path:
    """A data folder given by an environment variable (no machine-specific paths in the code)."""
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name}: see autoencoder/README.md")
    return Path(value).expanduser()


def glucobench_raw_dir() -> Path:
    return env_dir(GLUCOBENCH_ENV) / GLUCOBENCH_RAW_SUBDIR


def aireadi_data_dir() -> Path:
    return env_dir(AIREADI_DATA_ENV)
