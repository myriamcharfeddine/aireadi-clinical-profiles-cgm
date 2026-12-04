"""All constants for the GlucoBench autoencoder: paths, thresholds, seeds, model, training, figures."""
from pathlib import Path

# Paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]
GLUCOBENCH_RAW_DIR = Path("/home/myriamcharfeddine/CGM/Data/GlucoBench-main/raw_data")  # read-only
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
