"""All constants for the GRADE external validation (see cgm-autoencoder/PREREGISTRATION.md, section 11).

Code only lives in this repository. GRADE data and every output stay in WORK_DIR, outside any repository.
Pure Python so both environments (paper1-cgm for features, ssmcgm for the encoders) can import it.
"""
from pathlib import Path

# ---------- locations ----------
CGM_ROOT = Path("/home/myriamcharfeddine/CGM")
DATA_ROOT = CGM_ROOT / "Data"
GRADE_DIR = DATA_ROOT / "grade" / "data"                 # ready-to-use GRADE files (read-only)
GRADE_RAW_DIR = DATA_ROOT / "GRADE_V1"                   # raw release (read-only; annual.csv only)
WORK_DIR = DATA_ROOT / "grade_work"                      # every output, participant level included
MANIFEST = WORK_DIR / "MANIFEST.txt"                     # SHA-256 of the grade/ files, written in step 1
CGM_AUTOENCODER_DIR = CGM_ROOT / "cgm-autoencoder"       # imported read-only
PARTICIPANT_CSV = GRADE_DIR / "grade_participant.csv"
REPEATED_CSV = GRADE_DIR / "grade_repeated.csv"
READINGS_PARQUET = GRADE_DIR / "cgm_readings.parquet"
ANNUAL_CSV = GRADE_RAW_DIR / "Data" / "annual.csv"

# ---------- outputs (all in WORK_DIR) ----------
FILTER_COUNTS_CSV = WORK_DIR / "step2_filter_counts_by_arm.csv"
DAYS_NPZ = WORK_DIR / "step2_cgm_days.npz"
DAY_INDEX_CSV = WORK_DIR / "step2_cgm_day_index.csv"
FEATURES_CSV = WORK_DIR / "step2_handcrafted_features.csv"
EMBEDDINGS_CSV = WORK_DIR / "step2_embeddings_{variant}.csv"
DAY_RECON_CSV = WORK_DIR / "step2_day_reconstruction.csv"
RECON_TABLE_CSV = WORK_DIR / "step2_reconstruction_by_arm.csv"
CLINICAL_CSV = WORK_DIR / "step2_clinical.csv"
DATASET_PARQUET = WORK_DIR / "step2_analysis_dataset.parquet"
MISSINGNESS_CSV = WORK_DIR / "step2_missingness_by_arm.csv"
STEP2_SUMMARY_JSON = WORK_DIR / "step2_summary.json"

# ---------- identifiers and arms ----------
PID = "MPATID"
READ_DTYPE = {PID: str}
ARM = "trt"
ARMS = ("Glimepiride", "Liraglutide", "Sitagliptin", "Glargine")
PRIMARY_ARMS = ("Glimepiride", "Liraglutide", "Sitagliptin")
SECONDARY_ARMS = ("Glargine",)
POPULATION_PRIMARY, POPULATION_SECONDARY = "primary (three non-insulin arms)", "secondary (glargine)"

# ---------- CGM rules ----------
GL_MIN, GL_MAX = 40.0, 400.0
BIN_MINUTES = 15
SLOTS_PER_DAY = 96
MIN_OBSERVED_SLOTS = 68
MIN_VALID_DAYS = 5
SECONDS_PER_MINUTE = 60
MINUTES_PER_HOUR = 60
SECONDS_PER_HOUR = 3600.0
SECONDS_PER_DAY = 86400.0
DAYS_PER_YEAR = 365.25

# ---------- handcrafted features (Paper 1 set at 15 min sampling) ----------
FEATURE_WINDOW = "window_full"
SAMPLING_MIN = 15
MAGE_SHORT_MA = 2
MAGE_LONG_MA = 11
MIN_READINGS_FULL = 333
TIMEZONE_NO_CONVERSION = "UTC"   # GRADE wall-clock times are stored UTC-labelled; converting to UTC changes nothing
MAGE_SINE_EXPECTED, MAGE_SINE_TOLERANCE = 100.0, 5.0
F0_COLUMN = "mean_glucose"

# ---------- encoders (frozen; never retrained or tuned on GRADE) ----------
ENCODERS = {
    "primary": {"checkpoint": CGM_AUTOENCODER_DIR / "outputs" / "autoencoder" / "ae_seed2026.pt",
                "sha256": "e55959d5228719f52b38555cd902c1592879c2f8d497455e0655227217c4b870"},
    "hallbroll": {"checkpoint": CGM_AUTOENCODER_DIR / "outputs" / "autoencoder" / "ae_seed2026_hallbroll.pt",
                  "sha256": "4ba134b83413e5a692559ec2028e0ace865ab35a68c5018a4c6a3818d79351f2"},
}
LATENT_DIM = 32
EMBED_SD_DDOF = 1
DOMAIN_SHIFT_RATIO = 2.0
IQR_QUANTILES = (0.25, 0.75)
HASH_CHUNK_BYTES = 1 << 20

# ---------- labs and clinical variables ----------
LAB_WINDOW_DAYS = 60
CPEP_NMOL_TO_NGML = 3.021        # C-peptide nmol/L to ng/mL (Paper 1 uses ng/mL)
MIN_VALID_HDL = 0.0
ANNUAL_VISIT_COLUMN = "VISITNO"
WAIST_COLUMNS = ("G44WSTC1", "G44WSTC2", "G44WSTC3")
HIP_COLUMNS = ("G44HIPC1", "G44HIPC2", "G44HIPC3")
WHR_PLAUSIBLE = (0.5, 1.5)        # reported, not used to drop values

# The six profile inputs use Paper 1's column names so its functions apply unchanged; in GRADE they hold
# the values nearest CGM (see PREREGISTRATION.md section 11).
PROFILE_INPUTS = {
    "participants_age": "age_cgm",
    "bmi_baseline": "bmi_cgmvisit",
    "hba1c_percent_baseline": "hba1c_cgmvisit",
    "c_peptide_ngml_baseline": "cpep0_cgmvisit",      # converted from nmol/L
    "tg_hdl_ratio": None,                              # derived from grade_repeated within LAB_WINDOW_DAYS
    "waist_to_hip_ratio_baseline": None,               # derived from GRADE_V1 annual.csv (nearest G44 visit)
}
AHLQVIST_INPUTS = {          # all at baseline (month 0); GAD not measured in GRADE
    "ahlqvist_age_dx": "age_dx",
    "ahlqvist_bmi": "bmi_bl",
    "ahlqvist_hba1c": "hba1c_bl",
    "ahlqvist_homa_b_cp": "homa1_b_cp_bl",
    "ahlqvist_homa_ir_cp": "homa1_ir_cp_bl",
}
TARGETS = ("target_bmi", "target_log_tg", "target_hdl", "target_log_tg_hdl", "target_cpeptide", "target_hba1c")
SANITY_TARGETS = ("target_hba1c",)

# ---------- later steps (pre-registered; not used in step 2) ----------
CV_SEEDS = tuple(range(2026, 2046))
N_FOLDS = 5
PROFILE_K = 3
AHLQVIST_K = 4
