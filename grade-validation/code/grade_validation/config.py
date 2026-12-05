"""All constants for the GRADE external validation (see cgm-autoencoder/PREREGISTRATION.md, section 11).

Code only lives in this repository. GRADE data and every output stay in WORK_DIR, outside any repository.
Pure Python so both environments (paper1-cgm for features, ssmcgm for the encoders) can import it.
"""
import os
from pathlib import Path

# ---------- locations ----------
CGM_ROOT_ENV = "CGM_ROOT"   # folder holding Data/, cgm-autoencoder/ and paper1-clinical-profiles/
if not os.environ.get(CGM_ROOT_ENV):
    raise RuntimeError(f"Set {CGM_ROOT_ENV} to the folder that holds Data/, cgm-autoencoder/ and paper1-clinical-profiles/")
CGM_ROOT = Path(os.environ[CGM_ROOT_ENV]).expanduser()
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

# ---------- step 3: pre-registered comparison (outputs in STEP3_DIR) ----------
STEP3_DIR = WORK_DIR / "step3"
PAPER1_DIR = CGM_ROOT / "paper1-clinical-profiles"
PAPER1_ANALYSES_DIR = PAPER1_DIR / "analyses"
PAPER1_MODULE_07 = "07_cgm_embedding_comparison"       # imported read-only for fold_matrices, fit_ridge and grids
AIREADI_REPEATED_CONTRASTS = PAPER1_DIR / "results" / "aggregate" / "embedding_comparison_repeated_cv_contrasts.csv"
AIREADI_REPEATED_FEATURE_SETS = PAPER1_DIR / "results" / "aggregate" / "embedding_comparison_repeated_cv_feature_sets.csv"
PAPER1_PROFILE_STRATUM = "t2d_oral_non_insulin"         # Paper 1 recipe settings used: iterative imputation, k = 3
SIX_INPUTS = tuple(PROFILE_INPUTS)
FIVE_INPUTS = tuple(c for c in PROFILE_INPUTS if c != "waist_to_hip_ratio_baseline")
AHLQVIST_COLUMNS = tuple(AHLQVIST_INPUTS)
ANALYSES = {   # name: population, inputs, k, complete cases only
    "primary_c1c3": {"arms": PRIMARY_ARMS, "inputs": SIX_INPUTS, "k": PROFILE_K, "complete_cases": False},
    "glargine_c1c3": {"arms": SECONDARY_ARMS, "inputs": SIX_INPUTS, "k": PROFILE_K, "complete_cases": False},
    "sens_no_whr": {"arms": PRIMARY_ARMS, "inputs": FIVE_INPUTS, "k": PROFILE_K, "complete_cases": False},
    "sens_complete_cases": {"arms": PRIMARY_ARMS, "inputs": SIX_INPUTS, "k": PROFILE_K, "complete_cases": True},
    "secondary_ahlqvist": {"arms": PRIMARY_ARMS, "inputs": AHLQVIST_COLUMNS, "k": AHLQVIST_K, "complete_cases": False},
}
CONTINUOUS_ANALYSIS = "secondary_continuous"           # primary arms, folds of primary_c1c3
CONTINUOUS_TARGETS = {"target_bmi": "none", "target_log_tg": "none", "target_hdl": "none",
                      "target_log_tg_hdl": "none", "target_cpeptide": "log", "target_hba1c": "none"}
CONTINUOUS_LABELS = {"target_bmi": "BMI", "target_log_tg": "log TG", "target_hdl": "HDL", "target_log_tg_hdl": "log TG/HDL",
                     "target_cpeptide": "log C-peptide", "target_hba1c": "HbA1c (sanity)"}
CONTRASTS = (("F2", "F1"), ("F3", "F1"), ("F2", "F0"), ("F2_hallbroll", "F1"), ("F3_hallbroll", "F1"), ("F2_hallbroll", "F0"))
BA_GAIN, R2_GAIN = 0.03, 0.02          # section 6 thresholds
REPORT_GAIN = 0.03                     # share-of-repeats threshold requested for every analysis
PERCENTILES = (2.5, 50.0, 97.5)
FEATURE_PREFIX_F1 = "f1_"
FEATURE_PREFIX_F2 = "f2_{variant}_"
THREADS_PER_PROCESS = "2"

# ---------- step 3b: replication of Paper 1 core claims (outputs in STEP3B_DIR) ----------
STEP3B_DIR = WORK_DIR / "step3b"
POPULATIONS_3B = {"primary": {"arms": PRIMARY_ARMS, "paper1_stratum": "t2d_oral_non_insulin"},
                  "glargine": {"arms": SECONDARY_ARMS, "paper1_stratum": "insulin_dependent"}}   # both: k = 3, iterative imputation
PAPER1_TRAIN_N, PAPER1_COHORT_N = 1131, 1591                                     # Paper 1 split file
TRAIN_FRACTION = PAPER1_TRAIN_N / PAPER1_COHORT_N
TRAIN_SEED = 2026
SEX_COLUMN = "sex"
FEMALE_VALUE = "Female"
TEMPORAL_DESIGN = "days3"
PREDICTION_JOBS = 3
SMALL_MAX = 4
MASK_SMALL, MASK_COMPLEMENT = "<5", "NR"
AIREADI_AGG = PAPER1_DIR / "results" / "aggregate"
AIREADI_NUMBERS = PAPER1_DIR / "results" / "numbers"

# ---------- paper outputs (figures and tables, aggregate only; outputs in PAPER_DIR) ----------
PAPER_DIR = WORK_DIR / "paper"
AIREADI_PROFILE_LABELS = PAPER1_DIR / "restricted" / "profile_labels.parquet"   # read only to compute aggregate centroids
AIREADI_PRIMARY_STRATUM = "t2d_oral_non_insulin"
AIREADI_REPEATED_PER_REPEAT = PAPER1_DIR / "results" / "aggregate" / "embedding_comparison_repeated_cv_per_repeat.csv"
AIREADI_PREREGISTERED_SEED = 2026
FIG_DPI = 300
FIG_FONT = "sans-serif"
FIG_TITLE_WEIGHT = "bold"
COLOR_AIREADI = "#003366"
COLOR_GRADE = "#5BBABA"
COLOR_STAR = "#FF0000"
COLOR_ZERO = "#000000"
COLOR_REFERENCE = "#888888"
COLOR_FRAME = "#000000"
FRAME_LINEWIDTH = 1.0
FIG4_SIZE = (8.4, 5.4)
FIG5_SIZE = (12.0, 8.6)
STRIP_OFFSET = 0.18
JITTER_HALF_WIDTH = 0.06
JITTER_SEED = 2026
POINT_SIZE = 26
POINT_ALPHA = 0.75
MEDIAN_HALF_WIDTH = 0.09
MEDIAN_LINEWIDTH = 2.6
STAR_SIZE = 240
CI_OFFSET = 0.12
CI_CAPSIZE = 3
CI_MARKER_SIZE = 7
Y_HEADROOM_FRACTION = 0.38
Y_FOOT_FRACTION = 0.06
FIG5_LABEL_WRAP = 16

# ---------- December review additions (scripts/07_review_additions.py; PREREGISTRATION.md rows of 2026-12-05 after review) ----------
REVIEW_DIR = WORK_DIR / "review"
REVIEW_SETS = ("F0", "F1a", "F1", "F2", "F3", "F3a")           # F1a device-report metrics, F3a = F1a + F2
REVIEW_PAPER1_MODULE_07E = "07e_embedding_comparison_by_stratum"   # device-report preprocessing and classifier, imported read-only
REVIEW_CONTRASTS = (("F3", "F1"), ("F3a", "F1a"), ("F2", "F1"), ("F2", "F0"))
TBR_SEVERE_MGDL = 54.0                                          # TBR < 54 mg/dL over all valid 15-minute readings of the full record
TBR_SEVERE_COLUMN = "tbr_54_pct"
REVIEW_CHECK_TOLERANCE = 1e-9                                   # recomputed TBR < 70 and step 3 per-fold values must match
ARM_MIN_ANALYZABLE_N = 200                                      # continuous targets reported per arm only at or above this n
REVIEW_JOBS = 10
REVIEW_THREADS = "1"
CORE_REPLICATION = {   # statistic in claims_statistics.csv or reverse_clinical_eta.csv: label
    "reverse ARI": "ARI, CGM groups vs profiles",
    "eta hba1c_percent_baseline": "HbA1c eta squared across CGM groups",
    "R2 CGM to hba1c_percent_baseline": "R² CGM features to HbA1c",
    "gain HbA1c plus CGM over HbA1c: macro_auroc": "Macro AUROC gain, HbA1c + CGM over HbA1c",
}
PAPER1_PAPER_RESULTS = PAPER1_DIR / "grade-validation" / "results"   # aggregate copies shared with the paper repository
