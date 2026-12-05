"""08 AI-READI cohort eligibility: from the 1,892 processed participants to the 1,591 in the split file (review Part A).

The split file (experiment_c_split_adapt6h_seed42/split_participants.csv) keeps every participant of
enriched_multimodal/cohort.csv (its metadata: 1,591 retained, 0 excluded). cohort.csv was written by the
forecasting pipeline's cohort selection (SSM-CGM/Preprocessing/cohort_selection.py), which is imported here
read-only and replayed stage by stage on the same parquet:
  1. recording span (first to last 5-minute row of any modality) >= 108 h;
  2. boundary trimming: leading and trailing rows dropped while the 1-hour rolling share of rows missing CGM,
     heart rate, respiration or steps is >= 20%, then the 108 h floor applied again;
  3. gap segmentation: records split at gaps > 30 min in CGM or > 60 min in heart rate, respiration or steps;
     a participant needs at least one segment of >= 49 h (588 rows).
Stages 2 and 3 also require wearable data. A counterfactual replay with CGM as the only modality counts the
participants removed by the wearable requirement alone. Aggregate counts only (1 to 4 shown as <5).
Inputs:   AI-READI parquet, participant_static_features, cohort.csv, the split file and its metadata.
Outputs:  results/paper_additions/cohort_eligibility.csv and .tex; cohort_eligibility_methods.tex;
          results/numbers/08_cohort_eligibility.json.
"""
from __future__ import annotations

import contextlib
import importlib
import io as stdio
import json
import os
import sys
import types
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
import yaml

from cgmprofiles import io
from cgmprofiles.config import REPO_ROOT, data_dir, data_path, get_config, results_dir
from cgmprofiles.disclosure import masked_count
from cgmprofiles.report import Timer, write_numbers
from cgmprofiles.tables import simple_latex

CFG = get_config()
RC = yaml.safe_load((REPO_ROOT / "config" / "review_additions.yaml").read_text())
CS = RC["cohort_selection"]
OUT = results_dir(RC["outputs"]["folder"])
LABELS = CFG.labels.strata_short.raw


def check(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"Stop: {message}")


def selection_module():
    root = os.environ.get(CS["root_env"])
    check(bool(root), f"set {CS['root_env']} to the folder that holds SSM-CGM/")
    sys.path.insert(0, str(Path(root).expanduser() / CS["module_dir"]))
    try:
        importlib.import_module("tqdm")
    except ModuleNotFoundError:  # progress bars only; the paper1 environment does not ship tqdm
        sys.modules["tqdm"] = types.SimpleNamespace(tqdm=lambda iterable, **_: iterable)
    return importlib.import_module(CS["module_name"])


def load_timeseries(cs) -> pd.DataFrame:
    """The parquet columns the selection uses, indexed by time as in cohort_selection._load_timeseries."""
    columns = [io.PID, io.TIMESTAMP, *cs.CORE_COLS.values()]
    df = pq.read_table(data_path("parquet"), columns=columns).to_pandas()
    df[io.TIMESTAMP] = pd.to_datetime(df[io.TIMESTAMP])
    df = df.set_index(io.TIMESTAMP)
    if df.index.tz is None:
        df.index = df.index.tz_localize("UTC")
    df[io.PID] = df[io.PID].astype(str)
    return df


def replay(cs, df: pd.DataFrame, meta: pd.DataFrame) -> dict[str, set]:
    """Participants left after each stage (stage output printed by the module is silenced)."""
    with contextlib.redirect_stdout(stdio.StringIO()), contextlib.redirect_stderr(stdio.StringIO()):
        s1, raw = cs.stage1_duration_floor(df, meta, float(cs.MIN_DURATION_H))
        trim, df_trimmed, _ = cs.stage1_trim(df, s1)
        s2, _, _ = cs.stage1_segment(df_trimmed, trim)
    ids = lambda frame: set(frame[io.PID].astype(str))  # noqa: E731
    return {"raw": ids(raw), "after_duration_floor": ids(s1), "after_trim": ids(trim), "after_segmentation": ids(s2)}


@contextlib.contextmanager
def only_modalities(cs, keys: list[str]):
    old_cols, old_bins = cs.CORE_COLS, cs.GAP_THRESHOLDS_BINS
    cs.CORE_COLS = {k: v for k, v in old_cols.items() if k in keys}
    try:
        yield
    finally:
        cs.CORE_COLS, cs.GAP_THRESHOLDS_BINS = old_cols, old_bins


def in_words(strata: pd.Series) -> str:
    """'564 healthy, 405 with prediabetes, ... and 164 with type 2 diabetes treated with insulin'."""
    parts = [f"{masked_count(int((strata == s).sum()))} {'' if s == io.STRATA[0] else 'with '}{CFG.labels.strata_long[s]}" for s in io.STRATA]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def main() -> None:
    timer = Timer()
    cs = selection_module()
    df = load_timeseries(cs)
    meta = cs.build_meta(cs._load_static_features(data_dir() / CS["static_features"]))
    stages = replay(cs, df, meta)
    for stage, n in CS["expected"].items():
        check(len(stages[stage]) == n, f"{stage}: {len(stages[stage])} participants, expected {n}")
    split = io.load_split()
    cohort_csv = pd.read_csv(data_dir() / CS["cohort_csv"], dtype={io.PID: str})
    split_meta = json.loads((data_dir() / CS["split_metadata"]).read_text())
    check(stages["after_segmentation"] == set(split[io.PID]) == set(cohort_csv[io.PID]), "replayed cohort differs from cohort.csv or the split file")
    check(split_meta["counts"]["n_excluded"] == 0 and split_meta["counts"]["n_retained"] == len(split), "split metadata reports exclusions")

    wearable = cs.CORE_COLS
    has_wearable = df.groupby(io.PID)[[wearable[k] for k in CS["wearable_modalities"]]].apply(lambda g: g.notna().any().any())
    with only_modalities(cs, [CS["cgm_modality"]]):
        cgm_only = replay(cs, df, meta)

    stratum = pd.Series(io.load_clinical_frame().set_index(io.PID)["canonical_stratum"])
    check(set(stages["raw"]) <= set(stratum.index), "participants without a study group")
    steps = [("raw", "Processed in the multimodal parquet", "All participants with any CGM or wearable row"),
             ("after_duration_floor", "Recording span ≥ 108 h", "First to last 5-minute row of any modality (48 h context + 48 h adaptation + 12 h evaluation)"),
             ("after_trim", "Still ≥ 108 h after boundary trimming",
              "Leading and trailing rows dropped while ≥ 20% of the rows in a 1-hour rolling window miss CGM, heart rate, respiration or steps"),
             ("after_segmentation", "At least one gap-free segment ≥ 49 h",
              "Split at gaps > 30 min (CGM) or > 60 min (heart rate, respiration, steps); segment ≥ 588 rows (48 h context + 1 h target)")]
    rows, previous = [], None
    for key, criterion, rule in steps:
        ids = stages[key]
        row = {"step": criterion, "rule": rule, "n_remaining": len(ids), "n_removed": "" if previous is None else len(previous - ids)}
        for s in io.STRATA:
            in_s = {p for p in ids if stratum[p] == s}
            row[f"n_{s}"] = masked_count(len(in_s))
            if previous is not None:
                row[f"removed_{s}"] = masked_count(len({p for p in previous - ids if stratum[p] == s}))
        rows.append(row)
        previous = ids
    rows.append({"step": "Split file (train, validation, test)", "rule": "Every retained participant has at least one 48 h to 1 h forecast window; none excluded",
                 "n_remaining": len(split), "n_removed": 0, **{f"n_{s}": masked_count(int((split[io.PID].map(stratum) == s).sum())) for s in io.STRATA},
                 **{f"removed_{s}": "0" for s in io.STRATA}})
    table = pd.DataFrame(rows).fillna("")
    table.to_csv(OUT / f"{CS['table_name']}.csv", index=False)

    wearable_removed = cgm_only["after_segmentation"] - stages["after_segmentation"]
    no_wearable = set(has_wearable.index[~has_wearable.to_numpy()])
    removed_total = len(stages["raw"]) - len(stages["after_segmentation"])
    numbers = {"stages": {k: len(v) for k, v in stages.items()}, "cgm_only_stages": {k: len(v) for k, v in cgm_only.items()},
               "removed_by_wearable_requirement": len(wearable_removed),
               "removed_by_wearable_requirement_by_stratum": {s: masked_count(len({p for p in wearable_removed if stratum[p] == s})) for s in io.STRATA},
               "no_wearable_data_at_all": masked_count(len(no_wearable)),
               "no_wearable_data_removed": masked_count(len(no_wearable - stages["after_segmentation"])),
               "removed_total": removed_total, "split_counts": split["split"].value_counts().to_dict(), "runtime_s": timer.seconds()}

    shown = table.copy()
    shown.columns = ["Step", "Rule", "n", "Removed", *[f"{LABELS[s]}" for s in io.STRATA], *[f"Removed, {LABELS[s]}" for s in io.STRATA]]
    shown = shown[["Step", "n", "Removed", *[LABELS[s] for s in io.STRATA]]].astype(str)
    footnote = (f"Cohort selection of the forecasting pipeline (cohort_selection.py), replayed on the same parquet. Steps 2 and 3 use CGM, heart rate, "
                f"respiration and steps; with CGM as the only modality, {len(cgm_only['after_segmentation']):,} participants would pass, so "
                f"{len(wearable_removed)} were removed by the wearable-data requirement alone. Counts of 1 to 4 are shown as <5.")
    tex = simple_latex(shown, "AI-READI cohort eligibility, from processed participants to the analysis cohort.", "tab:cohort-eligibility", footnote,
                       "l" + "r" * (shown.shape[1] - 1))
    (OUT / f"{CS['table_name']}.tex").write_text(tex.replace("≥", r"$\geq$").replace(">", "$>$"))

    n = numbers["stages"]
    sentences = (
        f"Of the {n['raw']:,} AI-READI participants with processed CGM and wearable data, we kept those whose recording spanned at least 108 h "
        f"(n = {n['after_duration_floor']:,}), still did so after recording edges with at least 20\\% missing CGM, heart rate, respiration or step "
        f"data in a 1-hour window were trimmed (n = {n['after_trim']:,}), and had at least one segment of 49 h or more without a CGM gap longer than "
        f"30 min or a wearable gap longer than 60 min (n = {n['after_segmentation']:,}). "
        f"These criteria come from the forecasting pipeline that produced the participant split; "
        f"{len(wearable_removed)} of the {removed_total} exclusions were due to the wearable-data requirement alone, and the analysis cohort comprised "
        f"{n['after_segmentation']:,} participants ({in_words(split[io.PID].map(stratum))}).\n")
    (OUT / f"{CS['sentences_name']}.tex").write_text(sentences)
    write_numbers("08_cohort_eligibility", numbers)
    with pd.option_context("display.width", 250, "display.max_colwidth", 60):
        print(table.drop(columns="rule").to_string(index=False))
    print(json.dumps({k: v for k, v in numbers.items() if k != "stages"}, indent=1))
    print(sentences)
    print(f"08 done in {timer.seconds()} s")


if __name__ == "__main__":
    main()
