#!/usr/bin/env python
# coding: utf-8

"""
Bootstrap analysis for SCZ thalamus-prefrontal connectivity.

For each pipeline family, this script computes Fisher-z mean connectivity between 
thalamus and prefrontal cortical parcels, 
and bootstraps k repetitions per subject with replacement.

Outputs for each pipeline:
  - difference: mean_SCHZ_z - mean_CONTROL_z
  - cohen's_d: calculated on Z-transformed values
  - p_value: Welch t-test on Z-transformed values, output as -log10(p)

Summary statistics use robust SD = IQR / 1.349, matching the AD bootstrap.
"""

from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import math
import os
import re

import numpy as np
import pandas as pd
from scipy import stats


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_SEARCH_ROOT = os.path.join(SCRIPT_DIR, "input", "all_tsv")
DEFAULT_OUTPUT_ROOT = "output/bootstrap"
EXPECTED_N_PIPELINES = 25
K_VALUES = [1, 2, 5, 10, 20, 50, 100]
N_BOOTSTRAPS = 1000
N_CORES = 25
NETWORK_LABEL = "thalamus_prefrontal"
VALUE_COL = f"{NETWORK_LABEL}_fc_z"

PARTICIPANTS_FP = os.path.join(SCRIPT_DIR, "participants.tsv")
ATLAS_FP = os.path.join(SCRIPT_DIR, "atlas-Schaefer2018Combined_dseg.tsv")

PIPELINES = [
    (1,  "GSR",                          {"GSR"}),
    (2,  "Wang2023ACompCor",             {"Motion", "CompCor"}),
    (3,  "Wang2023ACompCorGSR",          {"Motion", "CompCor", "GSR"}),
    (4,  "Wang2023Scrubbing",            {"Motion", "Scrubbing"}),
    (5,  "Wang2023ScrubbingGSR",         {"Motion", "Scrubbing", "GSR"}),
    (6,  "Wang2023Simple",               {"Motion"}),
    (7,  "Wang2023SimpleGSR",            {"Motion", "GSR"}),
    (8,  "aCompCor",                     {"CompCor"}),
    (9,  "baseline",                     set()),
    (10, "cCompCor",                     {"CompCor"}),
    (11, "everything",                   {"icaAroma", "Motion", "CompCor", "GSR", "Scrubbing"}),
    (12, "icaAroma",                     {"icaAroma"}),
    (13, "icaAromaACompCor",             {"icaAroma", "CompCor"}),
    (14, "icaAromaCCompCor",             {"icaAroma", "CompCor"}),
    (15, "icaAromaGSR",                  {"icaAroma", "GSR"}),
    (16, "icaAromaMotionParameters",     {"icaAroma", "Motion"}),
    (17, "icaAromaMotionParameters6",    {"icaAroma", "Motion"}),
    (18, "icaAromaMotionParametersGSR",  {"icaAroma", "Motion", "GSR"}),
    (19, "icaAromaScrubbing",            {"icaAroma", "Scrubbing"}),
    (20, "icaAromaScrubbingGSR",         {"icaAroma", "Scrubbing", "GSR"}),
    (21, "motionParameters",             {"Motion"}),
    (22, "motionParameters6",            {"Motion"}),
    (23, "motionParametersGSR",          {"Motion", "GSR"}),
    (24, "motionParametersScrubbing",    {"Motion", "Scrubbing"}),
    (25, "motionParametersScrubbingGSR", {"Motion", "Scrubbing", "GSR"}),
]

COMPONENT_COLORS = {
    "GSR": "#FFB703",
    "Motion": "#3A86FF",
    "icaAroma": "#06D6A0",
    "CompCor": "#E63946",
    "Scrubbing": "#8338EC",
}

PIPELINE_COMPONENTS = {name: comps for _, name, comps in PIPELINES}
PIPELINE_ORDER = [name for _, name, _ in PIPELINES]
BASELINE_COLOR = "#6E6E6E"
FALLBACK_COLOR = "#4D4D4D"


def hex_to_rgb01(hex_color):
    hex_color = hex_color.lstrip("#")
    return np.array([int(hex_color[i:i + 2], 16) for i in (0, 2, 4)]) / 255.0


def rgb01_to_hex(rgb):
    vals = np.clip(np.round(np.array(rgb) * 255), 0, 255).astype(int)
    return "#" + "".join(f"{v:02X}" for v in vals)


def find_pipeline_prefixes(search_root):
    pattern = os.path.join(search_root, "pipeline-*_repetition-*")
    repetition_dirs = [d for d in glob.glob(pattern) if os.path.isdir(d)]
    pipelines = set()

    for repetition_dir in repetition_dirs:
        dirname = os.path.basename(repetition_dir)
        pipeline = re.sub(r"_repetition-[0-9]+$", "", dirname)
        if pipeline != dirname:
            pipelines.add(pipeline)

    return sorted(pipelines)


def extract_rep_num(path):
    m = re.search(r"_repetition-(\d+)$", os.path.basename(path))
    return int(m.group(1)) if m else np.nan


def get_repetition_dirs(search_root, pipeline_prefix):
    all_dirs = [
        d
        for d in glob.glob(os.path.join(search_root, f"{pipeline_prefix}_repetition-*"))
        if os.path.isdir(d)
    ]
    return sorted(all_dirs, key=extract_rep_num)


def find_subject_tsv(subject_id, repetition_dir):
    pattern = os.path.join(repetition_dir, f"sub-{subject_id}*.tsv")
    hits = glob.glob(pattern)
    if len(hits) == 0:
        return None
    return hits[0]


def read_matrix(fp):
    if fp is None or not os.path.exists(fp):
        return None
    try:
        return pd.read_csv(fp, sep="\t", header=None).to_numpy(dtype=float)
    except Exception as e:
        print(f"Error reading matrix from {fp}: {e}")
        return None


def get_between_block(subject_id, repetition_dir, nodes_a, nodes_b):
    fp = find_subject_tsv(subject_id, repetition_dir)
    mat = read_matrix(fp)
    if mat is None:
        return None

    idx_a = np.array(nodes_a, dtype=int) - 1
    idx_b = np.array(nodes_b, dtype=int) - 1
    needed = max(idx_a.max(), idx_b.max())

    if needed >= mat.shape[0] or needed >= mat.shape[1]:
        return None

    return mat[np.ix_(idx_a, idx_b)]


def mean_between_conn_z(m):
    if m is None:
        return np.nan
    vals = np.asarray(m, dtype=float).ravel()
    vals = np.clip(vals, -0.999999, 0.999999)
    return np.nanmean(np.arctanh(vals))


def cohens_d(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    nx = len(x)
    ny = len(y)
    if nx < 2 or ny < 2:
        return np.nan

    sx = np.std(x, ddof=1)
    sy = np.std(y, ddof=1)
    pooled_sd = np.sqrt(((nx - 1) * sx**2 + (ny - 1) * sy**2) / (nx + ny - 2))
    if pooled_sd == 0:
        return np.nan

    return (np.mean(x) - np.mean(y)) / pooled_sd


def welch_ttest_pvalue(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]

    if len(x) < 2 or len(y) < 2:
        return np.nan

    _, p_val = stats.ttest_ind(x, y, equal_var=False)
    return p_val


def log10_pvalue(pval):
    if np.isnan(pval) or pval == 0:
        return np.nan
    if pval < 1e-10:
        pval = 1e-10
    return -np.log10(pval)


def bootstrap_effect_once(wide_df, group_map, k, rng):
    subject_means = []

    for sid in wide_df.index:
        vals = wide_df.loc[sid].dropna().to_numpy()
        if len(vals) == 0:
            continue

        sampled = rng.choice(vals, size=k, replace=True)
        subject_means.append(
            {
                "id": sid,
                "group": group_map[sid],
                "mu_k": sampled.mean(),
            }
        )

    out = pd.DataFrame(subject_means)
    if out.empty:
        return np.nan, np.nan, np.nan

    schz_vals = out.loc[out["group"] == "SCHZ", "mu_k"].to_numpy()
    control_vals = out.loc[out["group"] == "CONTROL", "mu_k"].to_numpy()

    diff = np.nanmean(schz_vals) - np.nanmean(control_vals)
    d = cohens_d(schz_vals, control_vals)
    pval = welch_ttest_pvalue(schz_vals, control_vals)
    pval_log10 = log10_pvalue(pval)

    return diff, d, pval_log10


def collect_thalamus_prefrontal_fc(
    pipeline_prefix,
    repetition_dirs,
    all_subjects,
    group_map,
    thalamus_nodes,
    prefrontal_nodes,
):
    rows = []

    for repetition_dir in repetition_dirs:
        rep_name = os.path.basename(repetition_dir)
        rep_num = extract_rep_num(repetition_dir)

        for subject_id in all_subjects:
            block = get_between_block(subject_id, repetition_dir, thalamus_nodes, prefrontal_nodes)
            value_z = mean_between_conn_z(block)

            rows.append(
                {
                    "pipeline": pipeline_prefix,
                    "repetition_dir": rep_name,
                    "repetition": rep_num,
                    "id": subject_id,
                    "group": group_map[subject_id],
                    VALUE_COL: value_z,
                }
            )

    return pd.DataFrame(rows)


def compute_reference_effects(wide, group_map):
    subject_mean_all = wide.mean(axis=1, skipna=True)

    ref_df = pd.DataFrame(
        {
            "id": subject_mean_all.index,
            "group": [group_map[s] for s in subject_mean_all.index],
            "mean_all": subject_mean_all.values,
        }
    ).dropna()

    schz_ref = ref_df.loc[ref_df["group"] == "SCHZ", "mean_all"]
    control_ref = ref_df.loc[ref_df["group"] == "CONTROL", "mean_all"]

    ref_diff = schz_ref.mean() - control_ref.mean()
    ref_d = cohens_d(schz_ref, control_ref)
    ref_pval = welch_ttest_pvalue(schz_ref, control_ref)
    ref_pval_log10 = log10_pvalue(ref_pval)

    return ref_diff, ref_d, ref_pval_log10, ref_df


def run_bootstrap(wide, group_map, k_values, n_bootstraps, seed):
    rows = []
    rng = np.random.default_rng(seed)

    for k in k_values:
        print(f"  Running {n_bootstraps} bootstraps for k={k}")
        for b in range(n_bootstraps):
            diff_k, d_k, pval_log10_k = bootstrap_effect_once(wide, group_map, k=k, rng=rng)
            rows.append(
                {
                    "k": k,
                    "bootstrap": b + 1,
                    "diff_k": diff_k,
                    "d_k": d_k,
                    "pval_log10_k": pval_log10_k,
                }
            )

    return pd.DataFrame(rows)


def robust_summary_from_series(x):
    x = pd.Series(x).dropna()
    if x.empty:
        return pd.Series(
            {
                "n": 0,
                "q1": np.nan,
                "median": np.nan,
                "q3": np.nan,
                "iqr": np.nan,
                "robust_sd": np.nan,
            }
        )

    q1 = x.quantile(0.25)
    median = x.quantile(0.50)
    q3 = x.quantile(0.75)
    iqr = q3 - q1
    robust_sd = iqr / 1.349

    return pd.Series(
        {
            "n": int(x.shape[0]),
            "q1": q1,
            "median": median,
            "q3": q3,
            "iqr": iqr,
            "robust_sd": robust_sd,
        }
    )


def summarize_bootstrap(boot_df, pipeline_prefix):
    diff_summary = (
        boot_df.groupby("k")["diff_k"]
        .apply(robust_summary_from_series)
        .unstack()
        .reset_index()
        .rename(
            columns={
                "n": "n_diff",
                "q1": "q1_diff",
                "median": "median_diff",
                "q3": "q3_diff",
                "iqr": "iqr_diff",
                "robust_sd": "robust_sd_diff",
            }
        )
    )

    d_summary = (
        boot_df.groupby("k")["d_k"]
        .apply(robust_summary_from_series)
        .unstack()
        .reset_index()
        .rename(
            columns={
                "n": "n_d",
                "q1": "q1_d",
                "median": "median_d",
                "q3": "q3_d",
                "iqr": "iqr_d",
                "robust_sd": "robust_sd_d",
            }
        )
    )

    pval_summary = (
        boot_df.groupby("k")["pval_log10_k"]
        .apply(robust_summary_from_series)
        .unstack()
        .reset_index()
        .rename(
            columns={
                "n": "n_pval",
                "q1": "q1_pval",
                "median": "median_pval",
                "q3": "q3_pval",
                "iqr": "iqr_pval",
                "robust_sd": "robust_sd_pval",
            }
        )
    )

    summary = (
        diff_summary.merge(d_summary, on="k", how="outer")
        .merge(pval_summary, on="k", how="outer")
        .sort_values("k")
        .reset_index(drop=True)
    )
    summary.insert(0, "pipeline", pipeline_prefix)
    summary.insert(1, "network", NETWORK_LABEL)
    return summary


def run_pipeline(
    pipeline_prefix,
    search_root,
    output_root,
    all_subjects,
    group_map,
    thalamus_nodes,
    prefrontal_nodes,
    k_values,
    n_bootstraps,
    pipeline_index,
):
    print()
    print("=" * 80)
    print(f"Pipeline {pipeline_index}: {pipeline_prefix}")

    output_dir = os.path.join(output_root, pipeline_prefix)
    os.makedirs(output_dir, exist_ok=True)

    repetition_dirs = get_repetition_dirs(search_root, pipeline_prefix)
    print("Found repetition folders:", len(repetition_dirs))

    if repetition_dirs:
        print("First few repetition folders:", [os.path.basename(d) for d in repetition_dirs[:5]])
    else:
        print(f"Warning: no repetition folders found for {pipeline_prefix}; skipping.")
        return None

    df = collect_thalamus_prefrontal_fc(
        pipeline_prefix,
        repetition_dirs,
        all_subjects,
        group_map,
        thalamus_nodes,
        prefrontal_nodes,
    )
    df.to_csv(os.path.join(output_dir, f"{NETWORK_LABEL}_fc_data.csv"), index=False)

    print("Data collection complete. Shape:", df.shape)
    print("Number of unique repetitions:", df["repetition"].nunique())
    print("Repetitions per subject summary:")
    print(df.groupby("id")[VALUE_COL].count().describe())

    wide = df.pivot(index="id", columns="repetition", values=VALUE_COL)
    wide = wide.sort_index(axis=1)
    print("Wide matrix shape:", wide.shape)

    ref_diff, ref_d, ref_pval_log10, ref_df = compute_reference_effects(wide, group_map)
    ref_df.insert(0, "pipeline", pipeline_prefix)
    ref_df.insert(1, "network", NETWORK_LABEL)
    ref_df.to_csv(os.path.join(output_dir, "reference_subject_means.csv"), index=False)

    print("Reference SCHZ - CONTROL difference:", ref_diff)
    print("Reference Cohen's d:", ref_d)
    print("Reference -log10(p-value):", ref_pval_log10)

    boot_df = run_bootstrap(
        wide=wide,
        group_map=group_map,
        k_values=k_values,
        n_bootstraps=n_bootstraps,
        seed=123 + pipeline_index,
    )
    boot_df.insert(0, "pipeline", pipeline_prefix)
    boot_df.insert(1, "network", NETWORK_LABEL)
    boot_df.to_csv(os.path.join(output_dir, "bootstrap_results.csv"), index=False)

    summary = summarize_bootstrap(boot_df, pipeline_prefix)
    summary.to_csv(os.path.join(output_dir, "bootstrap_summary.csv"), index=False)
    print("Bootstrap summary:")
    print(summary)

    print("Saved pipeline CSV outputs to:", output_dir)

    return summary


def run_pipeline_task(task):
    return run_pipeline(**task)


def main():
    search_root = os.environ.get("INPUT_ROOT", DEFAULT_SEARCH_ROOT)
    output_root = os.environ.get("OUTPUT_ROOT", DEFAULT_OUTPUT_ROOT)
    n_bootstraps = int(os.environ.get("N_BOOTSTRAPS", N_BOOTSTRAPS))
    n_cores = int(os.environ.get("N_CORES", N_CORES))

    os.makedirs(output_root, exist_ok=True)
    print(f"Input root: {search_root}")
    print(f"Output will be saved under: {output_root}")

    print("Finding unique pipeline prefixes...")
    pipelines = find_pipeline_prefixes(search_root)
    n_pipelines = len(pipelines)

    if n_pipelines == 0:
        raise RuntimeError(f"No pipeline repetition directories found in {search_root}")

    print(f"Found {n_pipelines} unique pipelines:")
    for pipeline in pipelines:
        print(f"  {pipeline}")

    if n_pipelines != EXPECTED_N_PIPELINES:
        print(f"Warning: expected {EXPECTED_N_PIPELINES} pipelines, found {n_pipelines}")

    atlas = pd.read_csv(ATLAS_FP, sep="\t", header=None, names=["id", "name"])
    names17 = atlas["name"].astype(str)
    schaefer_idx = atlas["id"] <= 400

    thalamus_nodes = atlas.loc[
        names17.str.contains("Thalamus", case=False, regex=True),
        "id",
    ].astype(int).to_numpy()

    prefrontal_nodes = atlas.loc[
        schaefer_idx & names17.str.contains("PFC|OFC|FrOper|FrMed", case=False, regex=True),
        "id",
    ].astype(int).to_numpy()

    if len(thalamus_nodes) == 0:
        raise RuntimeError("No thalamus nodes found in atlas.")
    if len(prefrontal_nodes) == 0:
        raise RuntimeError("No prefrontal nodes found in atlas.")

    print("Number of thalamus nodes:", len(thalamus_nodes))
    print("Number of prefrontal nodes:", len(prefrontal_nodes))
    print("First few thalamus node IDs:", thalamus_nodes[:10])
    print("First few prefrontal node IDs:", prefrontal_nodes[:10])

    participants = pd.read_csv(PARTICIPANTS_FP, sep="\t")
    required_cols = {"participant_id", "diagnosis"}
    missing_cols = required_cols - set(participants.columns)
    if missing_cols:
        raise RuntimeError(f"participants.tsv is missing columns: {sorted(missing_cols)}")

    participants = participants.loc[participants["diagnosis"].isin(["SCHZ", "CONTROL"])].copy()
    participants["subject_id"] = participants["participant_id"].astype(str).str.replace("^sub-", "", regex=True)

    schz_subjects = participants.loc[participants["diagnosis"] == "SCHZ", "subject_id"].tolist()
    control_subjects = participants.loc[participants["diagnosis"] == "CONTROL", "subject_id"].tolist()
    all_subjects = control_subjects + schz_subjects

    group_map = {s: "CONTROL" for s in control_subjects}
    group_map.update({s: "SCHZ" for s in schz_subjects})

    print("N SCHZ:", len(schz_subjects))
    print("N CONTROL:", len(control_subjects))
    print("N total:", len(all_subjects))

    tasks = [
        {
            "pipeline_prefix": pipeline,
            "search_root": search_root,
            "output_root": output_root,
            "all_subjects": all_subjects,
            "group_map": group_map,
            "thalamus_nodes": thalamus_nodes,
            "prefrontal_nodes": prefrontal_nodes,
            "k_values": K_VALUES,
            "n_bootstraps": n_bootstraps,
            "pipeline_index": i,
        }
        for i, pipeline in enumerate(pipelines, start=1)
    ]

    n_workers = max(1, min(n_cores, n_pipelines))
    print(f"Processing pipelines with {n_workers} worker process(es).")

    summaries = []

    if n_workers == 1:
        for task in tasks:
            summary = run_pipeline_task(task)
            if summary is not None:
                summaries.append(summary)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            future_to_pipeline = {
                executor.submit(run_pipeline_task, task): task["pipeline_prefix"]
                for task in tasks
            }

            for future in as_completed(future_to_pipeline):
                pipeline = future_to_pipeline[future]
                try:
                    summary = future.result()
                except Exception as e:
                    print(f"Error while processing {pipeline}: {e}")
                    raise

                if summary is not None:
                    summaries.append(summary)
                    print(f"Finished pipeline: {pipeline}")

    if not summaries:
        raise RuntimeError("No pipeline summaries were created.")

    all_summary = pd.concat(summaries, ignore_index=True)
    all_summary = all_summary.sort_values(["pipeline", "k"]).reset_index(drop=True)
    all_summary.to_csv(os.path.join(output_root, "all_pipelines_bootstrap_summary.csv"), index=False)

    print()
    print("=" * 80)
    print("ANALYSIS COMPLETE")
    print("=" * 80)
    print("Per-pipeline outputs saved under:", output_root)
    print("Cross-pipeline summary saved in:", output_root)
    print()
    print("Per-pipeline CSV outputs:")
    print(f"  - {NETWORK_LABEL}_fc_data.csv")
    print("  - reference_subject_means.csv")
    print("  - bootstrap_results.csv")
    print("  - bootstrap_summary.csv")
    print()
    print("Cross-pipeline CSV outputs:")
    print("  - all_pipelines_bootstrap_summary.csv")


if __name__ == "__main__":
    main()
