"""
Compute and plot pipeline variability rankings (IQR or STD) from connectivity data.

The computation is separated from plotting so that expensive statistics can be
computed once, stored to CSV, and reused for multiple plots without
recomputation.

Examples:
    # Compute statistics and save to CSV (parallelised across subjects)
    python plot_rankings.py compute ds_fm25_2.nc --output-dir results --n-jobs 8

    # Plot from previously saved CSV results
    python plot_rankings.py plot results --dataset-name fmriprep_25 --plot-dir plots_ranks

    # Compute and plot in one go
    python plot_rankings.py run ds_fm25_2.nc --output-dir results --plot-dir plots_ranks --n-jobs 8

    # STD instead of IQR
    python plot_rankings.py compute ds_fm25_2.nc --metric std --output-dir results
"""

import argparse
import time
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, Normalize

from utils import compute_variability_values, slugify


METRICS = ("iqr", "std")
AVGS_SUFFIX = "pipeline_avgs.csv"
DATA_SUFFIX = "pipeline_data.csv"

#helpers
def _validate_metric(metric: str) -> str:
    metric = metric.lower()
    if metric not in METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Must be one of: {METRICS}")
    return metric


def _metric_short_name(metric: str) -> str:
    return "IQR" if metric == "iqr" else "STD"


# ---------------------------------------------------------------------------
# Computation -- per-subject worker
# ---------------------------------------------------------------------------

def _compute_one_subject(subject_index, subject, pipelines, ds, metric):
    """Compute variability for one subject across all pipelines.

    Returns (avgs_df, data_df) where:
      - avgs_df has columns [subject, pipeline, avg_{metric}]   (one row per pipeline)
      - data_df has columns [subject, pipeline, value]           (one row per edge per pipeline)
    """
    avg_column = f"avg_{metric}"
    avg_rows = []
    data_chunks = []

    for p_idx, pipeline in enumerate(pipelines):
        with warnings.catch_warnings():
            # we expect some slices to have all nans because of the minimum brain coverage
            warnings.filterwarnings("ignore", message="All-NaN slice", category=RuntimeWarning)
            values = compute_variability_values(p_idx, subject_index, ds, metric=metric)
        values = values[~np.isnan(values)]

        if values.size == 0:
            continue

        avg_rows.append({
            "subject": subject,
            "pipeline": pipeline,
            avg_column: float(np.mean(values)),
        })

        # Build edge-level rows with array broadcast instead of per-value dicts
        n = values.size
        chunk = pd.DataFrame({
            "subject": np.full(n, subject),
            "pipeline": np.full(n, pipeline),
            "value": values,
        })
        data_chunks.append(chunk)

    avgs_df = pd.DataFrame(avg_rows)
    data_df = pd.concat(data_chunks, ignore_index=True) if data_chunks else pd.DataFrame()

    return avgs_df, data_df


# ---------------------------------------------------------------------------
# Computation -- orchestrator with optional parallelism
# ---------------------------------------------------------------------------

def compute_statistics_all_subjects(ds, subjects, pipelines, metric="iqr", n_jobs=1):
    """Compute variability statistics for every subject x pipeline combination.

    Parameters
    ----------
    ds : xarray.Dataset
    subjects, pipelines : array-like
    metric : "iqr" or "std"
    n_jobs : int
        1 = sequential.  -1 = all CPU cores.  Requires joblib when != 1.

    Returns
    -------
    (all_avgs_df, all_data_df) : tuple[pd.DataFrame, pd.DataFrame]
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    n_subjects = len(subjects)

    print(f"Computing {metric_short} statistics for {n_subjects} subjects "
          f"x {len(pipelines)} pipelines (n_jobs={n_jobs}) ...")
    t0 = time.perf_counter()

    if n_jobs == 1:
        results = []
        for s_idx, subject in enumerate(subjects):
            results.append(
                _compute_one_subject(s_idx, subject, pipelines, ds, metric)
            )
            done = s_idx + 1
            elapsed = time.perf_counter() - t0
            per_subject = elapsed / done
            eta = per_subject * (n_subjects - done)
            print(f"  subject {done}/{n_subjects} "
                  f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")
    else:
        from joblib import Parallel, delayed

        done = 0

        def _progress(result):
            nonlocal done
            done += 1
            elapsed = time.perf_counter() - t0
            per_subject = elapsed / done
            eta = per_subject * (n_subjects - done)
            print(f"  subject {done}/{n_subjects} "
                  f"({elapsed:.0f}s elapsed, ~{eta:.0f}s remaining)")

        parallel = Parallel(n_jobs=n_jobs, return_as="generator_unordered")
        gen = parallel(
            delayed(_compute_one_subject)(s_idx, subject, pipelines, ds, metric)
            for s_idx, subject in enumerate(subjects)
        )
        results = []
        for result in gen:
            results.append(result)
            _progress(result)

    all_avgs = [r[0] for r in results]
    all_data = [r[1] for r in results if not r[1].empty]

    all_avgs_df = pd.concat(all_avgs, ignore_index=True)
    all_data_df = pd.concat(all_data, ignore_index=True) if all_data else pd.DataFrame()

    elapsed = time.perf_counter() - t0
    print(f"Computation complete in {elapsed:.1f}s.")

    return all_avgs_df, all_data_df


# ---------------------------------------------------------------------------
# Save and load results to/from CSV
# ---------------------------------------------------------------------------

def _csv_paths(output_dir, dataset_name, metric):
    output_dir = Path(output_dir)
    prefix = f"{dataset_name}_{metric}"
    return (
        output_dir / f"{prefix}_{AVGS_SUFFIX}",
        output_dir / f"{prefix}_{DATA_SUFFIX}",
    )


def save_results(all_avgs_df, all_data_df, output_dir, dataset_name, metric):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    avgs_path, data_path = _csv_paths(output_dir, dataset_name, metric)

    all_avgs_df.to_csv(avgs_path, index=False)
    print(f"Saved pipeline averages : {avgs_path}  ({len(all_avgs_df):,} rows)")

    all_data_df.to_csv(data_path, index=False)
    print(f"Saved pipeline data     : {data_path}  ({len(all_data_df):,} rows)")

    return avgs_path, data_path


def load_results(results_dir, dataset_name, metric):
    avgs_path, data_path = _csv_paths(results_dir, dataset_name, metric)

    for path in (avgs_path, data_path):
        if not path.exists():
            raise FileNotFoundError(f"Results file not found: {path}")

    all_avgs_df = pd.read_csv(avgs_path)
    all_data_df = pd.read_csv(data_path)
    print(f"Loaded pipeline averages : {avgs_path}  ({len(all_avgs_df):,} rows)")
    print(f"Loaded pipeline data     : {data_path}  ({len(all_data_df):,} rows)")

    return all_avgs_df, all_data_df


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def _configure_plot_style():
    plt.rc("font", size=18)
    plt.rc("axes", titlesize=18, labelsize=18)
    plt.rc("legend", fontsize=18)
    plt.rc("xtick", labelsize=18)
    plt.rc("ytick", labelsize=18)
    plt.rcParams["font.weight"] = "normal"


def plot_ranks(
    all_avgs_df,
    all_data_df,
    metric="iqr",
    subject=None,
    dataset_name="dataset",
    output_dir="plots",
):
    """Create a variability distribution ridge plot.

    When *subject* is None an overall average across all subjects is plotted.
    Inspiration for plot comes from notebooks_reference_lea/PlotHDL.ipynb
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    avg_column = f"avg_{metric}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    display_name = dataset_name.replace("_", " ").title()

    if subject is not None:
        avgs_df = all_avgs_df[all_avgs_df["subject"] == subject]
        data_df = all_data_df[all_data_df["subject"] == subject]
        filename_suffix = slugify(subject)
        plot_title = (f"{display_name} - {metric_short} Distributions "
                      f"(Subject: {subject})")
    else:
        avgs_df = all_avgs_df.groupby("pipeline", as_index=False)[avg_column].mean()
        data_df = all_data_df
        filename_suffix = "overall_average"
        n_subjects = all_avgs_df["subject"].nunique()
        plot_title = (f"{display_name} - {metric_short} Distributions "
                      f"(Average across {n_subjects} subjects)")

    if data_df.empty:
        print(f"No valid {metric_short} data for {subject or 'overall'}")
        return None

    # Sort pipelines by their average metric value (ascending = least variable first)
    pipeline_avgs = avgs_df.set_index("pipeline")[avg_column].sort_values(ascending=True)

    norm = Normalize(pipeline_avgs.min(), pipeline_avgs.max())
    cmap = LinearSegmentedColormap.from_list("green_to_red", ["green", "yellow", "red"])
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

    _configure_plot_style()

    g = sns.FacetGrid(
        data_df, row="pipeline", row_order=pipeline_avgs.index,
        height=0.6, aspect=18, despine=False, sharex=True, sharey=False,
    )

    for ax, pipeline in zip(g.axes.flat, pipeline_avgs.index):
        dat = data_df.loc[data_df["pipeline"] == pipeline, "value"]
        avg_value = pipeline_avgs[pipeline]
        sns.kdeplot(
            x=dat, ax=ax, fill=True, linewidth=1,
            bw_adjust=0.8, clip=(0, None), cut=0, color=cmap(norm(avg_value)),
        )
        ax.text(
            -0.05, 0.5, pipeline, transform=ax.transAxes,
            fontsize=16, ha="right", va="center",
        )
        ax.set_title("")
        ax.set_ylabel("")
        xlim = 0.8 if metric == "iqr" else 0.6
        ax.set_xlim(0, xlim)
        ax.set_xticks(np.arange(0, xlim + 0.1, 0.1))

    g.set_titles(template="")
    g.set_axis_labels(metric_short, "")
    g.set_yticklabels(labels=[])
    sns.despine(left=True, bottom=True)
    g.tight_layout()
    plt.subplots_adjust(hspace=0.05, left=0.2, top=0.92)
    g.figure.suptitle(plot_title, fontsize=20, fontweight="bold")
    cbar = g.figure.colorbar(sm, ax=g.axes.ravel().tolist(), shrink=0.75, location="right")
    cbar.set_label(f"Average {metric_short}", loc="top")

    output_path = output_dir / f"{dataset_name}_{filename_suffix}_{metric}_distribution.png"
    g.figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(g.figure)
    print(f"Saved {metric_short} distribution plot: {output_path}")

    return g


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute and plot pipeline variability rankings.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    # -- compute --
    p_compute = subparsers.add_parser("compute", help="Compute statistics and save to CSV.")
    p_compute.add_argument("input", type=Path, help="Input NetCDF file")
    p_compute.add_argument("--metric", choices=METRICS, default="iqr")
    p_compute.add_argument("--output-dir", type=Path, default=Path("results"))
    p_compute.add_argument("--dataset-name", type=str, default=None)
    p_compute.add_argument("--n-jobs", type=int, default=1,
                           help="Parallel jobs (1=sequential, -1=all cores)")

    # -- plot --
    p_plot = subparsers.add_parser("plot", help="Plot from saved CSV results.")
    p_plot.add_argument("results_dir", type=Path, help="Directory with CSV result files")
    p_plot.add_argument("--metric", choices=METRICS, default="iqr")
    p_plot.add_argument("--dataset-name", type=str, required=True)
    p_plot.add_argument("--plot-dir", type=Path, default=Path("plots_ranks"))
    p_plot.add_argument("--overall-only", action="store_true")

    # -- run (compute + plot) --
    p_run = subparsers.add_parser("run", help="Compute and plot in one step.")
    p_run.add_argument("input", type=Path, help="Input NetCDF file")
    p_run.add_argument("--metric", choices=METRICS, default="iqr")
    p_run.add_argument("--output-dir", type=Path, default=Path("results"))
    p_run.add_argument("--plot-dir", type=Path, default=Path("plots_ranks"))
    p_run.add_argument("--dataset-name", type=str, default=None)
    p_run.add_argument("--overall-only", action="store_true")
    p_run.add_argument("--n-jobs", type=int, default=1)

    return parser.parse_args()


def _compute_and_save(input_path, metric, output_dir, dataset_name, n_jobs):
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    dataset_name = dataset_name or input_path.stem

    print(f"Loading dataset from {input_path}")
    ds = xr.open_dataset(input_path)
    subjects = ds.subject.values
    pipelines = ds.pipeline.values
    print(f"Found {len(subjects)} subjects and {len(pipelines)} pipelines")

    all_avgs_df, all_data_df = compute_statistics_all_subjects(
        ds, subjects, pipelines, metric=metric, n_jobs=n_jobs,
    )
    save_results(all_avgs_df, all_data_df, output_dir, dataset_name, metric)

    return all_avgs_df, all_data_df, dataset_name, subjects


def _plot_from_dataframes(all_avgs_df, all_data_df, metric, dataset_name,
                          subjects, plot_dir, overall_only):
    if not overall_only:
        for subject in subjects:
            plot_ranks(
                all_avgs_df, all_data_df, metric=metric,
                subject=subject, dataset_name=dataset_name, output_dir=plot_dir,
            )

    # Always produce the overall plot
    plot_ranks(
        all_avgs_df, all_data_df, metric=metric,
        subject=None, dataset_name=dataset_name, output_dir=plot_dir,
    )


def main():
    args = parse_args()

    if args.command == "compute":
        _compute_and_save(args.input, args.metric, args.output_dir,
                          args.dataset_name, args.n_jobs)

    elif args.command == "plot":
        all_avgs_df, all_data_df = load_results(
            args.results_dir, args.dataset_name, args.metric,
        )
        subjects = all_avgs_df["subject"].unique()
        _plot_from_dataframes(
            all_avgs_df, all_data_df, args.metric, args.dataset_name,
            subjects, args.plot_dir, args.overall_only,
        )

    elif args.command == "run":
        all_avgs_df, all_data_df, dataset_name, subjects = _compute_and_save(
            args.input, args.metric, args.output_dir, args.dataset_name, args.n_jobs,
        )
        _plot_from_dataframes(
            all_avgs_df, all_data_df, args.metric, dataset_name,
            subjects, args.plot_dir, args.overall_only,
        )

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
