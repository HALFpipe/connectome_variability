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
from matplotlib.patches import Patch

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
            all_values = compute_variability_values(p_idx, subject_index, ds, metric=metric)

        valid = ~np.isnan(all_values)
        values = all_values[valid]

        if values.size == 0:
            continue

        avg_rows.append({
            "subject": subject,
            "pipeline": pipeline,
            avg_column: float(np.mean(values)),
        })

        # Mean r across iterations for the same subject/pipeline (used by plot_r_exploratory)
        data_slice = ds.functional_connectivity.isel(pipeline=p_idx, subject=subject_index)
        iter_axis = data_slice.dims.index("iteration")
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Mean of empty slice", category=RuntimeWarning)
            mean_r_vals = np.nanmean(data_slice.values, axis=iter_axis)[valid]

        n = values.size
        chunk = pd.DataFrame({
            "subject": np.full(n, subject),
            "pipeline": np.full(n, pipeline),
            "cell_idx": np.where(valid)[0],
            "mean_r": mean_r_vals,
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
        xlim = 2 # IQR
        ax.set_xlim(0, xlim)
        tick_step = 0.2 if xlim >= 1.5 else 0.1
        ax.set_xticks(np.arange(0, xlim + tick_step / 2, tick_step))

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
# Overlay plot: two groups on the same ridgeline
# ---------------------------------------------------------------------------

GROUP_COLORS = {
    "AD": "#d62728",   # muted red
    "HC": "#1f77b4",   # muted blue
}


def plot_ranks_overlay(
    group_avgs: dict[str, pd.DataFrame],
    group_data: dict[str, pd.DataFrame],
    metric: str = "iqr",
    dataset_name: str = "dataset",
    output_dir: str | Path = "plots",
    group_colors: dict[str, str] | None = None,
    xlim: float = 1.0,
):
    """Ridgeline plot with two group KDEs overlaid per pipeline row.

    Parameters
    ----------
    group_avgs : dict[str, DataFrame]
        Mapping from group label (e.g. ``"AD"``, ``"HC"``) to the
        ``all_avgs_df`` dataframe for that group.  Each dataframe must
        contain columns ``[subject, pipeline, avg_{metric}]``.
    group_data : dict[str, DataFrame]
        Mapping from group label to the ``all_data_df`` dataframe for
        that group.  Each dataframe must contain columns
        ``[subject, pipeline, value]``.
    metric : str
        ``"iqr"`` or ``"std"``.
    dataset_name : str
        Used in the title and output filename.
    output_dir : str or Path
        Directory where the plot PNG will be saved.
    group_colors : dict[str, str] or None
        Mapping from group label to a matplotlib colour string.
        Defaults to red for AD and blue for HC.
    xlim : float
        Upper x-axis limit for all rows (default 1.0).

    Returns
    -------
    matplotlib.Figure or None
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    avg_column = f"avg_{metric}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if group_colors is None:
        group_colors = GROUP_COLORS

    group_labels = sorted(group_avgs.keys())

    # --- Compute the overall (pooled) average IQR per pipeline for ordering ---
    pooled_avgs_parts = []
    for label in group_labels:
        avgs = group_avgs[label]
        pooled_avgs_parts.append(
            avgs.groupby("pipeline", as_index=False)[avg_column].mean()
        )
    pooled_avgs = pd.concat(pooled_avgs_parts, ignore_index=True)
    pipeline_order = (
        pooled_avgs.groupby("pipeline")[avg_column]
        .mean()
        .sort_values(ascending=True)
    )

    # --- Build figure manually (FacetGrid does not natively handle overlays) ---
    n_pipelines = len(pipeline_order)
    row_height = 0.6
    fig_width = 14
    fig_height = n_pipelines * row_height + 1.5  # extra space for title and legend

    _configure_plot_style()
    fig, axes = plt.subplots(
        nrows=n_pipelines, ncols=1,
        figsize=(fig_width, fig_height),
        sharex=True, sharey=False,
    )
    if n_pipelines == 1:
        axes = [axes]

    subject_counts = {
        label: group_avgs[label]["subject"].nunique() for label in group_labels
    }
    counts_str = ", ".join(
        f"{label}: {subject_counts[label]}" for label in group_labels
    )
    display_name = dataset_name.replace("_", " ").title()
    plot_title = (
        f"{display_name} - {metric_short} Distributions Overlay "
        f"({counts_str})"
    )

    for ax, pipeline in zip(axes, pipeline_order.index):
        for label in group_labels:
            data_df = group_data[label]
            dat = data_df.loc[data_df["pipeline"] == pipeline, "value"]
            if dat.empty:
                continue
            color = group_colors.get(label, "gray")
            sns.kdeplot(
                x=dat, ax=ax, fill=True, linewidth=1.2,
                bw_adjust=0.8, clip=(0, None), cut=0,
                color=color, alpha=0.45, label=label,
            )

        ax.text(
            -0.02, 0.5, pipeline, transform=ax.transAxes,
            fontsize=14, ha="right", va="center",
        )
        ax.set_title("")
        ax.set_ylabel("")
        ax.set_xlim(0, xlim)
        tick_step = 0.2 if xlim >= 1.5 else 0.1
        ax.set_xticks(np.arange(0, xlim + tick_step / 2, tick_step))
        ax.tick_params(left=False, labelleft=False)
        sns.despine(ax=ax, left=True, bottom=True)

    # Only show x-axis label on the bottom row
    axes[-1].set_xlabel(metric_short, fontsize=18)
    for ax in axes[:-1]:
        ax.set_xlabel("")

    fig.suptitle(plot_title, fontsize=20, fontweight="bold", y=0.98)
    fig.subplots_adjust(hspace=0.05, left=0.22, top=0.94, right=0.92)

    # Legend (one entry per group, placed at upper right)
    legend_handles = [
        Patch(facecolor=group_colors.get(label, "gray"), alpha=0.5, label=label)
        for label in group_labels
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper right",
        fontsize=16,
        frameon=True,
        framealpha=0.9,
        edgecolor="gray",
    )

    output_path = (
        output_dir
        / f"{dataset_name}_overlay_{'_vs_'.join(group_labels)}_{metric}_distribution.png"
    )
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved overlay {metric_short} distribution plot: {output_path}")

    return fig


# ---------------------------------------------------------------------------
# Bump chart: compare pipeline rankings between two groups
# ---------------------------------------------------------------------------

def plot_bump_chart(
    group_avgs: dict[str, pd.DataFrame],
    metric: str = "iqr",
    dataset_name: str = "dataset",
    output_dir: str | Path = "plots",
    group_colors: dict[str, str] | None = None,
    all_avgs_df: pd.DataFrame | None = None,
):
    """Bump chart showing how pipeline rankings shift between two groups.

    Each pipeline is a line connecting its rank in group A (left) to its rank
    in group B (right).  Crossing lines reveal rank inversions.

    When *all_avgs_df* is provided a third "All" column is added in the
    centre, showing the overall ranking across all subjects.

    Parameters
    ----------
    group_avgs : dict[str, DataFrame]
        Mapping from group label to the ``all_avgs_df`` dataframe.
        Each must contain columns ``[subject, pipeline, avg_{metric}]``.
    metric, dataset_name, output_dir : same as ``plot_ranks_overlay``.
    group_colors : dict[str, str] or None
        Colours for the two groups (used for the column headers).
    all_avgs_df : DataFrame or None
        When given, adds a middle column with the overall ranking.
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    avg_column = f"avg_{metric}"
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if group_colors is None:
        group_colors = GROUP_COLORS

    group_labels = sorted(group_avgs.keys())
    if len(group_labels) != 2:
        raise ValueError("Bump chart requires exactly two groups.")
    left_label, right_label = group_labels

    include_overall = all_avgs_df is not None

    # Compute mean avg_metric per pipeline within each group
    def _rank_df(df):
        avgs = (
            df.groupby("pipeline", as_index=False)[avg_column]
            .mean()
            .sort_values(avg_column, ascending=True)
            .reset_index(drop=True)
        )
        avgs["rank"] = range(1, len(avgs) + 1)
        return avgs.set_index("pipeline")

    rankings = {label: _rank_df(group_avgs[label]) for label in group_labels}
    if include_overall:
        rankings["All"] = _rank_df(all_avgs_df)

    left = rankings[left_label]
    right = rankings[right_label]
    pipelines = left.index

    n_pipelines = len(pipelines)

    # Colormap based on pooled average
    pooled_avg = (left[avg_column] + right[avg_column]) / 2
    norm = Normalize(pooled_avg.min(), pooled_avg.max())
    cmap = LinearSegmentedColormap.from_list("green_to_red", ["green", "yellow", "red"])

    _configure_plot_style()

    if include_overall:
        x_positions = {left_label: 0, "All": 0.5, right_label: 1}
        fig, ax = plt.subplots(figsize=(18, n_pipelines * 0.45 + 2))
        ax.set_xlim(-0.55, 1.55)
    else:
        x_positions = {left_label: 0, right_label: 1}
        fig, ax = plt.subplots(figsize=(14, n_pipelines * 0.45 + 2))
        ax.set_xlim(-0.55, 1.55)

    for pipeline in pipelines:
        avg_val = pooled_avg[pipeline]
        color = cmap(norm(avg_val))

        # Collect ranks at each column
        col_ranks = {}
        for col_label, x in x_positions.items():
            col_ranks[col_label] = (x, rankings[col_label].loc[pipeline, "rank"])

        # Draw line segments between consecutive columns
        ordered_cols = sorted(x_positions.items(), key=lambda kv: kv[1])
        for i in range(len(ordered_cols) - 1):
            label_a, x_a = ordered_cols[i]
            label_b, x_b = ordered_cols[i + 1]
            r_a = rankings[label_a].loc[pipeline, "rank"]
            r_b = rankings[label_b].loc[pipeline, "rank"]
            rank_change = abs(r_a - r_b)
            lw = 1.5 if rank_change <= 1 else 2.0 + min(rank_change, 5) * 0.4
            ax.plot(
                [x_a, x_b], [r_a, r_b],
                color=color, linewidth=lw, alpha=0.85,
                solid_capstyle="round",
            )

        # Labels: left side
        text_color = "#333333"
        r_left = left.loc[pipeline, "rank"]
        left_val = left.loc[pipeline, avg_column]
        ax.text(
            x_positions[left_label] - 0.02, r_left,
            f"{pipeline}  ({left_val:.3f})",
            ha="right", va="center", fontsize=11, color=text_color,
        )

        # Labels: right side
        r_right = right.loc[pipeline, "rank"]
        right_val = right.loc[pipeline, avg_column]
        ax.text(
            x_positions[right_label] + 0.02, r_right,
            f"({right_val:.3f})  {pipeline}",
            ha="left", va="center", fontsize=11, color=text_color,
        )

        # Labels: middle (All) column
        if include_overall:
            r_all = rankings["All"].loc[pipeline, "rank"]
            all_val = rankings["All"].loc[pipeline, avg_column]
            ax.text(
                x_positions["All"], r_all,
                f"({all_val:.3f})",
                ha="center", va="center", fontsize=9, color=text_color,
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                          edgecolor="none", alpha=0.85),
                zorder=5,
            )

    # Column headers
    ax.text(x_positions[left_label], 0, left_label, ha="center", va="bottom",
            fontsize=18, fontweight="bold",
            color=group_colors.get(left_label, "black"))
    ax.text(x_positions[right_label], 0, right_label, ha="center", va="bottom",
            fontsize=18, fontweight="bold",
            color=group_colors.get(right_label, "black"))
    if include_overall:
        ax.text(x_positions["All"], 0, "All", ha="center", va="bottom",
                fontsize=18, fontweight="bold", color="black")

    ax.set_ylim(n_pipelines + 0.5, 0)  # rank 1 at top
    ax.axis("off")

    display_name = dataset_name.replace("_", " ").title()
    title_groups = f"{left_label} vs {right_label}"
    if include_overall:
        title_groups += " vs All"
    fig.suptitle(
        f"{display_name} - Pipeline {metric_short} Ranking: {title_groups}",
        fontsize=18, fontweight="bold", y=0.98,
    )

    # Colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
    cbar = fig.colorbar(sm, ax=ax, shrink=0.5, location="right", pad=0.25)
    cbar.set_label(f"Average {metric_short}", fontsize=14)

    fig.tight_layout(rect=[0, 0, 0.85, 0.95])

    suffix = f"{left_label}_vs_{right_label}"
    if include_overall:
        suffix += "_vs_All"
    output_path = output_dir / f"{dataset_name}_bump_{suffix}_{metric}.png"
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved bump chart: {output_path}")

    return fig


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
