"""
Plot pipeline variability rankings (IQR or STD) from pre-computed statistics.

Computation is handled by compute_stats_xarray.py, which saves a NetCDF file.
This script loads those results and produces ridge plots, overlay plots, and
bump charts.

Examples:
    python plot_rankings.py --stats-nc results/ds_fm25_stats.nc --plot-dir plots_ranks
    python plot_rankings.py --stats-nc results/ds_oasis_stats.nc --metric std --overall-only
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Patch

import xarray as xr

from utils import slugify, stats_to_dataframes


METRICS = ("iqr", "std")


def _validate_metric(metric: str) -> str:
    metric = metric.lower()
    if metric not in METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Must be one of: {METRICS}")
    return metric


def _metric_short_name(metric: str) -> str:
    return "IQR" if metric == "iqr" else "STD"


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
        description="Plot pipeline variability rankings from pre-computed statistics.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--stats-nc", type=Path, required=True,
                        help="Pre-computed stats NetCDF from compute_stats_xarray.py")
    parser.add_argument("--metric", choices=METRICS, default="iqr")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="Name for plot titles (default: derived from stats-nc filename)")
    parser.add_argument("--plot-dir", type=Path, default=Path("plots_ranks"))
    parser.add_argument("--overall-only", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()

    stats_nc = args.stats_nc
    if not stats_nc.exists():
        raise FileNotFoundError(f"Statistics file not found: {stats_nc}")

    dataset_name = args.dataset_name or stats_nc.stem.removesuffix("_stats")

    print(f"Loading pre-computed stats from {stats_nc}")
    stats_ds = xr.open_dataset(stats_nc)
    print(f"  {dict(stats_ds.sizes)}")
    subjects = stats_ds.subject.values

    all_avgs_df, all_data_df = stats_to_dataframes(stats_ds, metric=args.metric)

    if not args.overall_only:
        for subject in subjects:
            plot_ranks(
                all_avgs_df, all_data_df, metric=args.metric,
                subject=subject, dataset_name=dataset_name,
                output_dir=args.plot_dir,
            )

    plot_ranks(
        all_avgs_df, all_data_df, metric=args.metric,
        subject=None, dataset_name=dataset_name,
        output_dir=args.plot_dir,
    )

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
