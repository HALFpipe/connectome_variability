"""
Examples: 

# IQR (default)
    python plot_rankings.py ds_fm25_2.nc --output-dir plot_ranks

# STD
    python plot_rankings.py ds_fm25_2.nc --metric std --output-dir plot_ranks

# Overall only (skip per-subject plots)
    python plot_rankings.py ds_fm25_2.nc --metric iqr --overall-only

# With custom dataset name
    python plot_rankings.py ds_fm25_2.nc --dataset-name Fmriprep_25 --output-dir plot_ranks
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap, Normalize

from utils import make_variability_array, slugify


METRICS = ("iqr", "std")


def _validate_metric(metric: str) -> str:
    metric = metric.lower()
    if metric not in METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Must be one of: {METRICS}")
    return metric


def _get_metric_display_name(metric: str) -> str:
    return "IQR" if metric == "iqr" else "Standard Deviation"

def _get_metric_short_name(metric: str) -> str:
    return "IQR" if metric == "iqr" else "STD"


def compute_statistics_all_subjects(ds, subjects, pipelines, metric="iqr"):
    """
    Compute variability statistics for all subjects and pipelines.

    Returns
    -------
    dict
        Dictionary containing:
        - 'subject_stats': Per-subject statistics with pipeline data and averages
        - 'overall_pipeline_avgs': Average metric values per pipeline across subjects
        - 'overall_pipeline_data': Combined individual values across all subjects
        - 'all_avgs_df': DataFrame with all pipeline averages per subject
        - 'metric': The metric used for computation
    """
    metric = _validate_metric(metric)
    metric_name = _get_metric_short_name(metric)

    print(f"Computing {metric_name} statistics for all subjects and pipelines...")

    subject_stats, all_pipeline_avgs = {}, []

    for subject_index, subject in enumerate(subjects):
        print(f"  Processing subject {subject_index + 1}/{len(subjects)}: {subject}")
        pipeline_data, pipeline_avgs = [], {}

        for p_idx, pipeline in enumerate(pipelines):
            arr = make_variability_array(p_idx, subject_index, ds, metric=metric, symmetric=False)
            lower_triangle_indices = np.tril_indices_from(arr, k=-1)
            values = arr[lower_triangle_indices]
            values = values[~np.isnan(values)]

            if values.size > 0:
                avg_value = np.mean(values)
                pipeline_avgs[pipeline] = avg_value
                all_pipeline_avgs.append({'subject': subject,'pipeline': pipeline, f'avg_{metric}': avg_value})
                for val in values:
                    pipeline_data.append({'subject': subject,'pipeline': pipeline, 'value': val, f'avg_{metric}': avg_value})

        subject_stats[subject] = {
            'pipeline_data': pipeline_data,
            'pipeline_avgs': pipeline_avgs
        }

    all_avgs_df = pd.DataFrame(all_pipeline_avgs)
    avg_column = f'avg_{metric}'
    overall_pipeline_avgs = (all_avgs_df.groupby('pipeline')[avg_column].mean().to_dict())
    overall_pipeline_data = []
    for subject_data in subject_stats.values():
        overall_pipeline_data.extend(subject_data['pipeline_data'])
    print("Computation complete.")

    return {
        'subject_stats': subject_stats,
        'overall_pipeline_avgs': overall_pipeline_avgs,
        'overall_pipeline_data': overall_pipeline_data,
        'all_avgs_df': all_avgs_df,
        'metric': metric
    }


def plot_ranks(
    stats_dict,
    subject_name="Overall",
    subject_data_key=None,
    dataset_name=None,
    output_dir=None,
    metric="iqr"
):
    """
    Create variability distribution ridge plot from pre-computed statistics.
    Inspiration for plot comes from notebooks_reference_lea/PlotHDL.ipynb
    """
    metric = _validate_metric(metric)
    metric_short = _get_metric_short_name(metric)
    metric_display = _get_metric_display_name(metric)

    if dataset_name is None:
        dataset_name = "dataset"

    if output_dir is None:
        output_dir = Path(".")
    else:
        output_dir = Path(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)
    display_name = dataset_name.replace("_", " ").title()

    if subject_data_key is not None:
        pipeline_data = stats_dict['subject_stats'][subject_data_key]['pipeline_data']
        pipeline_avgs = stats_dict['subject_stats'][subject_data_key]['pipeline_avgs']
        filename_suffix = slugify(subject_name)
        plot_title = (
            f"{display_name} - {metric_short} Distributions "
            f"(Subject: {subject_name})"
        )
    else:
        pipeline_data = stats_dict['overall_pipeline_data']
        pipeline_avgs = stats_dict['overall_pipeline_avgs']
        filename_suffix = "overall_average"
        n_subjects = len(stats_dict['subject_stats'])
        plot_title = (
            f"{display_name} - {metric_short} Distributions "
            f"(Average across {n_subjects} subjects)"
        )

    if not pipeline_data:
        print(f"No valid {metric_short} data for {subject_name}")
        return None

    df = pd.DataFrame(pipeline_data)
    roi_means = pd.Series(pipeline_avgs).sort_values(ascending=True)
    min_value = roi_means.min()
    max_value = roi_means.max()
    norm = Normalize(min_value, max_value)
    colors = ["green", "yellow", "red"]
    cmap = LinearSegmentedColormap.from_list("green_to_red", colors)
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)

    _configure_plot_style()

    g = sns.FacetGrid(df, row="pipeline",row_order=roi_means.index, height=0.6,
        aspect=18, despine=False, sharex=True, sharey=False)

    for ax, pipeline in zip(g.axes.flat, roi_means.index):
        dat = df.loc[df["pipeline"] == pipeline, "value"]
        avg_value = pipeline_avgs[pipeline]
        sns.kdeplot(x=dat,ax=ax,fill=True,linewidth=1,bw_adjust=0.8,clip=(0, None),cut=0,color=cmap(norm(avg_value)))
        ax.text(-0.05, 0.5, pipeline, transform=ax.transAxes,fontsize=16,ha='right',va='center',rotation=0)
        ax.set_title("")
        ax.set_ylabel("")
        ax.set_xticks(np.arange(0, 0.4, 0.1)) # determine the length of x axis and the ticks
    g.set_titles(template="")
    g.set_axis_labels(metric_short, "")
    g.set_yticklabels(labels=[])
    sns.despine(left=True, bottom=True)
    g.tight_layout()
    plt.subplots_adjust(hspace=0.05, left=0.2, top=0.92)
    g.figure.suptitle(plot_title, fontsize=20, fontweight='bold')
    cbar = g.figure.colorbar(sm, ax=g.axes.ravel().tolist(), shrink=0.75, location="right")
    cbar.set_label(f"Average {metric_short}", loc="top")

    output_path = (output_dir / f"{dataset_name}_{filename_suffix}_{metric}_distribution.png")
    g.figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(g.figure)
    print(f"Saved {metric_short} distribution plot: {output_path}")

    return g


def _configure_plot_style():
    """Configure matplotlib/seaborn plotting style."""
    plt.rc('font', size=18)
    plt.rc('axes', titlesize=18)
    plt.rc('axes', labelsize=18)
    plt.rc('legend', fontsize=18)
    plt.rc('xtick', labelsize=18)
    plt.rc('ytick', labelsize=18)
    plt.rcParams['font.weight'] = 'normal'


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate variability ranking plots (IQR or STD) from connectivity data."
    )
    parser.add_argument(
        "input",
        type=Path,
        help="Input NetCDF file containing connectivity dataset",
    )
    parser.add_argument(
        "--metric",
        type=str,
        choices=["iqr", "std"],
        default="iqr",
        help="Variability metric to compute (default: iqr)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("plots"),
        help="Output directory for plots (default: plots/)",
    )
    parser.add_argument(
        "--dataset-name",
        type=str,
        default=None,
        help="Dataset name for plot titles (default: derived from input filename)",
    )
    parser.add_argument(
        "--overall-only",
        action="store_true",
        help="Only generate overall average plot, skip per-subject plots",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if not args.input.exists():
        print(f"Error: Input file does not exist: {args.input}")
        return 1

    dataset_name = args.dataset_name or args.input.stem

    print(f"Loading dataset from {args.input}")
    ds = xr.open_dataset(args.input)
    subjects = ds.subject.values
    pipelines = ds.pipeline.values
    print(f"Found {len(subjects)} subjects and {len(pipelines)} pipelines")

    stats = compute_statistics_all_subjects(ds, subjects, pipelines, metric=args.metric)

    if not args.overall_only:
        for subject in subjects:
            plot_ranks(stats, subject_name=subject, subject_data_key=subject, dataset_name=dataset_name,
                output_dir=args.output_dir, metric=args.metric)
    # we always want the overall plot
    plot_ranks(stats, subject_name="Overall", subject_data_key=None, dataset_name=dataset_name, output_dir=args.output_dir, metric=args.metric)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
