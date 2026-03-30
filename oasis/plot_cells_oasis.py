"""
Plot FC distributions for two cells, using pre-computed IQR values from plot_rankings CSVs.

Randomly samples two IQR values from the CSV (or accepts them via --iqr),
finds the matching cells in the NetCDF file, and plots their FC distributions
side by side with both IQR and STD annotated.

Usage example:
    python plot_cells_oasis.py ds_oasis.nc --results-dir results --dataset-name ds_oasis --iqr 0.001 0.13 --pipeline "icaAroma"
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xarray as xr

from utils import slugify


def load_iqr_csv(results_dir, dataset_name):
    """Load the full pipeline_data CSV. Returns the DataFrame."""
    csv_path = Path(results_dir) / f"{dataset_name}_iqr_pipeline_data.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"IQR data CSV not found: {csv_path}")
    return pd.read_csv(csv_path)


def select_pipeline_and_subject(df, pipeline, subject, rng):
    """Choose pipeline and subject, randomly if not provided."""
    available_pipelines = sorted(df["pipeline"].unique())
    available_subjects = sorted(df["subject"].unique())

    if pipeline is None:
        pipeline = rng.choice(available_pipelines)
        print(f"Randomly selected pipeline: {pipeline}")
    elif pipeline not in available_pipelines:
        raise ValueError(
            f"Pipeline '{pipeline}' not found. Available: {available_pipelines}"
        )

    if subject is None:
        subjects_for_pipeline = sorted(
            df.loc[df["pipeline"] == pipeline, "subject"].unique()
        )
        subject = rng.choice(subjects_for_pipeline)
        print(f"Randomly selected subject: {subject}")
    elif subject not in available_subjects:
        raise ValueError(
            f"Subject '{subject}' not found. Available: "
            f"{available_subjects[:10]}{'...' if len(available_subjects) > 10 else ''}"
        )

    return pipeline, subject


def filter_iqr_pool(df, pipeline, subject):
    """Filter the CSV to IQR values for one pipeline/subject."""
    mask = (df["pipeline"] == pipeline) & (df["subject"] == subject)
    values = df.loc[mask, "value"].values

    if values.size == 0:
        raise ValueError(
            f"No IQR data for pipeline='{pipeline}', subject='{subject}'."
        )

    return values


def build_cell_mapping(ds, pipeline_idx, subject_idx):
    """Map CSV row indices to dataset cell indices.

    The CSV from plot_rankings stores IQR values in cell order with NaN cells
    removed.  A cell's IQR is NaN iff all its iterations are NaN.  We reproduce
    that mask here without recomputing IQR.
    """
    data = ds.functional_connectivity.isel(
        pipeline=pipeline_idx, subject=subject_idx
    )
    iter_axis = list(data.dims).index("iteration")
    has_data = np.any(~np.isnan(data.values), axis=iter_axis)
    return np.where(has_data)[0]


def resolve_index(coordinate_array, name, label):
    """Find the integer index of a named coordinate value."""
    values = list(coordinate_array.values)
    if label not in values:
        raise ValueError(f"{name} '{label}' not found. Available: {values}")
    return values.index(label)


def extract_clean_data(ds, cell_idx, pipeline_idx, subject_idx):
    """Extract FC values for one cell, dropping NaNs."""
    raw = ds.functional_connectivity.isel(
        cell=cell_idx, pipeline=pipeline_idx, subject=subject_idx
    ).values
    return raw[~np.isnan(raw)]


def plot_two_cells(data_a, data_b, iqr_a, iqr_b, std_a, std_b,
                   edge_a, edge_b, pipeline, subject, output_dir):
    """Plot side-by-side histograms of two cells' FC distributions."""
    all_data = np.concatenate([data_a, data_b])
    x_min, x_max = np.percentile(all_data, [1, 99])
    x_range = x_max - x_min
    x_min -= 0.1 * x_range
    x_max += 0.1 * x_range

    n_bins = 20
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), sharey=False)

    # Left subplot (lower IQR) -- green
    range_a = np.max(data_a) - np.min(data_a)
    sns.histplot(
        data_a, kde=False, stat="count", alpha=0.7, color="green",
        ax=ax1, bins=n_bins,
        label=f"Range: [{np.min(data_a):.3f}, {np.max(data_a):.3f}] (D={range_a:.3f})",
    )
    ax1.set_xlim(x_min, x_max)
    ax1.set_title(
        f"{edge_a}\nIQR = {iqr_a:.4f}, STD = {std_a:.4f}",
        fontsize=14, fontweight="bold",
    )
    ax1.set_xlabel("Pearson r")
    ax1.set_ylabel("Count")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Right subplot (higher IQR) -- red
    range_b = np.max(data_b) - np.min(data_b)
    sns.histplot(
        data_b, kde=False, stat="count", alpha=0.7, color="red",
        ax=ax2, bins=n_bins,
        label=f"Range: [{np.min(data_b):.3f}, {np.max(data_b):.3f}] (D={range_b:.3f})",
    )
    ax2.set_xlim(x_min, x_max)
    ax2.set_title(
        f"{edge_b}\nIQR = {iqr_b:.4f}, STD = {std_b:.4f}",
        fontsize=14, fontweight="bold",
    )
    ax2.set_xlabel("Pearson r")
    ax2.set_ylabel("Count")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(
        f"FC distributions: {pipeline} - {subject}",
        fontsize=16, fontweight="bold",
    )
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)

    output_dir = Path(output_dir)
    output_dir.mkdir(exist_ok=True, parents=True)
    filename = f"cells_{slugify(pipeline)}_{slugify(subject)}.png"
    output_path = output_dir / filename
    plt.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)

    return output_path


def main():
    parser = argparse.ArgumentParser(
        description="Plot FC distributions for two cells using pre-computed IQR CSVs.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("nc_file", help="Path to the NetCDF file (for FC distributions)")
    parser.add_argument("--results-dir", required=True,
                        help="Directory with CSV results from plot_rankings")
    parser.add_argument("--dataset-name", required=True,
                        help="Dataset name prefix used in CSV filenames")
    parser.add_argument("--pipeline", default=None, help="Pipeline name (random if omitted)")
    parser.add_argument("--subject", default=None, help="Subject name (random if omitted)")
    parser.add_argument("--iqr", type=float, nargs=2, default=None,
                        help="Two target IQR values (finds closest matching cells)")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed for cell sampling (default: 42)")
    parser.add_argument("--output-dir", default="plots_cells",
                        help="Directory to save the plot (default: plots_cells)")
    args = parser.parse_args()

    rng = np.random.default_rng(args.seed)

    # Load pre-computed IQR values from CSV
    df = load_iqr_csv(args.results_dir, args.dataset_name)
    pipeline, subject = select_pipeline_and_subject(
        df, args.pipeline, args.subject, rng,
    )
    iqr_pool = filter_iqr_pool(df, pipeline, subject)
    print(f"Loaded {len(iqr_pool)} pre-computed IQR values from CSV")

    # Load .nc for FC distributions
    ds = xr.open_dataset(args.nc_file)
    pipeline_idx = resolve_index(ds.pipeline, "Pipeline", pipeline)
    subject_idx = resolve_index(ds.subject, "Subject", subject)

    # Map CSV row indices to dataset cell indices
    valid_cell_indices = build_cell_mapping(ds, pipeline_idx, subject_idx)
    if len(iqr_pool) != len(valid_cell_indices):
        print(f"Warning: CSV has {len(iqr_pool)} values but dataset has "
              f"{len(valid_cell_indices)} valid cells")

    # Select two cells
    if args.iqr is not None:
        target_a, target_b = sorted(args.iqr)
        idx_a = int(np.argmin(np.abs(iqr_pool - target_a)))
        idx_b = int(np.argmin(np.abs(iqr_pool - target_b)))
        print(f"Matched IQR targets {target_a:.4f} -> {iqr_pool[idx_a]:.4f}, "
              f"{target_b:.4f} -> {iqr_pool[idx_b]:.4f}")
    else:
        # Filter for cells with enough data (>= 90 non-NaN iterations)
        data = ds.functional_connectivity.isel(
            pipeline=pipeline_idx, subject=subject_idx
        )
        iter_axis = list(data.dims).index("iteration")
        non_nan_counts = np.sum(~np.isnan(data.values), axis=iter_axis)
        enough_mask = non_nan_counts[valid_cell_indices] >= 90
        enough_indices = np.where(enough_mask)[0]

        if len(enough_indices) < 2:
            raise ValueError(
                f"Only {len(enough_indices)} cells have >= 90 data points; need at least 2."
            )

        chosen = rng.choice(enough_indices, size=2, replace=False)
        idx_a, idx_b = int(chosen[0]), int(chosen[1])
        print(f"Randomly sampled cells with seed={args.seed}")

    # Get IQR values from CSV and cell indices from mapping
    iqr_a, iqr_b = iqr_pool[idx_a], iqr_pool[idx_b]
    cell_a, cell_b = int(valid_cell_indices[idx_a]), int(valid_cell_indices[idx_b])

    # Ensure cell_a has the lower IQR (green = left, red = right)
    if iqr_a > iqr_b:
        iqr_a, iqr_b = iqr_b, iqr_a
        cell_a, cell_b = cell_b, cell_a

    # Get edge names from the cell coordinate
    edge_a = str(ds.cell.values[cell_a])
    edge_b = str(ds.cell.values[cell_b])

    # Extract FC distributions
    data_a = extract_clean_data(ds, cell_a, pipeline_idx, subject_idx)
    data_b = extract_clean_data(ds, cell_b, pipeline_idx, subject_idx)

    std_a = np.std(data_a)
    std_b = np.std(data_b)

    # Plot
    output_path = plot_two_cells(
        data_a, data_b, iqr_a, iqr_b, std_a, std_b,
        edge_a, edge_b, pipeline, subject, args.output_dir,
    )

    # Summary statistics
    print(f"\nSummary Statistics:")
    print(f"Pipeline: {pipeline}")
    print(f"Subject: {subject}")
    print(f"\n{edge_a}:")
    print(f"  IQR:   {iqr_a:.4f}")
    print(f"  STD:   {std_a:.4f}")
    print(f"  Mean:  {np.mean(data_a):.4f}")
    print(f"  Range: [{np.min(data_a):.4f}, {np.max(data_a):.4f}]")
    print(f"  N:     {len(data_a)}")
    print(f"\n{edge_b}:")
    print(f"  IQR:   {iqr_b:.4f}")
    print(f"  STD:   {std_b:.4f}")
    print(f"  Mean:  {np.mean(data_b):.4f}")
    print(f"  Range: [{np.min(data_b):.4f}, {np.max(data_b):.4f}]")
    print(f"  N:     {len(data_b)}")
    print(f"\nSaved plot to: {output_path}")

    ds.close()


if __name__ == "__main__":
    main()
