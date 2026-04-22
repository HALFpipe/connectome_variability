"""
Violin plot of 1-ICC distribution across cells, per pipeline.

Uses pre-computed stats from compute_stats_xarray.py.

Examples:
    python plot_icc.py --stats-nc results/ds_oasis_stats.nc --all-pipelines
    python plot_icc.py --stats-nc results/ds_fm25_stats.nc --all-pipelines
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import xarray as xr

from utils import slugify


def plot_violins(stats_ds, pipeline_names, output_dir):
    """Violin plot: distribution of 1-ICC values across cells, one violin per pipeline."""
    data = []
    labels = []
    medians = []
    for pipeline in pipeline_names:
        vals = stats_ds["one_minus_icc"].sel(pipeline=pipeline).values.ravel()
        vals = vals[np.isfinite(vals)]
        vals = np.clip(vals, None, 1.0)
        data.append(vals)
        labels.append(pipeline)
        medians.append(np.median(vals) if vals.size > 0 else np.nan)

    # Sort pipelines by median 1-ICC
    order = np.argsort(medians)
    data = [data[i] for i in order]
    labels = [labels[i] for i in order]
    medians = [medians[i] for i in order]

    fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.7), 6))

    positions = list(range(len(data)))

    parts = ax.violinplot(data, positions=positions, showmedians=False,
                          showextrema=False)
    for body in parts["bodies"]:
        body.set_facecolor("steelblue")
        body.set_alpha(0.7)

    # Overlay boxplots
    bp = ax.boxplot(data, positions=positions, widths=0.15, patch_artist=True,
                    showfliers=False, zorder=2)
    for box in bp["boxes"]:
        box.set_facecolor("white")
        box.set_edgecolor("black")
        box.set_alpha(0.8)
    for element in ("whiskers", "caps"):
        for line in bp[element]:
            line.set_color("black")
    for line in bp["medians"]:
        line.set_color("crimson")
        line.set_linewidth(1.5)

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax.set_ylabel("1 - ICC")
    ax.set_ylim(bottom=None, top=1.0)
    ax.axhline(1.0, color="grey", linewidth=0.5, linestyle="--", alpha=0.6)
    ax.spines[["top", "right"]].set_visible(False)

    n_subjects = stats_ds.sizes.get("subject", "?")
    ax.set_title(f"1 - ICC distribution across all edges (OASIS, {n_subjects} subjects)",
                 fontsize=13, fontweight="bold")

    for label, vals in zip(labels, data):
        print(f"  {label}: {len(vals)} values plotted")

    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "OASIS_1minusICC_violins.png"
    fig.savefig(path, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved: {path}")
    return path


def main():
    parser = argparse.ArgumentParser(
        description="Violin plot of 1-ICC distribution per pipeline.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    add = parser.add_argument
    add("--stats-nc", type=Path, required=True,
        help="Pre-computed stats NetCDF from compute_stats_xarray.py")
    add("--pipeline", type=str, default=None, help="Pipeline name (default: all)")
    add("--all-pipelines", action="store_true", help="Include all pipelines")
    add("--output-dir", type=Path, default=Path("plots_icc"))
    args = parser.parse_args()

    print(f"Loading stats from {args.stats_nc}")
    stats_ds = xr.open_dataset(args.stats_nc)

    if "one_minus_icc" not in stats_ds:
        raise ValueError("Stats file missing 'one_minus_icc'. Re-run compute_stats_xarray.py.")

    pipelines = [str(p) for p in stats_ds.pipeline.values]
    pipeline_names = pipelines if args.all_pipelines else [args.pipeline or pipelines[0]]

    plot_violins(stats_ds, pipeline_names, args.output_dir)

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
