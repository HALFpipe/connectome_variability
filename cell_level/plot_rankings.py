"""
Plot the pipeline variability ranking (IQR, robust IQR, STD or robust STD) from
pre-computed statistics, built up one dimension at a time: the steps figure.
Computation is handled by compute_stats_xarray.py.

Example:
    python plot_rankings.py --stats-nc results/OASIS_stats.nc \
        --raw-nc oasis.nc --steps-pipeline icaAroma --steps-target 0.1 \
        --order-by OASIS \
        --steps-stats-nc results/4subs_stats.nc results/CNP_stats.nc \
            results/OASIS_stats.nc

See tester.ipynb to exercise the figure locally against data/ds_fm25_2.nc,
which carries the same 25 pipelines as ds000030 but only four subjects, and
the last section of plot_iqr_ranking.ipynb to preview it.
"""

import argparse
import time
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.textpath import TextPath

import xarray as xr

from utils import (
    IQR_PER_SIGMA,
    MAD_PER_SIGMA,
    METRICS,
    connectivity_array,
    read_exclusions,
)

# A metric's name in filenames (short, as in ``all_rIQRsteps.png``), on the
# axes of the steps figure, and beside panel A's bracket.  The robust IQR is
# spelled out there: its bracket spans the quartiles, its value is smaller.
METRIC_SHORT_NAMES = {
    "iqr": "IQR", "robust_iqr": "rIQR", "std": "STD", "robust_std": "rSTD",
}
METRIC_AXIS_NAMES = {
    "iqr": "IQR", "robust_iqr": "Robust IQR", "std": "STD", "robust_std": "Robust STD",
}
SPREAD_LABELS = {
    "iqr": "IQR", "robust_iqr": "IQR / 1.349", "std": "SD", "robust_std": "robust SD",
}


def figure_path(output_dir, dataset_name, metric_short, kind="", qualifier=""):
    """Where a figure is saved: ``{dataset}_{METRIC}{kind}[_{qualifier}].png``.

    *kind* names the figure (``steps``); *qualifier* is whatever else tells one
    run from another, such as the x-axis cap, and is left off when empty.
    """
    name = f"{dataset_name}_{metric_short}{kind}"
    if qualifier:
        name += f"_{qualifier}"
    return Path(output_dir) / f"{name}.png"


# ---------------------------------------------------------------------------
# Histograms over shared bins, straight from the xarray
# ---------------------------------------------------------------------------

DEFAULT_XLIM = 0.5
N_BINS = 160
RIDGE_FILL_ALPHA = 0.30
# Panel D's mean columns, and the gap before the pipeline names, in fractions
# of the ridge width (1.0 is its right edge).
STAT_COLUMN_START = 1.04
STAT_COLUMN_STEP = 0.085
STAT_LABEL_GAP = 0.02


class Profiles(NamedTuple):
    """Everything a ridge needs, precomputed from the statistics.

    summary : DataFrame indexed by pipeline, ordered least-variable first, with
        columns ``[median, mean, p99, max, frac_beyond_cap, n]``.
    proportions : (n_pipelines, n_bins) array; each row sums to the fraction of
        that pipeline's edges falling inside the binned range.
    bin_edges : (n_bins + 1,) array shared by every row.
    """

    summary: pd.DataFrame
    proportions: np.ndarray
    bin_edges: np.ndarray


def pipeline_profiles(stats_ds, metric="iqr", cap=DEFAULT_XLIM, sort_by="median") -> Profiles:
    """Histogram each pipeline's per-edge *metric* over shared bins, 0 to *cap*.

    Bins rather than a KDE: the Gaussian kernel leaks mass across the hard
    boundary at 0, where the stable pipelines live, and is slow on millions of
    values.  Peak memory is one metric array.  Open large files with
    ``cache=False``, or xarray keeps a copy of all of it while the file is open.
    """
    values = stats_ds[metric]
    pipelines = [str(p) for p in values.pipeline.values]
    # A view in the file's order: transposing would copy every number.
    by_pipeline = np.moveaxis(values.values, values.dims.index("pipeline"), 0)

    rows = []
    proportions = np.zeros((len(pipelines), N_BINS))
    for i, (pipeline, slab) in enumerate(zip(pipelines, by_pipeline)):
        edge_values = slab[~np.isnan(slab)]
        n = edge_values.size
        if n == 0:
            raise ValueError(f"Pipeline '{pipeline}' has no valid {metric} values.")
        # A count and a range, so NumPy bins by arithmetic rather than search.
        # No value is negative, so what the range leaves out lies beyond the cap.
        counts, _ = np.histogram(edge_values, bins=N_BINS, range=(0.0, cap))
        proportions[i] = counts / n
        mean, largest = float(edge_values.mean()), float(edge_values.max())
        # Partitions in place to save a copy, so it comes last.
        median, p99 = np.percentile(edge_values, (50, 99), overwrite_input=True)
        rows.append({
            "pipeline": pipeline, "median": float(median), "mean": mean,
            "p99": float(p99), "max": largest,
            "frac_beyond_cap": float((n - counts.sum()) / n), "n": int(n),
        })

    summary = pd.DataFrame(rows).set_index("pipeline").sort_values(sort_by)
    order = [pipelines.index(p) for p in summary.index]
    return Profiles(summary, proportions[order], np.linspace(0, cap, N_BINS + 1))


def _apply_metric_axis(axes, cap, ticks=None):
    """Put every axis in *axes* on one metric x-axis, 0 to *cap*, so they compare."""
    if ticks is None:
        step = 0.2 if cap >= 1.5 else 0.1 if cap >= 0.4 else 0.05
        ticks = np.arange(0, cap + step / 2, step)
    # A tolerance: a tick built by arithmetic can land a hair above the cap.
    ticks = [t for t in ticks if t <= cap + 1e-9]
    for ax in axes:
        ax.set_xlim(0, cap)
        ax.set_xticks(ticks)


# ---------------------------------------------------------------------------
# One connection of the raw repetitions, found by its regions or its label
# ---------------------------------------------------------------------------

def find_edge(raw_ds, region_a, region_b):
    """Find the one edge joining two regions, given fragments of their names.

    Atlas labels differ between datasets by prefix (``7Networks_``) and by
    network naming (``Default`` or ``DefaultA``), so fragments match where a
    label copied from another dataset would not.
    """
    labels = [str(c) for c in raw_ds.cell.values]
    matches = []
    for label in labels:
        first, last = label.split(",")[0], label.split(",")[-1]
        if (region_a in first and region_b in last) or (region_a in last and region_b in first):
            matches.append(label)
    if not matches:
        raise KeyError(
            f"No edge joins a region matching {region_a!r} to one matching "
            f"{region_b!r}. Example labels: {labels[:3]}"
        )
    if len(matches) > 1:
        raise KeyError(
            f"{len(matches)} edges match {region_a!r} x {region_b!r}; be more "
            f"specific. First few: {matches[:5]}"
        )
    return matches[0]


def select_edge(raw_ds, cell):
    """``(edge, label)`` of one edge, by position in the lower triangle or by label."""
    fc, _ = connectivity_array(raw_ds)
    if not isinstance(cell, str):
        return fc.isel(cell=cell), str(raw_ds.cell.values[cell])

    labels = [str(c) for c in raw_ds.cell.values]
    if cell not in labels:
        parts = [p.strip().removeprefix("7Networks_") for p in cell.split(",")]
        near = [lab for lab in labels if all(p in lab for p in parts)]
        raise KeyError(
            f"Edge label {cell!r} not in dataset."
            + (f" Did you mean one of {near[:5]}?" if near
               else f" Example labels: {labels[:3]}")
        )
    return fc.sel(cell=cell), cell


# ---------------------------------------------------------------------------
# The ranking of several datasets at once: one row per pipeline, one curve each
# ---------------------------------------------------------------------------

# The colours of the dataset cards in exp_design/exp_fig.py, handed out in the
# order the datasets are given: in plot_rankings.sh, 4subs, CNP and OASIS get
# blue, purple and red.
DATASET_PALETTE = ("#3A86FF", "#8338EC", "#E63946")
# Three fills stacked on one row go muddy at the alpha a single ridge uses.
DATASET_FILL_ALPHA = 0.22


def _dataset_label_x(n_datasets):
    """Where panel D's pipeline names start, right of one mean column per dataset."""
    return STAT_COLUMN_START + (n_datasets - 1) * STAT_COLUMN_STEP + STAT_LABEL_GAP


def _filled_stairs(ax, heights, edges, color, alpha):
    """A histogram as a translucent fill under a solid outline."""
    ax.stairs(heights, edges, fill=True, color=color, alpha=alpha, linewidth=0)
    ax.stairs(heights, edges, color=color, linewidth=0.8)


def _draw_dataset_ridges(axes, profiles_by_dataset, order, colors, cap):
    """Panel D: one row per pipeline of *order*, one histogram per dataset in it.

    Each curve is scaled to its own peak: the datasets hold different numbers
    of participants and connections, so a row compares shapes, not densities.
    A dataset without the pipeline gets no curve and a dash for its mean.
    """
    column_x = {label: STAT_COLUMN_START + i * STAT_COLUMN_STEP
                for i, label in enumerate(profiles_by_dataset)}
    label_x = _dataset_label_x(len(profiles_by_dataset))

    for ax, pipeline in zip(axes, order):
        for label, profiles in profiles_by_dataset.items():
            text = "-"
            if pipeline in profiles.summary.index:
                row = profiles.proportions[profiles.summary.index.get_loc(pipeline)]
                if row.max() > 0:  # zero when every value lies beyond the cap
                    _filled_stairs(ax, row / row.max(), profiles.bin_edges,
                                   colors[label], DATASET_FILL_ALPHA)
                text = f"{profiles.summary.loc[pipeline, 'mean']:.3f}"
            # The face's digits share one width, so right-aligned means line up.
            ax.text(column_x[label], 0.5, text, transform=ax.transAxes,
                    fontsize=STEPS_SMALL_SIZE, ha="right", va="center", color=colors[label])
        ax.text(label_x, 0.5, pipeline, transform=ax.transAxes,
                fontsize=STEPS_PIPELINE_SIZE, ha="left", va="center")
        ax.set_ylim(0, 1.08)
        ax.tick_params(left=False, labelleft=False)
        sns.despine(ax=ax, left=True, bottom=True)

    _apply_metric_axis(axes, cap)
    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    # Headers in each dataset's colour label its curves as well as its means,
    # so there is no legend.  A name is wider than the ~0.3 in between columns,
    # so each lies at 60 degrees, ending above its column, raised to clear it.
    for label, x in column_x.items():
        axes[0].text(x, 2.9, label, transform=axes[0].transAxes,
                     fontsize=STEPS_SMALL_SIZE, ha="right", va="bottom",
                     rotation=60, rotation_mode="anchor", color=colors[label])


def dataset_profiles(stats_by_dataset, metric, cap, order_by):
    """Profile every dataset, and rank the pipelines by *order_by*.

    Returns ``(profiles_by_dataset, order)``, *order* being panel D's rows top
    to bottom.  Each dataset is ranked by its mean, the number D prints, so its
    column reads in order.  Pipelines that one dataset has and another lacks
    are reported rather than dropped without a word.
    """
    profiles_by_dataset = {}
    for label, stats_ds in stats_by_dataset.items():
        start = time.perf_counter()
        profiles_by_dataset[label] = pipeline_profiles(
            stats_ds, metric=metric, cap=cap, sort_by="mean",
        )
        print(f"  {label}: {dict(stats_ds.sizes)} profiled in "
              f"{time.perf_counter() - start:.1f}s")

    ranked = profiles_by_dataset[order_by].summary.index
    for label, profiles in profiles_by_dataset.items():
        missing = [p for p in ranked if p not in profiles.summary.index]
        extra = [p for p in profiles.summary.index if p not in ranked]
        if missing:
            print(f"  {label} has no {missing}, so those rows lose its curve")
        if extra:
            print(f"  {label} adds {extra}, which {order_by} does not rank, "
                  "so they are not drawn")
    return profiles_by_dataset, list(ranked)


# ---------------------------------------------------------------------------
# Steps: one connection, one participant, every participant, every pipeline
# ---------------------------------------------------------------------------

# Grey marks the spread panel A measures.  Near-black marks what a panel
# carries into the next (A's connection in B, B's participant in C); unlike
# red, which is OASIS's, it is no dataset's colour.  HIGHLIGHT_FACE shades the
# row of D that C draws.
FOCUS_COLOR = "0.2"
HIGHLIGHT_COLOR = "#111111"
HIGHLIGHT_FACE = "0.93"

# Drawn at the size it prints, an A4 page less 15 mm margins either side, so
# every size below is the size on paper.
A4_TEXT_WIDTH = 180 / 25.4
# Arial, as journals ask, rather than Helvetica: matplotlib reads only the
# regular face of macOS's Helvetica.ttc, so bold comes out regular.  Then the
# free look-alikes a Linux cluster may have; DejaVu Sans ships with matplotlib.
STEPS_FONTS = ("Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans")
_INSTALLED_FONTS = {font.name for font in fontManager.ttflist}
STEPS_RC = {
    # The installed family by name, which text keeps when a notebook redraws
    # the returned figure outside these settings.
    "font.family": next(f for f in STEPS_FONTS if f in _INSTALLED_FONTS),
    "font.size": 8,
    "axes.labelsize": 8, "axes.labelcolor": "0.25",
    "axes.labelpad": 2.5, "axes.linewidth": 0.6,
    "xtick.labelsize": 7, "ytick.labelsize": 7,
    "xtick.color": "0.25", "ytick.color": "0.25",
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.pad": 2, "ytick.major.pad": 2,
    "legend.fontsize": 7,
}
STEPS_LETTER = dict(fontsize=12, fontweight="bold", color="#222222")
STEPS_PIPELINE_SIZE = 8
STEPS_SMALL_SIZE = 6.5


def _spread(values, metric):
    """``(value, (low, high))``: one connection's *metric* and the span A brackets.

    Computed as compute_stats does (linear quantiles, ``ddof=0``), so it can
    be checked against the statistics file.
    """
    if metric == "std":
        mean, std = np.mean(values), np.std(values)
        return std, (mean - std, mean + std)
    if metric == "robust_std":
        median = np.median(values)
        robust_std = np.median(np.abs(values - median)) / MAD_PER_SIGMA
        return robust_std, (median - robust_std, median + robust_std)
    q1, q3 = np.quantile(values, (0.25, 0.75))
    scale = {"iqr": 1.0, "robust_iqr": IQR_PER_SIGMA}[metric]
    return (q3 - q1) / scale, (q1, q3)


def _position(coordinate, label, what):
    """Index of *label* along *coordinate*, compared as strings, as IDs may be numbers."""
    labels = [str(value) for value in coordinate.values]
    if str(label) not in labels:
        raise KeyError(f"{what} {label!r} not found. The first few: {labels[:5]}")
    return labels.index(str(label))


def _closest_edge(stats_ds, metric, pipeline, subject_position, target):
    """``(label, value)`` of the first connection whose *metric* is nearest *target*."""
    values = stats_ds[metric].sel(pipeline=pipeline).isel(subject=subject_position).values
    distance = np.abs(values - target)
    if np.isnan(distance).all():
        raise ValueError(f"Every {metric} value under {pipeline} is NaN.")
    index = int(np.nanargmin(distance))
    return str(stats_ds.cell.values[index]), float(values[index])


def _extreme_edge(stats_ds, metric, pipeline):
    """``(subject, cell, value)`` of the largest *metric* under *pipeline*."""
    values = stats_ds[metric].sel(pipeline=pipeline).transpose("cell", "subject")
    array = values.values
    if np.isnan(array).all():
        raise ValueError(f"Every {metric} value under {pipeline} is NaN.")
    cell, subject = np.unravel_index(np.nanargmax(array), array.shape)
    return (str(values.subject.values[subject]), str(values.cell.values[cell]),
            float(array[cell, subject]))


@plt.rc_context(STEPS_RC)
def plot_ranks_steps(stats_by_dataset, raw_ds, cell, dataset, pipeline, order_by,
                     subject=None, metric="iqr", output_dir="plots",
                     xlim=DEFAULT_XLIM, target_value=None, extreme=False,
                     exclusions=None):
    """Build the multi-dataset ranking up one dimension at a time.

    For *pipeline* of *dataset* (a key of *stats_by_dataset*):

    A   one participant, one connection: the Pearson r of every repetition in
        *raw_ds*, with the span the metric measures bracketed;
    B   that participant, every connection: the density of the metric, with a
        tick where A's connection falls;
    C   every participant, every connection: the pooled density, with B's
        participant outlined inside it;
    D   the ranking: every pipeline of every dataset, rows ranked by
        *order_by*, with the row C draws shaded.

    Panel A draws *cell* (an index or atlas label), the connection whose
    metric is nearest *target_value*, or, with *extreme*, the largest metric
    of the pipeline, which also picks *subject* (otherwise the first); give
    exactly one.  A's value is read from the statistics and checked against
    the raw repetitions, less those *exclusions* (from ``read_exclusions``)
    leaves out of the participant, as compute_stats left them out of the
    statistics.  Returns the figure.
    """
    metric_short = METRIC_SHORT_NAMES[metric]
    axis_name = METRIC_AXIS_NAMES[metric]
    Path(output_dir).mkdir(parents=True, exist_ok=True)

    chosen = [name for name, given in (("cell", cell is not None),
                                       ("target_value", target_value is not None),
                                       ("extreme", extreme)) if given]
    if len(chosen) != 1:
        raise ValueError(
            "Panel A needs exactly one connection: give cell, target_value or "
            f"extreme, not {chosen or 'none of them'}."
        )
    if extreme and subject is not None:
        raise ValueError(
            f"extreme picks the participant as well, so it cannot be asked for "
            f"{subject!r}."
        )
    for name, label in (("dataset", dataset), ("order_by", order_by)):
        if label not in stats_by_dataset:
            raise KeyError(
                f"{name}={label!r} is not one of the datasets: {list(stats_by_dataset)}"
            )
    stats_ds = stats_by_dataset[dataset]
    if pipeline not in stats_ds.pipeline.values:
        raise KeyError(
            f"Pipeline {pipeline!r} is not in {dataset}. "
            f"Available: {sorted(map(str, stats_ds.pipeline.values))}"
        )
    # Before any dataset is profiled, which takes minutes on the large ones.
    stale = [label for label, ds in stats_by_dataset.items() if metric not in ds]
    if stale:
        raise KeyError(
            f"No {metric!r} in the statistics of {stale}; re-run "
            "compute_stats_xarray.py on them."
        )

    if extreme:
        subject, cell, largest = _extreme_edge(stats_ds, metric, pipeline)
        print(f"  largest {metric_short} of {pipeline} in {dataset}: {largest:.4f}")
    elif subject is None:
        subject = str(stats_ds.subject.values[0])
    print(f"  participant: {subject}")
    # A cluster without Arial falls back to another of STEPS_FONTS.
    print(f"  font: {STEPS_RC['font.family']}")
    stats_subject = _position(stats_ds.subject, subject, f"Subject in {dataset}")
    raw_subject = _position(raw_ds.subject, subject, "Subject in the raw file")
    if target_value is not None:
        cell, nearest = _closest_edge(stats_ds, metric, pipeline, stats_subject, target_value)
        # The largest as well, so a target the data never reach is plain to see.
        largest = float(stats_ds[metric].sel(pipeline=pipeline).max())
        print(f"  connection with the {metric_short} nearest {target_value}: "
              f"{nearest:.4f} (the largest in {dataset} is {largest:.4f})")

    colors = {label: DATASET_PALETTE[i % len(DATASET_PALETTE)]
              for i, label in enumerate(stats_by_dataset)}
    color = colors[dataset]
    profiles_by_dataset, order = dataset_profiles(stats_by_dataset, metric, xlim, order_by)
    if pipeline not in order:
        raise KeyError(f"Pipeline {pipeline!r} is not in the {order_by} ranking.")
    pooled = profiles_by_dataset[dataset]
    edges = pooled.bin_edges
    bin_width = edges[1] - edges[0]

    # --- A: the repetitions of one connection, and the metric they give ---
    edge, edge_label = select_edge(raw_ds, cell)
    print(f"  example edge {cell!r} -> {edge_label}")
    repetitions = edge.sel(pipeline=pipeline).isel(subject=raw_subject).values
    excluded = sorted(set((exclusions or {}).get(str(subject).removeprefix("sub-"), [])))
    if excluded:
        print(f"  leaving out {len(excluded)} excluded repetitions of {subject}")
    repetitions = np.delete(repetitions, excluded)
    repetitions = repetitions[~np.isnan(repetitions)]
    if repetitions.size == 0:
        raise ValueError(f"{subject} has no repetitions of {edge_label} under {pipeline}.")
    value = float(
        stats_ds[metric].sel(cell=edge_label, pipeline=pipeline).isel(subject=stats_subject)
    )
    recomputed, span = _spread(repetitions, metric)
    if not np.isclose(value, recomputed, rtol=1e-6, atol=1e-9):
        raise ValueError(
            f"The {metric} of {edge_label} for {subject} under {pipeline} is "
            f"{value} in the statistics of {dataset} but {recomputed} from the "
            "raw repetitions: the two files do not come from the same data."
        )
    if value > xlim:
        print(f"  note: its {metric_short} of {value:.3f} lies beyond the "
              f"x-axis cap of {xlim}, so panel B draws no tick for it")

    # --- B: every connection of that participant; C: of every one, D's row ---
    subject_density = pipeline_profiles(
        stats_ds.isel(subject=[stats_subject]).sel(pipeline=[pipeline]),
        metric=metric, cap=xlim,
    ).proportions[0] / bin_width
    pooled_density = pooled.proportions[pooled.summary.index.get_loc(pipeline)] / bin_width

    # --- Layout, in inches, so the figure is exactly as wide as the page ---
    n_pipelines = len(order)
    width = A4_TEXT_WIDTH
    # Left: A's count label and ticks.  Between the top panels: B's and C's
    # density labels.  Right: half of C's last tick label.
    left, right_pad, top_right_pad, panel_gap = 0.40, 0.06, 0.12, 0.5
    # Top to bottom: letters and headings; A to C; their axis labels, D's
    # letter and the diagonal dataset headers; D's rows; D's axis label.
    top_margin, panel_height, gap, row_height, bottom_margin = 0.36, 1.65, 1.0, 0.24, 0.38
    ridges_top = top_margin + panel_height + gap
    height = ridges_top + n_pipelines * row_height + bottom_margin
    fig = plt.figure(figsize=(width, height))

    panel_width = (width - left - top_right_pad - 2 * panel_gap) / 3
    top = fig.add_gridspec(
        1, 3, left=left / width, right=1 - top_right_pad / width,
        top=1 - top_margin / height,
        bottom=1 - (top_margin + panel_height) / height,
        wspace=panel_gap / panel_width,
    )
    one_ax = fig.add_subplot(top[0])
    subject_ax = fig.add_subplot(top[1])
    pool_ax = fig.add_subplot(top[2], sharex=subject_ax)

    # D's ridge width is solved for so that the widest pipeline name ends at
    # the page edge.
    font = FontProperties(size=STEPS_PIPELINE_SIZE)
    name_width = max(TextPath((0, 0), name, prop=font).get_extents().width
                     for name in order) / 72
    ridge_width = (width - left - right_pad - name_width) / _dataset_label_x(
        len(profiles_by_dataset)
    )
    ridge_gs = fig.add_gridspec(
        n_pipelines, 1, left=left / width, right=(left + ridge_width) / width,
        top=1 - ridges_top / height, bottom=bottom_margin / height, hspace=0.05,
    )
    ridge_axes = [fig.add_subplot(ridge_gs[0])]
    ridge_axes += [fig.add_subplot(ridge_gs[i], sharex=ridge_axes[0])
                   for i in range(1, n_pipelines)]

    # --- A, with headroom above the tallest bar for the bracket and its label ---
    counts, _, _ = one_ax.hist(
        repetitions, bins=25, color=color, histtype="stepfilled",
        alpha=0.45, edgecolor=color, linewidth=0.6,
    )
    one_ax.set_ylim(0, counts.max() * 1.45)
    one_ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    bracket_y = counts.max() * 1.12
    one_ax.vlines(span, 0, bracket_y, color=FOCUS_COLOR, linestyle="--", linewidth=0.8)
    one_ax.annotate(
        "", xy=(span[0], bracket_y), xytext=(span[1], bracket_y),
        arrowprops=dict(arrowstyle="<->", color=FOCUS_COLOR, linewidth=0.8,
                        mutation_scale=7, shrinkA=0, shrinkB=0),
    )
    one_ax.text(np.mean(span), counts.max() * 1.17, f"{SPREAD_LABELS[metric]} = {value:.3f}",
                ha="center", va="bottom", fontsize=7.5, color=FOCUS_COLOR)
    one_ax.set_xlabel("Pearson r")
    one_ax.set_ylabel("Count")

    # --- B ---
    _filled_stairs(subject_ax, subject_density, edges, color, RIDGE_FILL_ALPHA)
    subject_ax.vlines(
        value, 0, 0.25, transform=subject_ax.get_xaxis_transform(),
        color=HIGHLIGHT_COLOR, linewidth=1.6, label="connection in A",
    )
    subject_ax.set_ylim(0, subject_density.max() * 1.08)

    # --- C, the participant a touch heavier than the pool they are part of ---
    _filled_stairs(pool_ax, pooled_density, edges, color, RIDGE_FILL_ALPHA)
    pool_ax.stairs(subject_density, edges, color=HIGHLIGHT_COLOR, linewidth=0.9,
                   label="participant in B")
    pool_ax.set_ylim(0, max(pooled_density.max(), subject_density.max()) * 1.08)

    for ax in (subject_ax, pool_ax):
        ax.set_xlabel(axis_name)  # what each value pools, the heading says
        ax.set_ylabel("Density")
        ax.legend(frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.2)
    # A third of the page wide, so at most six ticks rather than D's step.
    step = next((s for s in (0.05, 0.1, 0.2, 0.5) if xlim / s + 1 <= 6), 1.0)
    _apply_metric_axis([subject_ax, pool_ax], xlim, ticks=np.arange(0, xlim + step / 2, step))
    for ax, heading in ((one_ax, "one participant, one connection"),
                        (subject_ax, "one participant, all connections"),
                        (pool_ax, "all participants, all connections")):
        for spine in ax.spines.values():
            spine.set_color("0.7")
        sns.despine(ax=ax)
        ax.annotate(heading, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 4), textcoords="offset points",
                    ha="left", va="baseline", color="#222222")

    # --- D: the ranking, with the row C draws picked out ---
    _draw_dataset_ridges(ridge_axes, profiles_by_dataset, order, colors, xlim)
    ridge_axes[order.index(pipeline)].set_facecolor(HIGHLIGHT_FACE)
    ridge_axes[-1].set_xlabel(f"{axis_name}s of all connections for all participants")

    for ax, letter in ((one_ax, "A"), (subject_ax, "B"), (pool_ax, "C"),
                       (ridge_axes[0], "D")):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 14), textcoords="offset points",
                    ha="left", va="baseline", **STEPS_LETTER)

    # Saved at its exact size, not cropped, so it is the width the fonts were
    # chosen for.  A cap other than the usual goes in the name, so the capped
    # figure and one drawn out to the end of the tails can sit side by side.
    output_path = figure_path(
        output_dir, "all", metric_short, "steps",
        qualifier="" if xlim == DEFAULT_XLIM else f"xlim{xlim:g}",
    )
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {metric_short} steps figure ({width * 25.4:.0f} x "
          f"{height * 25.4:.0f} mm): {output_path}")

    # What the figure cannot say for itself: which connection it draws, and
    # the numbers behind the tails and what lies beyond the cap.
    provenance = [
        f"figure: {output_path.name}",
        f"metric: {metric}",
        f"x-axis cap: {xlim}",
        f"panels A-C: {dataset}, {pipeline}, participant {subject}",
        f"connection: {edge_label}",
        f"value: {value:.4f}",
        f"repetitions in panel A: {repetitions.size} ({len(excluded)} excluded)",
        "exclusions in the statistics: " + ", ".join(
            f"{label} {ds.attrs.get('exclusions', 'unrecorded')}"
            for label, ds in stats_by_dataset.items()
        ),
        f"panel D: {', '.join(profiles_by_dataset)} (rows ranked by {order_by})",
        "",
        "Per pipeline and dataset, over every connection of every participant.",
        "mean, median, p99 and max are of all values; frac_beyond_cap counts",
        f"those above the cap of {xlim}, which are drawn nowhere.",
        "",
        "",
    ]
    table = pd.concat(
        {label: profiles.summary for label, profiles in profiles_by_dataset.items()},
        names=["dataset"],
    )
    provenance_path = output_path.with_suffix(".txt")
    provenance_path.write_text(
        "\n".join(provenance) + table.to_csv(sep="\t", float_format="%.6f")
    )
    print(f"  and what it draws: {provenance_path}")
    return fig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def dataset_label(path: Path) -> str:
    """What a dataset is called in the figures: its filename, minus the rest."""
    return path.stem.removesuffix("_stats")


def parse_args():
    parser = argparse.ArgumentParser(
        description="Plot the steps figure from pre-computed statistics. Panels "
                    "A to C unpack one pipeline of the dataset --stats-nc and "
                    "--raw-nc hold, and panel D is the ranking of every "
                    "dataset in --steps-stats-nc.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--stats-nc", type=Path, required=True,
                        help="Pre-computed stats NetCDF from compute_stats_xarray.py")
    parser.add_argument("--metric", choices=METRICS, default="iqr")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="Name of the --stats-nc dataset in panel D and to "
                             "--order-by (default: derived from its filename)")
    parser.add_argument("--plot-dir", type=Path, default=Path("plots_ranks"))
    parser.add_argument("--xlim", type=float, default=DEFAULT_XLIM,
                        help=f"Upper x-axis limit (default: {DEFAULT_XLIM}). A "
                             "cap other than the default is added to the "
                             "figure's name, and the fraction of connections "
                             "beyond it is written to its .txt.")
    parser.add_argument("--raw-nc", type=Path, required=True,
                        help="Raw connectivity NetCDF (with the repetition "
                             "dimension) of the dataset --stats-nc summarises")
    cell = parser.add_mutually_exclusive_group()
    cell.add_argument("--cell-index", type=int, default=76626,
                      help="Connection of panel A, by position (default: 76626, "
                           "PCC/mPFC right hemisphere in the 400-ROI atlas -- NOT "
                           "the same connection in a 434-ROI atlas)")
    cell.add_argument("--cell-label", type=str, default=None,
                      help="Connection of panel A, by atlas label. Atlas-size "
                           "independent, so prefer this across datasets.")
    cell.add_argument("--cell-regions", type=str, nargs=2, default=None,
                      metavar=("REGION_A", "REGION_B"),
                      help="Connection of panel A, by two fragments of the region "
                           "names. Survives prefix and 7- vs 17-network naming "
                           "differences, so this is the most portable option.")
    parser.add_argument("--steps-pipeline", type=str, required=True, metavar="NAME",
                        help="Pipeline that panels A to C unpack")
    parser.add_argument("--steps-subject", type=str, default=None, metavar="ID",
                        help="Participant of panels A and B (default: the first)")
    picked = parser.add_mutually_exclusive_group()
    picked.add_argument("--steps-target", type=float, default=None, metavar="VALUE",
                        help="Draw in panel A the connection whose --metric, for "
                             "that participant and pipeline, lies nearest VALUE "
                             "(default: the --cell-* connection)")
    picked.add_argument("--steps-extreme", action="store_true",
                        help="Draw in panel A the largest --metric of that "
                             "pipeline over every participant and connection, "
                             "which also settles whom panels A and B are of, so "
                             "it cannot be combined with --steps-subject")
    parser.add_argument("--exclusions", type=Path, default=None,
                        help="TSV of (subject, repetition) pairs of the --raw-nc "
                             "dataset to leave out of panel A: the file given "
                             "to compute_stats_xarray.py for --stats-nc "
                             "(default: every repetition)")
    parser.add_argument("--steps-stats-nc", type=Path, nargs="+", default=None,
                        metavar="STATS_NC",
                        help="Stats files drawn in panel D, in the order they "
                             "should be drawn, each named after its file "
                             "(default: --stats-nc alone)")
    parser.add_argument("--order-by", type=str, default=None, metavar="NAME",
                        help="Dataset whose ranking sets the rows of panel D "
                             "(default: the dataset of --stats-nc)")
    return parser.parse_args()


def main():
    args = parse_args()
    stats_nc = args.stats_nc
    if not stats_nc.exists():
        raise FileNotFoundError(f"Statistics file not found: {stats_nc}")

    # Checked before anything is read, so a run that cannot draw what it was
    # asked for says so at once rather than after the datasets are profiled.
    if not args.raw_nc.exists():
        raise FileNotFoundError(f"Raw connectivity file not found: {args.raw_nc}")
    if args.steps_extreme and args.steps_subject is not None:
        raise ValueError(
            "--steps-extreme picks the participant as well, so it cannot be "
            f"combined with --steps-subject {args.steps_subject}."
        )

    exclusions = read_exclusions(args.exclusions) if args.exclusions else None

    dataset_name = args.dataset_name or dataset_label(stats_nc)
    print(f"Loading pre-computed stats from {stats_nc}")
    stats_ds = xr.open_dataset(stats_nc)
    print(f"  {dict(stats_ds.sizes)}")

    print(f"Loading raw connectivity from {args.raw_nc}")
    raw_ds = xr.open_dataset(args.raw_nc)
    if args.steps_target is not None or args.steps_extreme:
        cell = None  # picked from the statistics instead
    elif args.cell_regions is not None:
        cell = find_edge(raw_ds, *args.cell_regions)
    elif args.cell_label is not None:
        cell = args.cell_label
    else:
        cell = args.cell_index

    # Panel D draws every dataset given; panels A to C unpack the one
    # --stats-nc holds, which is already open.
    paths = args.steps_stats_nc or [stats_nc]
    labels = [dataset_name if path == stats_nc else dataset_label(path) for path in paths]
    if dataset_name not in labels:
        raise ValueError(
            f"--steps-stats-nc has {labels}, none of which is "
            f"{dataset_name!r}, the dataset panels A to C unpack. Panel "
            "D has to draw it too, so add its statistics file."
        )
    others = {}
    for label, path in zip(labels, paths):
        if label == dataset_name or label in others:
            continue
        if not path.exists():
            raise FileNotFoundError(f"Statistics file not found: {path}")
        print(f"Loading {path}")
        # cache=False, or xarray holds every dataset until the process
        # ends rather than the one being profiled.
        others[label] = xr.open_dataset(path, cache=False)

    plot_ranks_steps(
        {label: others.get(label, stats_ds) for label in labels},
        raw_ds, cell,
        dataset=dataset_name,
        pipeline=args.steps_pipeline,
        order_by=args.order_by or dataset_name,
        subject=args.steps_subject,
        metric=args.metric, output_dir=args.plot_dir, xlim=args.xlim,
        target_value=args.steps_target,
        extreme=args.steps_extreme,
        exclusions=exclusions,
    )

    print("Done.")


if __name__ == "__main__":
    main()
