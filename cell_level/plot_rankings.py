"""
Plot pipeline variability rankings (IQR, robust IQR, STD or robust STD) from
pre-computed statistics.

Computation is handled by compute_stats_xarray.py, which saves a NetCDF file.

Examples:
    python plot_rankings.py --stats-nc results/ds_fm25_stats.nc --plot-dir plots_ranks
    python plot_rankings.py --stats-nc results/OASIS_stats.nc --metric std --overall-only
    python plot_rankings.py --stats-nc results/OASIS_stats.nc --figures steps \
        --raw-nc oasis.nc --steps-pipeline icaAroma --steps-target 0.1 \
        --order-by OASIS \
        --steps-stats-nc results/4subs_stats.nc results/CNP_stats.nc \
            results/OASIS_stats.nc

See tester.ipynb to exercise every plot locally against data/ds_fm25_2.nc, which
carries the same 25 pipelines as ds000030 but only four subjects, and the last
section of plot_iqr_ranking.ipynb to preview the steps figure.
"""

import argparse
import time
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.font_manager import FontProperties, fontManager
from matplotlib.textpath import TextPath

import xarray as xr

from utils import (
    IQR_PER_SIGMA,
    MAD_PER_SIGMA,
    METRICS,
    connectivity_array,
    slugify,
    stats_to_dataframes,
)

# What a metric is called in a filename.  Kept short, since it is the metric
# part of every figure's name: ``ds000030_rIQR.png``.
METRIC_SHORT_NAMES = {
    "iqr": "IQR", "robust_iqr": "rIQR", "std": "STD", "robust_std": "rSTD",
}

# What a metric is called on the axes of the steps figure, where there is room
# to spell it out.
METRIC_AXIS_NAMES = {
    "iqr": "IQR", "robust_iqr": "Robust IQR", "std": "STD", "robust_std": "Robust STD",
}


def _validate_metric(metric: str) -> str:
    metric = metric.lower()
    if metric not in METRICS:
        raise ValueError(f"Unsupported metric '{metric}'. Must be one of: {METRICS}")
    return metric


def _metric_short_name(metric: str) -> str:
    return METRIC_SHORT_NAMES[metric]

def _subject_qualifier(subject):
    """The subject a figure is about, or nothing at all when it pools them."""
    return "" if subject is None else slugify(subject)


def figure_path(output_dir, dataset_name, metric_short, kind="", qualifier=""):
    """Where a figure is saved: ``{dataset}_{METRIC}{kind}[_{qualifier}].png``.

    Short and predictable, so a plot directory sorts by dataset and then by
    metric: ``ds000030_IQRkde.png`` is the ranking and ``all_IQRsteps.png``
    the figure that unpacks it.  *kind* names the figure and is empty for the
    ranking itself; *qualifier* carries whatever else distinguishes one run
    from another, such as the subject, and is left off when nothing does.
    """
    name = f"{dataset_name}_{metric_short}{kind}"
    if qualifier:
        name += f"_{qualifier}"
    return Path(output_dir) / f"{name}.png"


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

    if subject is not None:
        avgs_df = all_avgs_df[all_avgs_df["subject"] == subject]
        data_df = all_data_df[all_data_df["subject"] == subject]
        plot_title = (f"{dataset_name} - {metric_short} Distributions "
                      f"(Subject: {subject})")
    else:
        avgs_df = all_avgs_df.groupby("pipeline", as_index=False)[avg_column].mean()
        data_df = all_data_df
        n_subjects = all_avgs_df["subject"].nunique()
        plot_title = (f"{dataset_name} - {metric_short} Distributions "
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

    output_path = figure_path(output_dir, dataset_name, metric_short, "kde",
                              _subject_qualifier(subject))
    g.figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(g.figure)
    print(f"Saved {metric_short} distribution plot: {output_path}")

    return g


# ---------------------------------------------------------------------------
# Histograms over shared bins, straight from the xarray
# ---------------------------------------------------------------------------

# The x-axis is evenly spaced and stops at 0.5 rather than at the largest
# value in the data.  The per-edge IQRs are zero-bounded and heavily
# right-skewed, so covering the whole range spends most of the axis on a tail
# that a fraction of a percent of the edges reach, and leaves the pipelines
# crowded into the first tenth of it.  The cap hides nothing from the reader:
# the fraction of edges beyond it is printed against each row.
DEFAULT_XLIM = 0.5
DEFAULT_BINS = 160

RIDGE_FILL_ALPHA = 0.30

# Panel letters, in the style of a journal figure: the letter carries the
# reference and the caption carries the prose, so the figure needs no titles.
PANEL_LABEL = dict(fontsize=20, fontweight="bold", color="#222222")

# Right-hand annotation columns, in axes fraction (1.0 is the ridge's right edge).
# Only the columns that carry something are laid out, so an all-zero tail column
# does not push the numbers into the panels next door.
STAT_COLUMN_START = 1.04
STAT_COLUMN_STEP = 0.085
# Gap left between the last number and right-hand row labels, same units.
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


def pipeline_profiles(
    stats_ds,
    metric="iqr",
    subject=None,
    cap=DEFAULT_XLIM,
    n_bins=DEFAULT_BINS,
    sort_by="median",
) -> Profiles:
    """Summarise per-edge variability per pipeline, straight from the xarray.

    Histograms over shared bins replace the kernel density estimate that
    ``plot_ranks`` draws.  A KDE of ~18 million zero-bounded, right-skewed
    values is both expensive and biased exactly where it matters: the Gaussian
    kernel leaks mass across the hard boundary at 0, which is where the stable
    pipelines live.  Binning is exact, needs no bandwidth, and is fast enough
    that it does not need the intermediate 17 GB DataFrame.

    Three things keep it that way on the large datasets, where one metric is
    ~200 million numbers: the array is read once and left in the order the
    file stores it, since transposing it to put the pipelines first costs a
    second full copy of those numbers and buys nothing; each pipeline is taken
    out as a view and only the values that survive the NaN filter are copied;
    and the two percentiles come from one partition of that copy rather than
    from a sort apiece.

    Peak memory is one metric array.  For the large files, open them with
    ``xr.open_dataset(path, cache=False)``: xarray otherwise keeps its own
    copy of everything read here for as long as the dataset is open, which
    turns profiling three datasets in a row into holding all three at once.
    """
    metric = _validate_metric(metric)
    values = stats_ds[metric]
    if subject is not None:
        values = values.sel(subject=[subject])
    pipeline_axis = values.dims.index("pipeline")
    pipelines = [str(p) for p in values.pipeline.values]
    array = values.values

    if cap is None:
        cap = float(np.nanmax(array))
    edges = np.linspace(0, cap, n_bins + 1)

    rows = []
    proportions = np.zeros((len(pipelines), n_bins))
    for i, pipeline in enumerate(pipelines):
        index = [slice(None)] * array.ndim
        index[pipeline_axis] = i
        slab = array[tuple(index)]
        edge_values = slab[~np.isnan(slab)]
        if edge_values.size == 0:
            raise ValueError(f"Pipeline '{pipeline}' has no valid {metric} values.")

        # Equal-width bins given as a count and a range, not as an array of
        # edges: NumPy then places each value by arithmetic instead of by
        # binary search against the edges.
        counts, _ = np.histogram(edge_values, bins=n_bins, range=(0.0, cap))
        proportions[i] = counts / edge_values.size
        # What the histogram left out is exactly what lies beyond the cap:
        # its range starts at 0 and both metrics are non-negative, so nothing
        # can fall out of it from below.  Counting the tail again would be
        # another pass over every value.
        beyond = edge_values.size - counts.sum()

        # Keyed in the order the summary documents; the two percentiles are
        # filled in below, once nothing reads the values any more.
        row = {
            "pipeline": pipeline,
            "median": None,
            "mean": float(edge_values.mean()),
            "p99": None,
            "max": float(edge_values.max()),
            "frac_beyond_cap": float(beyond / edge_values.size),
            "n": int(edge_values.size),
        }
        # Destructive, and so last: partitioning in place saves a copy of
        # every value, and nothing reads *edge_values* after this.
        median, p99 = np.percentile(edge_values, (50, 99), overwrite_input=True)
        row["median"], row["p99"] = float(median), float(p99)
        rows.append(row)

    summary = pd.DataFrame(rows).set_index("pipeline")
    if sort_by not in summary.columns:
        raise ValueError(f"Cannot sort by '{sort_by}'. Options: {list(summary.columns)}")
    summary = summary.sort_values(sort_by, ascending=True)

    order = [pipelines.index(p) for p in summary.index]
    return Profiles(summary, proportions[order], edges)


def _apply_metric_axis(axes, cap, ticks=None):
    """Put every axis in *axes* on the same metric x-axis, 0 to *cap*.

    Two panels are only comparable at a glance if they carry the same axis,
    and that is a decision about the axis rather than about what is drawn on
    it, so it lives here rather than in each plotting function.  Ticks are
    evenly spaced, at a step chosen to suit *cap*.

    *ticks* overrides the default positions, which crowd together in a panel
    narrower than the ranking plot's ridge column.
    """
    if ticks is None:
        step = 0.2 if cap >= 1.5 else 0.1 if cap >= 0.4 else 0.05
        ticks = np.arange(0, cap + step / 2, step)
    # A tolerance, because a tick built by arithmetic (0.1 + 0.1 + 0.1) can
    # land a hair above a cap it is meant to sit exactly on.
    ticks = [t for t in ticks if t <= cap + 1e-9]

    for ax in axes:
        ax.set_xlim(0, cap)
        ax.set_xticks(ticks)


def _pooled_metric_label(metric_name):
    """X-axis under the ridges: one value per connection per participant.

    Written out in full rather than as "per-edge", which readers outside the
    project reliably mistake for one number per pipeline.
    """
    return f"{metric_name}s of all connections for all participants"


# ---------------------------------------------------------------------------
# One connection of the raw repetitions, found by its regions or its label
# ---------------------------------------------------------------------------

def find_edge(raw_ds, region_a, region_b):
    """Find the one edge joining two regions, given fragments of their names.

    Atlas labels differ between datasets by prefix (``7Networks_``,
    ``Schaefer2018_17Networks_``) and by network naming (``Default`` in the
    7-network parcellation, ``DefaultA`` in the 17-network one), so a literal
    label copied from one dataset rarely matches another.  Matching on
    fragments survives all of that.

    >>> find_edge(ds, "RH_Default", "PFCm")           # doctest: +SKIP
    '7Networks_RH_Default_pCunPCC_1, 7Networks_RH_Default_PFCdPFCm_4'
    """
    labels = [str(c) for c in raw_ds.cell.values]
    matches = [
        lab for lab in labels
        if any(region_a in x and region_b in y
               for x, y in ((lab.split(",")[0], lab.split(",")[-1]),
                            (lab.split(",")[-1], lab.split(",")[0])))
    ]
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
    """Select one edge by integer position or by its atlas label.

    Prefer the label: an index is a position in the lower triangle, so the same
    number denotes a different ROI pair as soon as the atlas size changes.
    """
    fc, repetition_dim = connectivity_array(raw_ds)
    if not isinstance(cell, str):
        return fc.isel(cell=cell), repetition_dim, str(raw_ds.cell.values[cell])

    labels = [str(c) for c in raw_ds.cell.values]
    if cell not in labels:
        # Atlas labels differ between datasets by prefix ("7Networks_") and by
        # ROI numbering, so a miss is easy and worth diagnosing properly.
        parts = [p.strip().removeprefix("7Networks_") for p in cell.split(",")]
        near = [lab for lab in labels if all(p in lab for p in parts)]
        raise KeyError(
            f"Edge label {cell!r} not in dataset."
            + (f" Did you mean one of {near[:5]}?" if near
               else f" Example labels: {labels[:3]}")
        )
    return fc.sel(cell=cell), repetition_dim, cell


# ---------------------------------------------------------------------------
# The ranking of several datasets at once: one row per pipeline, one curve each
# ---------------------------------------------------------------------------

# One colour per dataset in the ranking column: the colours of the dataset cards
# in exp_design/exp_fig.py (4subs, CNP, OASIS-3), so a dataset looks the same in
# both figures.  Handed out in the order the datasets are given, which in
# plot_rankings.sh is 4subs, CNP, OASIS: blue, purple and red.
DATASET_PALETTE = ("#3A86FF", "#8338EC", "#E63946")

# Three fills stacked on one row go muddy at the alpha a single ridge uses.
DATASET_FILL_ALPHA = 0.22


def _dataset_label_x(n_datasets):
    """Where the pipeline names start, in fractions of the ridge width.

    Right of one mean column per dataset.  A figure that has to fit its names
    inside a fixed page width solves for the ridge width from this.
    """
    return STAT_COLUMN_START + (n_datasets - 1) * STAT_COLUMN_STEP + STAT_LABEL_GAP


def _draw_dataset_ridges(axes, profiles_by_dataset, order, dataset_colors,
                         label_size=11, stat_size=None, line_width=1.1,
                         header_rotation=30, header_y=1.6):
    """One row per pipeline, one filled histogram per dataset drawn inside it.

    *order* lists the pipelines top row first, as ranked by whichever dataset
    the caller chose, and *axes* must be as long.  Every curve is scaled to
    its own peak: the datasets hold different numbers of participants and
    connections, so their densities were never comparable, and what a row
    shows is the shape each dataset has for that pipeline.

    A dataset that does not have one of the pipelines contributes no curve to
    that row and a dash in its mean column.

    *label_size* is the size of the pipeline names; *stat_size*, of the means
    and the dataset headers, defaults to three points smaller.  Steepen
    *header_rotation* when the columns are too close for the headers to lie
    flatter without running into each other.  A header hangs down and to the
    left of its column's top, *header_y* in heights of the first row, so a
    steeper one needs that raised to clear the numbers beneath it.
    """
    if stat_size is None:
        stat_size = label_size - 3

    caps = {label: p.bin_edges[-1] for label, p in profiles_by_dataset.items()}
    if len(set(caps.values())) != 1:
        raise ValueError(
            f"The datasets must share one x-axis cap to be drawn together: {caps}."
        )
    cap = next(iter(caps.values()))

    column_x = {
        label: STAT_COLUMN_START + i * STAT_COLUMN_STEP
        for i, label in enumerate(profiles_by_dataset)
    }
    label_x = _dataset_label_x(len(profiles_by_dataset))

    for ax, pipeline in zip(axes, order):
        for label, profiles in profiles_by_dataset.items():
            color = dataset_colors[label]
            if pipeline in profiles.summary.index:
                row = profiles.proportions[profiles.summary.index.get_loc(pipeline)]
                # A pipeline can have every value beyond the cap, leaving the
                # row empty; there is then nothing to scale, and only the
                # mean is printed.
                if row.max() > 0:
                    heights = row / row.max()
                    ax.stairs(heights, profiles.bin_edges, fill=True,
                              color=color, alpha=DATASET_FILL_ALPHA, linewidth=0)
                    ax.stairs(heights, profiles.bin_edges, fill=False,
                              color=color, linewidth=line_width)
                text = f"{profiles.summary.loc[pipeline, 'mean']:.3f}"
            else:
                text = "-"
            # In the figure's own face: its digits share one width, so the
            # right-aligned means line up without a monospaced one.
            ax.text(
                column_x[label], 0.5, text, transform=ax.transAxes,
                fontsize=stat_size, ha="right", va="center", color=color,
            )

        ax.text(
            label_x, 0.5, pipeline, transform=ax.transAxes,
            fontsize=label_size, ha="left", va="center",
        )
        ax.set_title("")
        ax.set_ylabel("")
        ax.set_ylim(0, 1.08)
        ax.tick_params(left=False, labelleft=False)
        sns.despine(ax=ax, left=True, bottom=True)

    _apply_metric_axis(axes, cap)

    for ax in axes[:-1]:
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)

    # The headers name the datasets in their own colour, so they label the
    # curves as well as the means beneath them and the figure needs no
    # legend.  A dataset name is several times wider than the column of
    # numbers it heads, so the headers are set on the diagonal, each ending
    # above its own column.
    for label, x in column_x.items():
        axes[0].text(
            x, header_y, label, transform=axes[0].transAxes,
            fontsize=stat_size, ha="right", va="bottom",
            rotation=header_rotation, rotation_mode="anchor",
            color=dataset_colors[label],
        )


def dataset_profiles(stats_by_dataset, metric, cap, order_by):
    """Profile every dataset, and rank the pipelines by *order_by*.

    Returns ``(profiles_by_dataset, order)``: the ``Profiles`` of each dataset,
    keyed as *stats_by_dataset* is, and the pipelines of *order_by* least
    variable first -- the rows of the multi-dataset ranking, top to bottom.
    Each dataset is ranked by its mean, the statistic that ranking prints, so
    the numbers read down its column in order.

    A pipeline one dataset has and *order_by* lacks has no row to go in; it is
    reported here rather than dropped without a word.
    """
    profiles_by_dataset = {}
    for label, stats_ds in stats_by_dataset.items():
        start = time.perf_counter()
        profiles_by_dataset[label] = pipeline_profiles(
            stats_ds, metric=metric, cap=cap, sort_by="mean",
        )
        print(f"  {label}: {dict(stats_ds.sizes)} profiled in "
              f"{time.perf_counter() - start:.1f}s")

    summary = profiles_by_dataset[order_by].summary
    order = list(summary.index)
    for label, profiles in profiles_by_dataset.items():
        missing = [p for p in order if p not in profiles.summary.index]
        extra = [p for p in profiles.summary.index if p not in summary.index]
        if missing:
            print(f"  {label} has no {missing}, so those rows lose its curve")
        if extra:
            print(f"  {label} adds {extra}, which {order_by} does not rank, "
                  "so they are not drawn")

    return profiles_by_dataset, order


# ---------------------------------------------------------------------------
# Steps: one connection, one participant, every participant, every pipeline
# ---------------------------------------------------------------------------

# The spread panel A measures is marked in grey, against the dataset colour of
# the histogram it is measured from.
FOCUS_COLOR = "0.2"

# Near-black picks out what a panel carries into the next one: A's connection
# where it reappears in B, and B's participant where they reappear in C.  It
# belongs to no dataset, so it cannot be mistaken for one of the curves -- red,
# the first choice, is the colour of OASIS, which panels A to C are drawn in.
HIGHLIGHT_COLOR = "#111111"

# Background of the ranking row that panel C draws in full.
HIGHLIGHT_FACE = "0.93"

# How panel A names the number it brackets.  The robust IQR is spelled out,
# because its bracket spans the quartiles while its value is smaller than that.
SPREAD_LABELS = {
    "iqr": "IQR", "robust_iqr": "IQR / 1.349", "std": "SD", "robust_std": "robust SD",
}

# The steps figure is drawn at the size it prints: the width of an A4 page less
# 15 mm margins either side.  Every size below is therefore the size on paper,
# and no text is set smaller than STEPS_SMALL_SIZE.
A4_TEXT_WIDTH = 180 / 25.4
# Arial, as journals ask, and as exp_design/exp_fig.py sets.  Helvetica is not
# first, as it is there: matplotlib reads only the regular face out of macOS's
# Helvetica.ttc, so bold text -- the panel letters -- silently comes out
# regular.  Liberation Sans and Nimbus Sans are the free look-alikes a Linux
# cluster is likelier to have; DejaVu Sans ships with matplotlib.
STEPS_FONTS = ("Arial", "Liberation Sans", "Nimbus Sans", "DejaVu Sans")


def _first_installed(families):
    """The first of *families* matplotlib can find; the last is always there."""
    installed = {font.name for font in fontManager.ttflist}
    return next(family for family in families if family in installed)


STEPS_RC = {
    # One family, named outright.  Text keeps the family it was made with, so
    # a named face survives the figure being drawn again outside these
    # settings, as a notebook does when it shows the returned figure, where
    # "sans-serif" would be looked up afresh.  And naming only the one that is
    # installed spares a warning for every other on every lookup.
    "font.family": _first_installed(STEPS_FONTS),
    "font.size": 8,
    "axes.labelsize": 8,
    "axes.labelcolor": "0.25",
    "axes.labelpad": 2.5,
    "axes.linewidth": 0.6,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "xtick.color": "0.25",
    "ytick.color": "0.25",
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2,
    "ytick.major.pad": 2,
    "legend.fontsize": 7,
}
STEPS_LETTER = dict(PANEL_LABEL, fontsize=12)
STEPS_PIPELINE_SIZE = 8
STEPS_SMALL_SIZE = 6.5


def _spread(values, metric):
    """One connection's metric, recomputed from its repetitions, and its span.

    Returns ``(value, (low, high))``: the number the statistics file should hold
    for *values*, and the two points panel A marks to show what it measures --
    the quartiles for the IQR and its robust form, one standard deviation
    either side of the mean for the STD, and one robust SD either side of the
    median for the robust STD.  Computed the way ``compute_stats`` computes
    them (linear quantiles, ``ddof=0``), so the two can be compared.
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
    """Where *label* sits along *coordinate*, matched as a string.

    By position rather than by ``.sel``, so a label given on the command line
    finds a subject whether the file stores its IDs as strings or as numbers.
    """
    labels = [str(value) for value in coordinate.values]
    if str(label) not in labels:
        raise KeyError(f"{what} {label!r} not found. The first few: {labels[:5]}")
    return labels.index(str(label))


def _closest_edge(stats_ds, metric, pipeline, subject_position, target):
    """The connection whose *metric* lies nearest *target*, for one participant.

    Returns ``(label, value)``.  Many connections can lie about as near; the
    first of them in the file's order is taken, so every run picks the same
    one, whatever the shape of its repetitions.
    """
    values = (
        stats_ds[metric].sel(pipeline=pipeline).isel(subject=subject_position).values
    )
    distance = np.abs(values - target)
    if np.isnan(distance).all():
        raise ValueError(f"Every {metric} value under {pipeline} is NaN.")
    index = int(np.nanargmin(distance))
    return str(stats_ds.cell.values[index]), float(values[index])


def _extreme_edge(stats_ds, metric, pipeline):
    """The largest *metric* of that pipeline, over every participant and connection.

    Returns ``(subject, cell, value)``: the one connection of the one
    participant that varies most, which is what a figure drawn to show how far
    the tails reach should unpack.
    """
    values = stats_ds[metric].sel(pipeline=pipeline).transpose("cell", "subject")
    array = values.values
    if np.isnan(array).all():
        raise ValueError(f"Every {metric} value under {pipeline} is NaN.")
    cell, subject = np.unravel_index(np.nanargmax(array), array.shape)
    return (
        str(values.subject.values[subject]),
        str(values.cell.values[cell]),
        float(array[cell, subject]),
    )


def _even_ticks(cap, max_ticks=6):
    """Round tick positions from 0 to *cap*, at most *max_ticks* of them.

    The steps figure draws the same axis on panels a third of a page wide and
    on one twice that, so the step that suits the wide one crowds the narrow
    ones as soon as the cap grows.
    """
    for step in (0.05, 0.1, 0.2, 0.5, 1.0):
        if cap / step + 1 <= max_ticks:
            break
    return np.arange(0, cap + step / 2, step)


def _write_provenance(path, figure, metric, xlim, dataset, pipeline, subject,
                      edge_label, value, order_by, profiles_by_dataset):
    """Write what the figure draws, beside it, since the figure itself cannot.

    The connection is deliberately not printed on the figure, which leaves no
    record of which one it was; and the numbers the text quotes -- how far the
    tails reach, how much lies beyond the axis -- are in the profiles this run
    already built.  Both go here.
    """
    lines = [
        f"figure: {figure}",
        f"metric: {metric}",
        f"x-axis cap: {xlim}",
        f"panels A-C: {dataset}, {pipeline}, participant {subject}",
        f"connection: {edge_label}",
        f"value: {value:.4f}",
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
    Path(path).write_text(
        "\n".join(lines) + table.to_csv(sep="\t", float_format="%.6f")
    )
    print(f"  and what it draws: {path}")


def _style_step_axis(ax):
    """The quiet axis styling the explainer panels share."""
    for spine in ax.spines.values():
        spine.set_color("0.7")
    sns.despine(ax=ax)


def _text_width(texts, size):
    """Width in inches of the widest of *texts*, set at *size* points."""
    font = FontProperties(size=size)
    return max(TextPath((0, 0), text, prop=font).get_extents().width
               for text in texts) / 72


@plt.rc_context(STEPS_RC)
def plot_ranks_steps(
    stats_by_dataset,
    raw_ds,
    cell,
    dataset,
    pipeline,
    order_by,
    subject=None,
    metric="iqr",
    output_dir="plots",
    xlim=DEFAULT_XLIM,
    dataset_colors=None,
    bins=25,
    target_value=None,
    extreme=False,
):
    """Build the multi-dataset ranking up one dimension at a time.

    The ranking pools a metric over repetitions, connections, participants,
    pipelines and datasets at once.  This figure adds them one by one, for a
    single pipeline of a single dataset, and then shows the ranking they add
    up to:

    A   one participant, one connection: the Pearson r of every repetition,
        with the span the metric measures bracketed and its value printed;
    B   the same participant, every connection: the density of the metric,
        with a dark tick where A's connection falls;
    C   every participant, every connection: the pooled density, with B's
        participant outlined in near-black inside it;
    D   the ranking itself, every pipeline of every dataset, one curve and one
        mean column per dataset, with the row C draws shaded.

    C is that row's *dataset* curve exactly, taken from the same profiles, and
    B, C and D share one metric axis.  A's printed value is read from the
    statistics file and checked against the repetitions it is drawn from, so
    the figure cannot show one number in A and place another in B.

    Parameters
    ----------
    stats_by_dataset : mapping of str to xr.Dataset
        Pre-computed statistics per dataset, drawn in this order in D.
    raw_ds : xr.Dataset
        Raw connectivity of *dataset*, for panel A.
    cell : int, str or None
        The connection panel A draws, or None to let *target_value* or
        *extreme* pick it.
    dataset : str
        Which dataset A-C unpack; a key of *stats_by_dataset*.
    pipeline : str
        Which pipeline A-C unpack, and the row of D they explain.
    order_by : str
        Which dataset's ranking sets the rows of D, least variable first.
    subject : str or None
        The participant of A and B.  Defaults to the first in *dataset*.
    dataset_colors : mapping of str to str or None
        Colour per dataset.  Defaults to ``DATASET_PALETTE`` in the order the
        datasets are given; A-C take the colour of *dataset*.
    target_value : float or None
        Draw in A the connection whose metric, for *subject* under
        *pipeline*, lies nearest this value.
    extreme : bool
        Draw in A the largest metric of *pipeline* over every participant and
        connection, which also settles who *subject* is.  Give exactly one of
        *cell*, *target_value* and *extreme*.

    Returns
    -------
    matplotlib.Figure
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    axis_name = METRIC_AXIS_NAMES[metric]
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    chosen = [
        name for name, given in
        (("cell", cell is not None), ("target_value", target_value is not None),
         ("extreme", extreme))
        if given
    ]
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
                f"{name}={label!r} is not one of the datasets: "
                f"{list(stats_by_dataset)}"
            )
    stats_ds = stats_by_dataset[dataset]
    if pipeline not in stats_ds.pipeline.values:
        raise KeyError(
            f"Pipeline {pipeline!r} is not in {dataset}. "
            f"Available: {sorted(map(str, stats_ds.pipeline.values))}"
        )
    # Checked before any dataset is profiled, which on the large ones takes
    # minutes: a stats file older than the metric should fail at once.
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
    # Named in the log: a cluster without Arial draws the figure in whichever
    # of STEPS_FONTS it does have.
    print(f"  font: {STEPS_RC['font.family']}")
    stats_subject = _position(stats_ds.subject, subject, f"Subject in {dataset}")
    raw_subject = _position(raw_ds.subject, subject, "Subject in the raw file")
    if target_value is not None:
        cell, nearest = _closest_edge(
            stats_ds, metric, pipeline, stats_subject, target_value,
        )
        # The largest as well, so a target the data never reaches is plain to
        # see rather than silently answered with whatever came closest.
        largest = float(stats_ds[metric].sel(pipeline=pipeline).max())
        print(f"  connection with the {metric_short} nearest {target_value}: "
              f"{nearest:.4f} (the largest in {dataset} is {largest:.4f})")

    if dataset_colors is None:
        dataset_colors = {
            label: DATASET_PALETTE[i % len(DATASET_PALETTE)]
            for i, label in enumerate(stats_by_dataset)
        }
    color = dataset_colors[dataset]

    profiles_by_dataset, order = dataset_profiles(
        stats_by_dataset, metric, xlim, order_by,
    )
    if pipeline not in order:
        raise KeyError(f"Pipeline {pipeline!r} is not in the {order_by} ranking.")
    pooled = profiles_by_dataset[dataset]
    edges = pooled.bin_edges
    bin_width = edges[1] - edges[0]

    # --- A: the repetitions of one connection, and the metric they give ---
    edge, _, edge_label = select_edge(raw_ds, cell)
    print(f"  example edge {cell!r} -> {edge_label}")
    repetitions = edge.sel(pipeline=pipeline).isel(subject=raw_subject).values
    repetitions = repetitions[~np.isnan(repetitions)]
    if repetitions.size == 0:
        raise ValueError(
            f"{subject} has no repetitions of {edge_label} under {pipeline}."
        )
    value = float(
        stats_ds[metric].sel(cell=edge_label, pipeline=pipeline)
        .isel(subject=stats_subject)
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

    # --- B: every connection of that participant, as a density ---
    subject_profiles = pipeline_profiles(
        stats_ds.isel(subject=[stats_subject]).sel(pipeline=[pipeline]),
        metric=metric, cap=xlim,
    )
    subject_density = subject_profiles.proportions[0] / bin_width

    # --- C: every connection of every participant, i.e. D's row ---
    pooled_density = pooled.proportions[pooled.summary.index.get_loc(pipeline)] / bin_width

    # --- Layout, in inches, so the figure is exactly as wide as the page ---
    n_pipelines = len(order)
    width = A4_TEXT_WIDTH
    # Left of the axes: A's count label and ticks.  Between the top panels:
    # the density label and ticks of B and C.  Right of them: half of C's
    # last tick label, which is centred on the axis end.
    left, right_pad, top_right_pad, panel_gap = 0.40, 0.06, 0.12, 0.5
    # Top to bottom: panel letters and headings; A to C; their axis labels,
    # D's letter and the diagonal dataset headers; D's rows; D's axis label.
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

    # D's means and pipeline names are placed in fractions of its ridge width,
    # so that width is solved for: the widest name has to end at the page edge.
    name_width = _text_width(order, STEPS_PIPELINE_SIZE)
    ridge_width = (width - left - right_pad - name_width) / _dataset_label_x(
        len(profiles_by_dataset)
    )
    ridge_gs = fig.add_gridspec(
        n_pipelines, 1, left=left / width, right=(left + ridge_width) / width,
        top=1 - ridges_top / height, bottom=bottom_margin / height, hspace=0.05,
    )
    ridge_axes = [fig.add_subplot(ridge_gs[0])]
    ridge_axes += [
        fig.add_subplot(ridge_gs[i], sharex=ridge_axes[0])
        for i in range(1, n_pipelines)
    ]

    # --- A ---
    counts, _, _ = one_ax.hist(
        repetitions, bins=bins, color=color, histtype="stepfilled",
        alpha=0.45, edgecolor=color, linewidth=0.6,
    )
    # Headroom above the tallest bar for the bracket and its label.  The
    # dashed lines stop at the bracket, so they do not run through the label.
    one_ax.set_ylim(0, counts.max() * 1.45)
    one_ax.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    bracket_y = counts.max() * 1.12
    one_ax.vlines(span, 0, bracket_y, color=FOCUS_COLOR, linestyle="--",
                  linewidth=0.8)
    one_ax.annotate(
        "", xy=(span[0], bracket_y), xytext=(span[1], bracket_y),
        arrowprops=dict(arrowstyle="<->", color=FOCUS_COLOR, linewidth=0.8,
                        mutation_scale=7, shrinkA=0, shrinkB=0),
    )
    one_ax.text(
        np.mean(span), counts.max() * 1.17,
        f"{SPREAD_LABELS[metric]} = {value:.3f}",
        ha="center", va="bottom", fontsize=7.5, color=FOCUS_COLOR,
    )
    one_ax.set_xlabel("Pearson r")
    one_ax.set_ylabel("Count")

    # --- B ---
    subject_ax.stairs(subject_density, edges, fill=True, color=color,
                      alpha=RIDGE_FILL_ALPHA, linewidth=0)
    subject_ax.stairs(subject_density, edges, color=color, linewidth=0.8)
    subject_ax.vlines(
        value, 0, 0.25, transform=subject_ax.get_xaxis_transform(),
        color=HIGHLIGHT_COLOR, linewidth=1.6, label="connection in A",
    )
    subject_ax.set_ylim(0, subject_density.max() * 1.08)

    # --- C ---
    pool_ax.stairs(pooled_density, edges, fill=True, color=color,
                   alpha=RIDGE_FILL_ALPHA, linewidth=0)
    pool_ax.stairs(pooled_density, edges, color=color, linewidth=0.8)
    # A touch heavier than the pooled outline, so the one participant stands
    # out from the pool they are part of.
    pool_ax.stairs(subject_density, edges, color=HIGHLIGHT_COLOR, linewidth=0.9,
                   label="participant in B")
    pool_ax.set_ylim(0, max(pooled_density.max(), subject_density.max()) * 1.08)

    for ax in (subject_ax, pool_ax):
        # Only the metric: what each value pools is said by the heading
        # above the panel.
        ax.set_xlabel(axis_name)
        ax.set_ylabel("Density")
        ax.legend(frameon=False, loc="upper right", handlelength=1.2,
                  borderaxespad=0.2)
    # These two are a third of the page wide, so they take fewer ticks than
    # panel D, which is twice that and keeps the default.
    _apply_metric_axis([subject_ax, pool_ax], xlim, ticks=_even_ticks(xlim))
    for ax in (one_ax, subject_ax, pool_ax):
        _style_step_axis(ax)

    for ax, heading in (
        (one_ax, "one participant, one connection"),
        (subject_ax, "one participant, all connections"),
        (pool_ax, "all participants, all connections"),
    ):
        ax.annotate(
            heading, xy=(0, 1), xycoords="axes fraction",
            xytext=(0, 4), textcoords="offset points",
            ha="left", va="baseline", color="#222222",
        )

    # --- D: the ranking, with the row C draws picked out ---
    _draw_dataset_ridges(
        ridge_axes, profiles_by_dataset, order, dataset_colors,
        label_size=STEPS_PIPELINE_SIZE, stat_size=STEPS_SMALL_SIZE,
        line_width=0.8,
        # At this width the mean columns are about 0.3 in apart, narrower
        # than a dataset name laid at the default 30 degrees; at 60 degrees
        # the longest name drops about 0.45 in below its anchor.
        header_rotation=60, header_y=2.9,
    )
    ridge_axes[order.index(pipeline)].set_facecolor(HIGHLIGHT_FACE)
    ridge_axes[-1].set_xlabel(_pooled_metric_label(axis_name))

    for ax, letter in ((one_ax, "A"), (subject_ax, "B"), (pool_ax, "C"),
                       (ridge_axes[0], "D")):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 14), textcoords="offset points",
                    ha="left", va="baseline", **STEPS_LETTER)

    # Saved at its exact size rather than cropped to its contents, so the
    # figure placed on the page is the width the fonts were chosen for.  The
    # cap goes in the name only when it is not the usual one, so the capped
    # figure and one drawn out to the end of the tails can sit side by side.
    output_path = figure_path(
        output_dir, "all", metric_short, "steps",
        qualifier="" if xlim == DEFAULT_XLIM else f"xlim{xlim:g}",
    )
    fig.savefig(output_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {metric_short} steps figure ({width * 25.4:.0f} x "
          f"{height * 25.4:.0f} mm): {output_path}")
    _write_provenance(
        output_path.with_suffix(".txt"), output_path.name, metric, xlim,
        dataset, pipeline, subject, edge_label, value, order_by,
        profiles_by_dataset,
    )

    return fig


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

# What the script can draw.  The ranking works from the statistics alone; the
# steps figure opens the raw repetitions as well.
FIGURES = ("ranking", "steps")


def dataset_label(path: Path) -> str:
    """What a dataset is called in the figures: its filename, minus the rest."""
    return path.stem.removesuffix("_stats")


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
    parser.add_argument("--xlim", type=float, default=DEFAULT_XLIM,
                        help=f"Upper x-axis limit of the steps figure (default: "
                             f"{DEFAULT_XLIM}). A cap other than the default is "
                             "added to the figure's name, and the fraction of "
                             "connections beyond it is written to its .txt.")
    parser.add_argument("--figures", choices=FIGURES, nargs="+",
                        default=["ranking"],
                        help="Which figures to draw (default: ranking). 'ranking' "
                             "is the ridge plot, 'steps' builds it up one "
                             "dimension at a time.")
    steps = parser.add_argument_group(
        "steps figure",
        "Drawn with --figures steps. Panels A to C unpack one pipeline of the "
        "dataset --stats-nc and --raw-nc hold, and panel D is the ranking of "
        "every dataset in --steps-stats-nc.",
    )
    steps.add_argument("--raw-nc", type=Path, default=None,
                       help="Raw connectivity NetCDF (with the repetition "
                            "dimension) of the dataset --stats-nc summarises")
    # An index is a position in the lower triangle, so the same number means a
    # different ROI pair under a different atlas size.  Prefer the label when
    # comparing datasets.
    cell = steps.add_mutually_exclusive_group()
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
    steps.add_argument("--steps-pipeline", type=str, default=None, metavar="NAME",
                       help="Pipeline that panels A to C unpack")
    steps.add_argument("--steps-subject", type=str, default=None, metavar="ID",
                       help="Participant of panels A and B (default: the first)")
    picked = steps.add_mutually_exclusive_group()
    picked.add_argument("--steps-target", type=float, default=None, metavar="VALUE",
                        help="Draw in panel A the connection whose --metric, for "
                             "that participant and pipeline, lies nearest VALUE "
                             "(default: the --cell-* connection)")
    picked.add_argument("--steps-extreme", action="store_true",
                        help="Draw in panel A the largest --metric of that "
                             "pipeline over every participant and connection, "
                             "which also settles whom panels A and B are of, so "
                             "it cannot be combined with --steps-subject")
    steps.add_argument("--steps-stats-nc", type=Path, nargs="+", default=None,
                       metavar="STATS_NC",
                       help="Stats files drawn in panel D, in the order they "
                            "should be drawn, each named after its file "
                            "(default: --stats-nc alone)")
    steps.add_argument("--order-by", type=str, default=None, metavar="NAME",
                       help="Dataset whose ranking sets the rows of panel D "
                            "(default: the dataset of --stats-nc)")
    return parser.parse_args()


def main():
    args = parse_args()

    stats_nc = args.stats_nc
    if not stats_nc.exists():
        raise FileNotFoundError(f"Statistics file not found: {stats_nc}")

    # Checked before anything is read, so a run that cannot draw what it was
    # asked for says so immediately rather than after the ranking.
    draw_steps = "steps" in args.figures
    if draw_steps and args.raw_nc is None:
        raise ValueError("--figures steps needs --raw-nc.")
    if draw_steps and not args.raw_nc.exists():
        raise FileNotFoundError(f"Raw connectivity file not found: {args.raw_nc}")
    if draw_steps and args.steps_pipeline is None:
        raise ValueError("--figures steps needs --steps-pipeline.")
    if args.steps_extreme and args.steps_subject is not None:
        raise ValueError(
            "--steps-extreme picks the participant as well, so it cannot be "
            f"combined with --steps-subject {args.steps_subject}."
        )

    dataset_name = args.dataset_name or dataset_label(stats_nc)

    print(f"Loading pre-computed stats from {stats_nc}")
    stats_ds = xr.open_dataset(stats_nc)
    print(f"  {dict(stats_ds.sizes)}")
    subjects = stats_ds.subject.values

    if "ranking" in args.figures:
        # Melting every connection of every participant costs ~17 GB on the
        # large datasets, so the dataframes are built only when asked for.
        all_avgs_df, all_data_df = stats_to_dataframes(stats_ds, metric=args.metric)

        def ridge(subject):
            plot_ranks(
                all_avgs_df, all_data_df, metric=args.metric,
                subject=subject, dataset_name=dataset_name,
                output_dir=args.plot_dir,
            )

        if not args.overall_only:
            for subject in subjects:
                ridge(subject)
        ridge(None)

    if draw_steps:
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
        # --stats-nc holds, which is therefore taken from the file already
        # open rather than opened a second time.
        labels = [
            dataset_name if path == stats_nc else dataset_label(path)
            for path in args.steps_stats_nc or [stats_nc]
        ]
        if dataset_name not in labels:
            raise ValueError(
                f"--steps-stats-nc has {labels}, none of which is "
                f"{dataset_name!r}, the dataset panels A to C unpack. Panel "
                "D has to draw it too, so add its statistics file."
            )
        others = {}
        for label, path in zip(labels, args.steps_stats_nc or [stats_nc]):
            if label == dataset_name or label in others:
                continue
            if not path.exists():
                raise FileNotFoundError(f"Statistics file not found: {path}")
            print(f"Loading {path}")
            # cache=False: the datasets are profiled in turn, and xarray
            # would otherwise hold every one of them until the process
            # ends rather than the largest one at a time.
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
        )
        for ds in others.values():
            ds.close()
        raw_ds.close()

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
