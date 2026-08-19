"""
Plot pipeline variability rankings (IQR or STD) from pre-computed statistics.

Computation is handled by compute_stats_xarray.py, which saves a NetCDF file.
This script loads those results and produces ridge plots.

Two ridge plots are available, and they are deliberately separate functions:

``plot_ranks``
    The original.  Kernel density estimate per pipeline, drawn from the
    dataframes built by ``utils.stats_to_dataframes``, coloured by a
    green-to-red ramp keyed to the average metric value.
``plot_ranks_binned``
    Shared-bin histograms computed straight off the xarray, each row scaled to
    its own peak, an evenly spaced x-axis capped at 0.5, and the median
    printed against each row.

Three companion figures unpack those rows, since a ridge plot of 25 pipelines
is too dense to show its own construction: ``plot_ranks_with_examples`` puts
the ranking beside the raw repetitions of one edge, ``plot_ranks_explainer``
walks a few pipelines through the three steps in full - repetitions, the metric
of those repetitions, then the metric over every edge - and
``plot_ranks_grand_explainer`` is that same figure with the ranking drawn for
several datasets at once, one colour and one median column each.

Examples:
    python plot_rankings.py --stats-nc results/ds_fm25_stats.nc --plot-dir plots_ranks
    python plot_rankings.py --stats-nc results/ds_oasis_stats.nc --metric std --overall-only
    python plot_rankings.py --stats-nc results/ds_fm25_stats.nc --ridge kde
    python plot_rankings.py --stats-nc results/ds000030_stats.nc --overall-only \
        --raw-nc ds000030.nc --cell-regions RH_DefaultA_pCunPCC_1 RH_DefaultA_PFCm_4
    python plot_rankings.py --stats-nc results/ds_fm25_2_stats.nc --overall-only \
        --raw-nc data/ds_fm25_2.nc --cell-regions RH_Default_pCunPCC_1 RH_Default_PFCdPFCm_4 \
        --grand-stats-nc results/ds_fm25_2_stats.nc results/oasis_stats.nc \
            results/ds000030_stats.nc --order-by oasis

See tester.ipynb to exercise every plot locally against data/ds_fm25_2.nc, which
carries the same 25 pipelines as ds000030 but only four subjects.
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

import xarray as xr

from utils import connectivity_array, slugify, stats_to_dataframes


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

def _subject_qualifier(subject):
    """The subject a figure is about, or nothing at all when it pools them."""
    return "" if subject is None else slugify(subject)


def figure_path(output_dir, dataset_name, metric_short, kind="", qualifier=""):
    """Where a figure is saved: ``{dataset}_{METRIC}{kind}[_{qualifier}].png``.

    Short and predictable, so a plot directory sorts by dataset and then by
    metric: ``ds000030_IQR.png`` is the ranking, ``ds000030_IQRexample.png``
    and ``ds000030_IQRexplainer.png`` the figures that unpack it.  *kind*
    names the figure and is empty for the ranking itself; *qualifier* carries
    whatever else distinguishes one run from another, such as the subject, and
    is left off when nothing does.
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
    display_name = dataset_name.replace("_", " ").title()

    if subject is not None:
        avgs_df = all_avgs_df[all_avgs_df["subject"] == subject]
        data_df = all_data_df[all_data_df["subject"] == subject]
        plot_title = (f"{display_name} - {metric_short} Distributions "
                      f"(Subject: {subject})")
    else:
        avgs_df = all_avgs_df.groupby("pipeline", as_index=False)[avg_column].mean()
        data_df = all_data_df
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

    output_path = figure_path(output_dir, dataset_name, metric_short, "kde",
                              _subject_qualifier(subject))
    g.figure.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(g.figure)
    print(f"Saved {metric_short} distribution plot: {output_path}")

    return g


# ---------------------------------------------------------------------------
# Binned ridge plot: histograms over shared bins, straight from the xarray
# ---------------------------------------------------------------------------

# The x-axis is evenly spaced and stops at 0.5 rather than at the largest
# value in the data.  The per-edge IQRs are zero-bounded and heavily
# right-skewed, so covering the whole range spends most of the axis on a tail
# that a fraction of a percent of the edges reach, and leaves the pipelines
# crowded into the first tenth of it.  The cap hides nothing from the reader:
# the fraction of edges beyond it is printed against each row.
DEFAULT_XLIM = 0.5
DEFAULT_BINS = 160

# One colour for every row.  Magnitude is already carried by the row order and
# the printed statistics, so spending the colour channel on it too (the old
# green-to-red ramp) was both redundant and hostile to red-green colour
# blindness.  A muted navy, laid down as a pale tint under a full-strength
# outline, so each row reads as a shape rather than a slab of colour.
RIDGE_COLOR = "#3D5A80"
RIDGE_FILL_ALPHA = 0.30

# Qualitative palette for the subject histograms: Okabe-Ito, which stays
# distinguishable under every common form of colour blindness.
SUBJECT_PALETTE = ("#E69F00", "#009E73", "#CC79A7", "#0072B2", "#D55E00", "#56B4E9")

# A legend naming every subject only helps while the subjects can still be told
# apart: past a handful the palette repeats itself and the legend grows taller
# than the figure it labels (ds000030 has 130 subjects).  Beyond this many the
# histograms are drawn unlabelled, as one spread rather than as named subjects.
MAX_LEGEND_SUBJECTS = 5

# Panel letters, in the style of a journal figure: the letter carries the
# reference and the caption carries the prose, so the figure needs no titles.
PANEL_LABEL = dict(fontsize=20, fontweight="bold", color="#222222")

# What may be printed against each row.  The median alone by default: it is
# what the rows are ordered by, and a second number next to it reads as a
# competing ranking rather than as a caveat.  'beyond' is the fraction of
# edges past the cap, for when the truncation needs stating on the figure.
STAT_COLUMNS = ("median", "p99", "beyond")

# Right-hand annotation columns, in axes fraction (1.0 is the ridge's right edge).
# Only the columns that carry something are laid out, so an all-zero tail column
# does not push the numbers into the panels next door.
STAT_COLUMN_START = 1.04
STAT_COLUMN_STEP = 0.085
# Gap left between the last number and right-hand row labels, same units.
STAT_LABEL_GAP = 0.02


class Profiles(NamedTuple):
    """Everything the binned ridge plot needs, precomputed from the statistics.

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


def _pooled_metric_label(metric_short):
    """X-axis under the ridges: one value per connection per participant.

    Written out in full rather than as "per-edge", which readers outside the
    project reliably mistake for one number per pipeline.
    """
    return f"{metric_short}s of all connections for all participants"


def _draw_ridges(axes, profiles: Profiles, metric_short,
                 label_size=16, stat_columns=("median",),
                 label_side="left"):
    """Draw one filled histogram per pipeline, top row = least variable.

    *axes* must be as long as ``profiles.summary``, ordered top to bottom.
    Each row is scaled to its own peak, which is what makes a ridge plot of
    this metric readable: the stable pipelines put nearly all their mass in
    the first few bins, so a y-limit shared with them flattens every unstable
    row into a smear.  A row therefore shows its shape -- a spike is narrow,
    a mound is wide -- and the magnitude is carried by the row order and the
    median printed beside it.  Peak heights are not comparable between rows.

    *stat_columns* selects which per-row numbers are printed to the right of
    the ridges; the options are in ``STAT_COLUMNS``, and ``()`` prints none.
    *label_side* moves the pipeline names to the right of the ridges, which is
    where they belong when the ridges are the rightmost column of a figure;
    the numbers then sit between the two, so a row reads ridge, statistics,
    name.
    """
    unknown = [c for c in stat_columns if c not in STAT_COLUMNS]
    if unknown:
        raise ValueError(
            f"Unknown statistic column(s): {unknown}. Options: {list(STAT_COLUMNS)}."
        )
    if label_side not in ("left", "right"):
        raise ValueError(
            f"Unsupported label_side '{label_side}'. Must be 'left' or 'right'."
        )

    edges = profiles.bin_edges
    cap = edges[-1]

    column_x = {
        name: STAT_COLUMN_START + i * STAT_COLUMN_STEP
        for i, name in enumerate(stat_columns)
    }

    if label_side == "left":
        label_x, label_ha = -0.02, "right"
    else:
        # Outside whatever numbers were printed, so the names clear them
        # however many columns there are.
        label_x = max(column_x.values(), default=1.0) + STAT_LABEL_GAP
        label_ha = "left"

    for ax, (pipeline, stats), row in zip(
        axes, profiles.summary.iterrows(), profiles.proportions
    ):
        ax.stairs(row, edges, fill=True, color=RIDGE_COLOR,
                  alpha=RIDGE_FILL_ALPHA, linewidth=0)
        ax.stairs(row, edges, fill=False, color=RIDGE_COLOR, linewidth=1.1)

        ax.text(
            label_x, 0.5, pipeline, transform=ax.transAxes,
            fontsize=label_size, ha=label_ha, va="center",
        )
        # The colour bar used to carry a single number; printing the median and
        # the tail instead is more precise and admits what the cap hides.  Fixed
        # column positions keep the numbers aligned however long each one is.
        beyond = stats["frac_beyond_cap"]
        cells = {
            "median": f"{stats['median']:.3f}",
            "p99": f"{stats['p99']:.3f}",
            "beyond": f"{beyond:.2%}" if beyond > 0 else "",
        }
        for name, text in cells.items():
            if name in column_x:
                ax.text(
                    column_x[name], 0.5, text, transform=ax.transAxes,
                    fontsize=label_size - 4, ha="right", va="center",
                    color="0.35", family="monospace",
                )
        ax.set_title("")
        ax.set_ylabel("")
        ax.set_ylim(0, row.max() * 1.08)
        ax.tick_params(left=False, labelleft=False)
        sns.despine(ax=ax, left=True, bottom=True)

    _apply_metric_axis(axes, cap)

    for ax in axes[:-1]:
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel(_pooled_metric_label(metric_short))

    # Column headers for the numbers printed against each row.
    for name, header in (("median", "median"), ("p99", "p99"),
                         ("beyond", f"%>{cap:.2g}")):
        if name in column_x:
            axes[0].text(
                column_x[name], 1.7, header, transform=axes[0].transAxes,
                fontsize=label_size - 4, ha="right", va="center", color="0.35",
                family="monospace",
            )


def plot_ranks_binned(
    stats_ds,
    metric="iqr",
    subject=None,
    dataset_name="dataset",
    output_dir="plots",
    xlim=DEFAULT_XLIM,
):
    """Ridge plot of shared-bin histograms, computed from *stats_ds* directly.

    Same figure as ``plot_ranks`` answers to, drawn differently: exact
    histograms instead of a KDE, each row scaled to its own peak, an evenly
    spaced x-axis capped at *xlim*, and the median printed per row in place of
    the colour bar.

    When *subject* is None every subject's edges are pooled.
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    display_name = dataset_name.replace("_", " ").title()

    profiles = pipeline_profiles(
        stats_ds, metric=metric, subject=subject, cap=xlim,
    )

    if subject is not None:
        plot_title = (f"{display_name} - {metric_short} Distributions "
                      f"(Subject: {subject})")
    else:
        n_subjects = stats_ds.sizes["subject"]
        plot_title = (f"{display_name} - {metric_short} Distributions "
                      f"(pooled across {n_subjects} subjects)")

    _configure_plot_style()

    n_pipelines = len(profiles.summary)
    fig, axes = plt.subplots(
        nrows=n_pipelines, ncols=1,
        figsize=(13, n_pipelines * 0.6 + 2.2),
        sharex=True, sharey=False,
    )
    axes = np.atleast_1d(axes)

    _draw_ridges(axes, profiles, metric_short)

    fig.subplots_adjust(hspace=0.05, left=0.30, right=0.87, top=0.90, bottom=0.10)
    fig.suptitle(plot_title, fontsize=20, fontweight="bold", y=0.975)

    output_path = figure_path(output_dir, dataset_name, metric_short,
                              qualifier=_subject_qualifier(subject))
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved binned {metric_short} distribution plot: {output_path}")

    return fig


# ---------------------------------------------------------------------------
# Per-edge histograms: the raw repetitions behind a single IQR value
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


def _pretty_edge_label(label: str) -> str:
    """Trim the atlas boilerplate off an edge label for use in titles."""
    return " ↔ ".join(
        part.strip().removeprefix("7Networks_") for part in label.split(",")
    )


def _subject_legend(ax, subjects, **kwargs):
    """Name the subjects drawn on *ax*, unless there are too many to name.

    Every figure here takes whatever subjects the dataset holds, from four to
    several hundred, so the decision cannot be left to the caller: past
    ``MAX_LEGEND_SUBJECTS`` the legend is dropped rather than allowed to run
    off the page.
    """
    if len(subjects) <= MAX_LEGEND_SUBJECTS:
        ax.legend(**kwargs)


def plot_edge_histograms(
    raw_ds,
    cell,
    pipeline,
    subjects=None,
    ax=None,
    bins=25,
    subject_colors=None,
    show_legend=True,
    title=None,
):
    """Overlay the per-repetition connectivity histograms of several subjects.

    For a single edge and a single pipeline, every subject contributes one
    histogram of the Pearson *r* values obtained by re-running that pipeline.
    The width of each histogram is exactly what the ridge plot summarises as
    one IQR value.

    Parameters
    ----------
    raw_ds : xr.Dataset
        Raw connectivity dataset, i.e. before the repetition dimension has
        been reduced away by ``compute_stats_xarray.py``.
    cell : int or str
        Edge to plot, either as an integer position or an atlas label.
    pipeline : str
        Pipeline to plot.
    subjects : sequence of str or None
        Subjects to overlay.  Defaults to every subject in *raw_ds*, which is
        only readable for small datasets; pass a handful for large ones.
    show_legend : bool
        Name the subjects, provided there are at most ``MAX_LEGEND_SUBJECTS``
        of them.  More than that and no legend is drawn either way.
    ax : matplotlib.axes.Axes or None
        Axes to draw into.  A new figure is created when None.
    subject_colors : dict[str, str] or None
        Mapping from subject to colour.  Unlisted subjects fall back to
        ``SUBJECT_PALETTE``, in the order they are drawn.

    Returns
    -------
    matplotlib.axes.Axes
    """
    edge, repetition_dim, edge_label = select_edge(raw_ds, cell)

    if pipeline not in raw_ds.pipeline.values:
        raise KeyError(
            f"Pipeline '{pipeline}' not in dataset. "
            f"Available: {sorted(map(str, raw_ds.pipeline.values))}"
        )
    edge = edge.sel(pipeline=pipeline)

    if subjects is None:
        subjects = [str(s) for s in raw_ds.subject.values]
    if subject_colors is None:
        subject_colors = {}

    if ax is None:
        _, ax = plt.subplots(figsize=(8, 5))

    for i, subject in enumerate(subjects):
        values = edge.sel(subject=subject).values
        values = values[~np.isnan(values)]
        if values.size == 0:
            continue
        # Outlined and translucent rather than solid: where two subjects
        # overlap the reader can still see both.
        color = subject_colors.get(
            subject, SUBJECT_PALETTE[i % len(SUBJECT_PALETTE)]
        )
        ax.hist(
            values, bins=bins, label=subject, color=color,
            histtype="stepfilled", alpha=0.45, edgecolor=color, linewidth=1.0,
        )

    ax.set_xlabel("Pearson r")
    ax.set_ylabel(f"Count ({repetition_dim}s)")
    ax.set_title(title if title is not None else _pretty_edge_label(edge_label))
    if show_legend:
        _subject_legend(ax, subjects)
    sns.despine(ax=ax)

    return ax


# ---------------------------------------------------------------------------
# Composite: binned ridge ranking plus per-edge example histograms
# ---------------------------------------------------------------------------

def _example_pipelines(summary, n_examples):
    """Pick evenly spaced pipelines across the ranking, best and worst included."""
    if n_examples >= len(summary):
        return list(summary.index)
    positions = np.linspace(0, len(summary) - 1, n_examples).round().astype(int)
    return [summary.index[p] for p in np.unique(positions)]


def plot_ranks_with_examples(
    stats_ds,
    raw_ds,
    cell,
    metric="iqr",
    dataset_name="dataset",
    output_dir="plots",
    xlim=DEFAULT_XLIM,
    subjects=None,
    example_pipelines=None,
    n_examples=3,
    subject_colors=None,
):
    """Ridge ranking on the left, example per-edge histograms on the right.

    The ridges summarise every edge of every subject; the histograms show the
    raw repetitions of one edge for a few pipelines drawn from that ranking,
    so the reader can see what a wide ridge actually means.  Panels are
    lettered A (the ranking), then B, C, ... for the examples, and each
    example panel is headed by the pipeline it draws, which is also its row
    label in A.  The figure carries no title, so the caption has to say which
    dataset it is.

    Parameters
    ----------
    stats_ds : xr.Dataset
        Pre-computed statistics, as saved by ``compute_stats_xarray.py``.
    raw_ds : xr.Dataset
        Raw connectivity dataset, used for the histogram column only.
    cell : int or str
        Edge shown in the histogram column.
    example_pipelines : sequence of str or None
        Pipelines to illustrate.  Defaults to *n_examples* pipelines spread
        evenly across the ranking.
    subjects : sequence of str or None
        Subjects overlaid in each histogram.  Defaults to all subjects in
        *raw_ds*.

    Returns
    -------
    matplotlib.Figure
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profiles = pipeline_profiles(stats_ds, metric=metric, cap=xlim)
    summary = profiles.summary

    if example_pipelines is None:
        example_pipelines = _example_pipelines(summary, n_examples)
    missing = [p for p in example_pipelines if p not in summary.index]
    if missing:
        raise KeyError(f"Example pipelines not in the ranking: {missing}")

    if subjects is None:
        subjects = [str(s) for s in raw_ds.subject.values]

    _, _, edge_label = select_edge(raw_ds, cell)
    # Printed so an index that silently means a different ROI pair under a
    # different atlas size is caught by reading the log.
    print(f"  example edge {cell!r} -> {edge_label}")

    _configure_plot_style()

    n_pipelines = len(summary)
    n_hist = len(example_pipelines)
    fig = plt.figure(figsize=(21, n_pipelines * 0.62 + 2.2))
    # Just enough gap for the median column on one side and the histogram
    # axis labels on the other: the examples sit beside the ridges, not in a
    # separate half of the page.
    outer = fig.add_gridspec(1, 2, width_ratios=[2.0, 1.0], wspace=0.22)

    ridge_gs = outer[0].subgridspec(n_pipelines, 1, hspace=0.05)
    ridge_axes = [fig.add_subplot(ridge_gs[0])]
    ridge_axes += [
        fig.add_subplot(ridge_gs[i], sharex=ridge_axes[0])
        for i in range(1, n_pipelines)
    ]

    # Examples are lettered top to bottom in ranking order, so the panels run
    # down the page in the same order as the rows they come from.  The ridge
    # column is panel A, so the examples start at B.
    ordered_examples = [p for p in summary.index if p in set(example_pipelines)]
    panel_letters = {p: chr(ord("B") + i) for i, p in enumerate(ordered_examples)}
    _draw_ridges(ridge_axes, profiles, metric_short, stat_columns=("median",))

    # A shared x-axis is what makes the histograms comparable: the same edge in
    # the same subjects, spreading out as the pipeline gets less stable.
    hist_gs = outer[1].subgridspec(n_hist, 1, hspace=0.55)
    hist_axes = [fig.add_subplot(hist_gs[0])]
    hist_axes += [
        fig.add_subplot(hist_gs[i], sharex=hist_axes[0]) for i in range(1, n_hist)
    ]

    for ax, pipeline in zip(hist_axes, ordered_examples):
        plot_edge_histograms(
            raw_ds, cell, pipeline,
            subjects=subjects, ax=ax, subject_colors=subject_colors,
            show_legend=False, title="",
        )
        ax.text(-0.05, 1.04, panel_letters[pipeline], transform=ax.transAxes,
                ha="left", va="baseline", **PANEL_LABEL)
        ax.text(0.02, 1.04, pipeline, transform=ax.transAxes,
                ha="left", va="baseline", fontsize=15, color="0.25")
        ax.set_ylabel("Count", fontsize=14, color="0.25")
        ax.tick_params(labelsize=13, colors="0.25")
        for spine in ax.spines.values():
            spine.set_color("0.7")
        if ax is not hist_axes[-1]:
            ax.set_xlabel("")

    # The edge belongs on the axis it labels, now that the column header that
    # used to name it is gone.
    hist_axes[-1].set_xlabel("Pearson r", fontsize=14, color="0.25")
    hist_axes[-1].annotate(
        _pretty_edge_label(edge_label), xy=(0.5, 0.0), xycoords="axes fraction",
        xytext=(0, -52), textcoords="offset points",
        ha="center", va="top", fontsize=11, color="0.45",
    )
    _subject_legend(hist_axes[0], subjects, fontsize=12, frameon=False,
                    loc="upper left")

    fig.subplots_adjust(left=0.19, right=0.955, top=0.93, bottom=0.07)

    # Panel A is the whole ridge column: its letter sits at the top of that
    # gridspec column, out at the left margin so the pipeline names, however
    # long they get, run underneath it rather than into it.
    ridge_box = outer[0].get_position(fig)
    fig.text(0.04, ridge_box.y1 + 0.012, "A", ha="left", va="bottom",
             **PANEL_LABEL)

    output_path = figure_path(output_dir, dataset_name, metric_short, "example")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {metric_short} distribution plot with examples: {output_path}")

    return fig


# ---------------------------------------------------------------------------
# Explainer: the three steps that turn raw repetitions into one ridge
# ---------------------------------------------------------------------------

def _edge_metric_values(stats_ds, metric, edge_label, pipeline, subjects):
    """The per-subject metric value summarising one edge of one pipeline.

    These are exactly the numbers the ranking plot pools, one per subject per
    edge.  They are read from *stats_ds* rather than recomputed from the raw
    repetitions, so the explainer cannot drift from the figure it explains.
    """
    labels = {str(c) for c in stats_ds.cell.values}
    if edge_label not in labels:
        raise KeyError(
            f"Edge {edge_label!r} is not in the statistics dataset. The raw and "
            "statistics files must come from the same atlas."
        )
    values = stats_ds[metric].sel(cell=edge_label, pipeline=pipeline)
    return {s: float(values.sel(subject=s)) for s in subjects}


def plot_ranks_explainer(
    stats_ds,
    raw_ds,
    cell,
    metric="iqr",
    dataset_name="dataset",
    output_dir="plots",
    xlim=DEFAULT_XLIM,
    subjects=None,
    example_pipelines=None,
    n_examples=3,
    subject_colors=None,
    bins=25,
    sample_xlim=0.30,
):
    """Unpack one row of the ranking plot into the three steps that build it.

    One row per pipeline, three columns:

    A   one edge, its raw repetitions, one histogram per subject;
    B   the metric value of each of those histograms, as a KDE over that
        handful of numbers with a tick marking each subject's.  Its axis is
        labelled for one connection, because that is all it holds.

    C is the ranking plot itself, every pipeline of it, spanning all the rows
    of A and B, each row of A and B headed by the pipeline to find there, and
    each of its own rows carrying its median as in ``plot_ranks_with_examples``.
    That is the point of the figure: ``plot_ranks*`` is far too dense to show its own
    construction, so this shows it once, for a few pipelines, beside the dense
    figure it explains.

    B is drawn on its own axis, zoomed to *sample_xlim*, because a handful of
    values spread over the whole range of C would be unreadable.  C keeps the
    ranking plot's own axis, so the two are not the same: read B for the
    values, C for the ranking.

    Parameters
    ----------
    stats_ds : xr.Dataset
        Pre-computed statistics, as saved by ``compute_stats_xarray.py``.
    raw_ds : xr.Dataset
        Raw connectivity dataset, used for column A.
    cell : int or str
        Edge shown in columns A and B.
    example_pipelines : sequence of str or None
        Pipelines to unpack, one per row.  Defaults to *n_examples* pipelines
        spread evenly across the ranking.
    subjects : sequence of str or None
        Subjects overlaid in column A and ticked in column B.  Defaults to
        every subject in *raw_ds*.
    sample_xlim : float
        Upper limit of column B's zoomed axis.  Widened, in steps of 0.1, if
        a value would otherwise fall outside it.

    Returns
    -------
    matplotlib.Figure
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    profiles = pipeline_profiles(stats_ds, metric=metric, cap=xlim)
    summary = profiles.summary

    if example_pipelines is None:
        example_pipelines = _example_pipelines(summary, n_examples)
    missing = [p for p in example_pipelines if p not in summary.index]
    if missing:
        raise KeyError(f"Example pipelines not in the ranking: {missing}")
    # Rows run in ranking order, least variable first, as in the ranking plot.
    rows = [p for p in summary.index if p in set(example_pipelines)]

    if subjects is None:
        subjects = [str(s) for s in raw_ds.subject.values]
    if subject_colors is None:
        subject_colors = {
            s: SUBJECT_PALETTE[i % len(SUBJECT_PALETTE)]
            for i, s in enumerate(subjects)
        }

    _, _, edge_label = select_edge(raw_ds, cell)
    print(f"  example edge {cell!r} -> {edge_label}")

    _configure_plot_style()

    cap = profiles.bin_edges[-1]
    ridge_label_size = 11

    # Height is whichever needs more room: the example rows, or the ranking
    # they are drawn from, since column C has to fit every pipeline.
    n_rows, n_pipelines = len(rows), len(summary)
    fig_width = 19.0
    plot_height = max(n_rows * 3.0, n_pipelines * 0.42)
    fig = plt.figure(figsize=(fig_width, plot_height + 2.05))
    gs = fig.add_gridspec(
        n_rows, 3, width_ratios=[1.0, 0.85, 1.9], wspace=0.18, hspace=0.30,
    )

    axes = np.empty((n_rows, 2), dtype=object)
    for r in range(n_rows):
        axes[r, 0] = fig.add_subplot(gs[r, 0], sharex=axes[0, 0] if r else None)
        axes[r, 1] = fig.add_subplot(gs[r, 1], sharex=axes[0, 1] if r else None)

    # Column C spans every row: it is the ranking plot, whole.
    ridge_gs = gs[:, 2].subgridspec(n_pipelines, 1, hspace=0.05)
    ridge_axes = [fig.add_subplot(ridge_gs[0])]
    ridge_axes += [
        fig.add_subplot(ridge_gs[i], sharex=ridge_axes[0])
        for i in range(1, n_pipelines)
    ]

    sample_max = 0.0
    for r, pipeline in enumerate(rows):
        hist_ax, sample_ax = axes[r]

        plot_edge_histograms(
            raw_ds, cell, pipeline, subjects=subjects, ax=hist_ax, bins=bins,
            subject_colors=subject_colors, show_legend=False, title="",
        )
        hist_ax.set_ylabel("Count", fontsize=13, color="0.25")
        hist_ax.annotate(
            pipeline, xy=(0, 1), xycoords="axes fraction",
            xytext=(0, 6), textcoords="offset points",
            ha="left", va="baseline", fontsize=16, color="#222222",
        )

        values = _edge_metric_values(
            stats_ds, metric, edge_label, pipeline, subjects
        )
        sample = np.fromiter(values.values(), dtype=float)
        sample_max = max(sample_max, sample.max())
        # A KDE needs something to smooth: one value, or several identical
        # ones, has no bandwidth.  The ticks below carry the data either way.
        if sample.size > 1 and np.ptp(sample) > 0:
            sns.kdeplot(
                x=sample, ax=sample_ax, fill=True, linewidth=1.1,
                bw_adjust=0.8, clip=(0, None),
                color=RIDGE_COLOR, alpha=RIDGE_FILL_ALPHA,
            )
        else:
            sample_ax.set_ylim(0, 1)
        for subject, value in values.items():
            sample_ax.vlines(
                value, 0, 0.2, transform=sample_ax.get_xaxis_transform(),
                color=subject_colors[subject], linewidth=2.5,
            )

        sample_ax.set_ylabel("")
        sample_ax.tick_params(left=False, labelleft=False)
        sns.despine(ax=sample_ax, left=True)
        for ax in axes[r]:
            ax.tick_params(labelsize=12, colors="0.25")
            for spine in ax.spines.values():
                spine.set_color("0.7")

    # B holds a handful of values, so it is zoomed until they are legible,
    # rounded up to a round number rather than clipped if any lands outside.
    sample_cap = min(cap, max(sample_xlim, np.ceil(sample_max / 0.1) * 0.1))
    _apply_metric_axis(
        list(axes[:, 1]), sample_cap, ticks=np.arange(0, sample_cap + 0.05, 0.1),
    )

    # C is the ranking plot, so it keeps the ranking plot's own axis.
    _draw_ridges(
        ridge_axes, profiles, metric_short,
        label_size=ridge_label_size, stat_columns=("median",),
        label_side="right",
    )
    ridge_axes[-1].set_xlabel(_pooled_metric_label(metric_short), fontsize=14,
                              color="0.25")
    ridge_axes[-1].tick_params(labelsize=12, colors="0.25")

    for ax in axes[:-1].ravel():
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    axes[-1, 0].set_xlabel("Pearson r", fontsize=14, color="0.25")
    axes[-1, 1].set_xlabel(f"{metric_short}s for each connection", fontsize=14,
                           color="0.25")

    _subject_legend(axes[0, 0], subjects, fontsize=11, frameon=False,
                    loc="upper left")

    # Offset in points rather than figure fractions, so the letters clear the
    # row headings whatever *n_examples* does to the figure height.
    for ax, letter in ((axes[0, 0], "A"), (axes[0, 1], "B"),
                       (ridge_axes[0], "C")):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 28), textcoords="offset points",
                    ha="left", va="baseline", **PANEL_LABEL)

    # Room on the right for the median column and, outside it, the longest
    # pipeline name at roughly 0.6 em per character, since that is where
    # column C's row labels sit.
    longest = max(len(p) for p in summary.index)
    label_width = 0.6 * longest * ridge_label_size / 72
    stat_width = 0.55
    fig_height = fig.get_figheight()
    fig.subplots_adjust(
        left=0.85 / fig_width,
        right=1 - (label_width + stat_width + 0.25) / fig_width,
        top=1 - 0.72 / fig_height, bottom=0.7 / fig_height,
    )

    output_path = figure_path(output_dir, dataset_name, metric_short, "explainer")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {metric_short} explainer plot: {output_path}")

    return fig


# ---------------------------------------------------------------------------
# Grand explainer: the three steps, with the ranking drawn for several datasets
# ---------------------------------------------------------------------------

# One colour per dataset in the ranking column, from the same colour-blind safe
# family as the subjects and far enough apart to stay separable where three
# ridges overlap.
DATASET_PALETTE = ("#3D5A80", "#D55E00", "#009E73")

# Three fills stacked on one row go muddy at the alpha a single ridge uses.
DATASET_FILL_ALPHA = 0.22


def _draw_dataset_ridges(axes, profiles_by_dataset, order, dataset_colors,
                         label_size=11):
    """One row per pipeline, one filled histogram per dataset drawn inside it.

    *order* lists the pipelines top row first, as ranked by whichever dataset
    the caller chose, and *axes* must be as long.  Every curve is scaled to
    its own peak: the datasets hold different numbers of participants and
    connections, so their densities were never comparable, and what a row
    shows is the shape each dataset has for that pipeline.

    A dataset that does not have one of the pipelines contributes no curve to
    that row and a dash in its mean column.
    """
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
    label_x = max(column_x.values()) + STAT_LABEL_GAP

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
                              color=color, linewidth=1.1)
                text = f"{profiles.summary.loc[pipeline, 'mean']:.3f}"
            else:
                text = "-"
            ax.text(
                column_x[label], 0.5, text, transform=ax.transAxes,
                fontsize=label_size - 3, ha="right", va="center",
                color=color, family="monospace",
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
    # curves as well as the medians beneath them and the figure needs no
    # legend.  A dataset name is several times wider than the column of
    # numbers it heads, so the headers are set on the diagonal, each ending
    # above its own column.
    for label, x in column_x.items():
        axes[0].text(
            x, 1.6, label, transform=axes[0].transAxes,
            fontsize=label_size - 3, ha="right", va="bottom",
            rotation=30, rotation_mode="anchor",
            color=dataset_colors[label], family="monospace",
        )


def plot_ranks_grand_explainer(
    stats_by_dataset,
    raw_ds,
    cell,
    example_dataset,
    order_by,
    metric="iqr",
    dataset_name="all",
    output_dir="plots",
    xlim=DEFAULT_XLIM,
    subjects=None,
    example_pipelines=None,
    n_examples=3,
    subject_colors=None,
    dataset_colors=None,
    bins=25,
    sample_xlim=0.30,
):
    """``plot_ranks_explainer``, with column C drawn for every dataset at once.

    A and B are the explainer's, unchanged, and read one dataset: the raw
    repetitions of one connection per subject, then the metric of each of
    those histograms.  C is the ranking, but with one curve per dataset in
    every pipeline's row and one mean column per dataset, so a pipeline can
    be read across datasets along a single row.

    The rows are ranked by the mean of *order_by* alone.  Every dataset ranks the
    pipelines slightly differently; putting three orders in one figure is
    impossible, so one is chosen, named in the caption, and the others are
    shown against it -- which is the comparison worth seeing, since it is
    where the orders disagree that a ranking stops being a property of the
    pipelines and starts being a property of the dataset.

    Cost: the profiles are built one dataset at a time and only the histograms
    and summaries are kept, so peak memory is set by the largest single
    dataset rather than by all of them together -- as long as the datasets
    were opened with ``cache=False``, which is what the CLI does and what
    ``pipeline_profiles`` explains.

    Parameters
    ----------
    stats_by_dataset : mapping of str to xr.Dataset
        Pre-computed statistics per dataset.  C draws them in this order, and
        the names are what the figure prints.
    raw_ds : xr.Dataset
        Raw connectivity for columns A and B, from *example_dataset*.
    cell : int or str
        Connection shown in columns A and B.
    example_dataset : str
        Which dataset A and B unpack; must be a key of *stats_by_dataset* and
        must be the dataset *raw_ds* holds the repetitions of.
    order_by : str
        Which dataset's ranking sets the row order, least variable first.
    dataset_colors : mapping of str to str or None
        Colour per dataset.  Defaults to ``DATASET_PALETTE`` in the order the
        datasets are given.

    Returns
    -------
    matplotlib.Figure
    """
    metric = _validate_metric(metric)
    metric_short = _metric_short_name(metric)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    for name, label in (("example_dataset", example_dataset), ("order_by", order_by)):
        if label not in stats_by_dataset:
            raise KeyError(
                f"{name}={label!r} is not one of the datasets: "
                f"{list(stats_by_dataset)}"
            )

    profiles_by_dataset = {}
    for label, stats_ds in stats_by_dataset.items():
        start = time.perf_counter()
        profiles_by_dataset[label] = pipeline_profiles(
            # Ranked by the same statistic column C prints, so the numbers
            # read down the column in order.
            stats_ds, metric=metric, cap=xlim, sort_by="mean",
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

    if example_pipelines is None:
        example_pipelines = _example_pipelines(summary, n_examples)
    unranked = [p for p in example_pipelines if p not in summary.index]
    if unranked:
        raise KeyError(f"Example pipelines not in the {order_by} ranking: {unranked}")
    unmeasured = [
        p for p in example_pipelines
        if p not in profiles_by_dataset[example_dataset].summary.index
    ]
    if unmeasured:
        raise KeyError(
            f"Example pipelines missing from {example_dataset}, which columns A "
            f"and B are drawn from: {unmeasured}"
        )
    # Rows run in ranking order, as in column C.
    rows = [p for p in order if p in set(example_pipelines)]

    if subjects is None:
        subjects = [str(s) for s in raw_ds.subject.values]
    if subject_colors is None:
        subject_colors = {
            s: SUBJECT_PALETTE[i % len(SUBJECT_PALETTE)]
            for i, s in enumerate(subjects)
        }
    if dataset_colors is None:
        dataset_colors = {
            label: DATASET_PALETTE[i % len(DATASET_PALETTE)]
            for i, label in enumerate(stats_by_dataset)
        }

    _, _, edge_label = select_edge(raw_ds, cell)
    print(f"  example edge {cell!r} -> {edge_label}")

    _configure_plot_style()

    cap = profiles_by_dataset[order_by].bin_edges[-1]
    ridge_label_size = 11
    n_rows, n_pipelines = len(rows), len(order)
    fig_width = 19.0
    plot_height = max(n_rows * 3.0, n_pipelines * 0.42)
    fig = plt.figure(figsize=(fig_width, plot_height + 2.05))
    gs = fig.add_gridspec(
        n_rows, 3, width_ratios=[1.0, 0.85, 1.9], wspace=0.18, hspace=0.30,
    )

    axes = np.empty((n_rows, 2), dtype=object)
    for r in range(n_rows):
        axes[r, 0] = fig.add_subplot(gs[r, 0], sharex=axes[0, 0] if r else None)
        axes[r, 1] = fig.add_subplot(gs[r, 1], sharex=axes[0, 1] if r else None)

    ridge_gs = gs[:, 2].subgridspec(n_pipelines, 1, hspace=0.05)
    ridge_axes = [fig.add_subplot(ridge_gs[0])]
    ridge_axes += [
        fig.add_subplot(ridge_gs[i], sharex=ridge_axes[0])
        for i in range(1, n_pipelines)
    ]

    example_stats = stats_by_dataset[example_dataset]
    sample_max = 0.0
    for r, pipeline in enumerate(rows):
        hist_ax, sample_ax = axes[r]

        plot_edge_histograms(
            raw_ds, cell, pipeline, subjects=subjects, ax=hist_ax, bins=bins,
            subject_colors=subject_colors, show_legend=False, title="",
        )
        hist_ax.set_ylabel("Count", fontsize=13, color="0.25")
        hist_ax.annotate(
            pipeline, xy=(0, 1), xycoords="axes fraction",
            xytext=(0, 6), textcoords="offset points",
            ha="left", va="baseline", fontsize=16, color="#222222",
        )

        values = _edge_metric_values(
            example_stats, metric, edge_label, pipeline, subjects
        )
        sample = np.fromiter(values.values(), dtype=float)
        sample_max = max(sample_max, sample.max())
        if sample.size > 1 and np.ptp(sample) > 0:
            sns.kdeplot(
                x=sample, ax=sample_ax, fill=True, linewidth=1.1,
                bw_adjust=0.8, clip=(0, None),
                # B is one curve, not three stacked, so it keeps the fill the
                # single-dataset explainer gives it.
                color=dataset_colors[example_dataset], alpha=RIDGE_FILL_ALPHA,
            )
        else:
            sample_ax.set_ylim(0, 1)
        for subject, value in values.items():
            sample_ax.vlines(
                value, 0, 0.2, transform=sample_ax.get_xaxis_transform(),
                color=subject_colors[subject], linewidth=2.5,
            )

        sample_ax.set_ylabel("")
        sample_ax.tick_params(left=False, labelleft=False)
        sns.despine(ax=sample_ax, left=True)
        for ax in axes[r]:
            ax.tick_params(labelsize=12, colors="0.25")
            for spine in ax.spines.values():
                spine.set_color("0.7")

    sample_cap = min(cap, max(sample_xlim, np.ceil(sample_max / 0.1) * 0.1))
    _apply_metric_axis(
        list(axes[:, 1]), sample_cap, ticks=np.arange(0, sample_cap + 0.05, 0.1),
    )

    _draw_dataset_ridges(
        ridge_axes, profiles_by_dataset, order, dataset_colors,
        label_size=ridge_label_size,
    )
    ridge_axes[-1].set_xlabel(_pooled_metric_label(metric_short), fontsize=14,
                              color="0.25")
    ridge_axes[-1].tick_params(labelsize=12, colors="0.25")

    for ax in axes[:-1].ravel():
        ax.set_xlabel("")
        ax.tick_params(labelbottom=False)
    axes[-1, 0].set_xlabel("Pearson r", fontsize=14, color="0.25")
    axes[-1, 1].set_xlabel(f"{metric_short}s for each connection", fontsize=14,
                           color="0.25")

    _subject_legend(axes[0, 0], subjects, fontsize=11, frameon=False,
                    loc="upper left")

    for ax, letter in ((axes[0, 0], "A"), (axes[0, 1], "B"),
                       (ridge_axes[0], "C")):
        ax.annotate(letter, xy=(0, 1), xycoords="axes fraction",
                    xytext=(0, 28), textcoords="offset points",
                    ha="left", va="baseline", **PANEL_LABEL)

    # Room on the right for one mean column per dataset and, outside them,
    # the longest pipeline name at roughly 0.6 em per character.
    longest = max(len(p) for p in order)
    label_width = 0.6 * longest * ridge_label_size / 72
    stat_width = 0.5 * len(profiles_by_dataset)
    fig_height = fig.get_figheight()
    fig.subplots_adjust(
        left=0.85 / fig_width,
        right=1 - (label_width + stat_width + 0.25) / fig_width,
        top=1 - 0.72 / fig_height, bottom=0.7 / fig_height,
    )

    output_path = figure_path(output_dir, dataset_name, metric_short, "grand")
    fig.savefig(output_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved {metric_short} grand explainer: {output_path}")

    return fig

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

RIDGES = ("binned", "kde")


def _dataset_label(path: Path) -> str:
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
    parser.add_argument("--ridge", choices=RIDGES, default="binned",
                        help="Which ridge plot to draw: 'binned' (plot_ranks_binned, "
                             "shared-bin histograms off the xarray) or 'kde' "
                             "(plot_ranks, the original KDE over the dataframes). "
                             "--xlim applies to 'binned' only.")
    parser.add_argument("--xlim", type=float, default=DEFAULT_XLIM,
                        help=f"Upper x-axis limit for the ridges (default: "
                             f"{DEFAULT_XLIM}). The fraction of edges beyond it is "
                             "printed per row.")
    parser.add_argument("--raw-nc", type=Path, default=None,
                        help="Raw connectivity NetCDF (with the repetition dimension). "
                             "When given, an extra figure pairs the ridges with "
                             "per-edge histograms.")
    # An index is a position in the lower triangle, so the same number means a
    # different ROI pair under a different atlas size.  Prefer the label when
    # comparing datasets.
    cell = parser.add_mutually_exclusive_group()
    cell.add_argument("--cell-index", type=int, default=76626,
                      help="Edge shown in the histogram column, by position "
                           "(default: 76626, PCC/mPFC right hemisphere in the "
                           "400-ROI atlas -- NOT the same edge in a 434-ROI atlas)")
    cell.add_argument("--cell-label", type=str, default=None,
                      help="Edge shown in the histogram column, by atlas label. "
                           "Atlas-size independent, so prefer this across datasets.")
    cell.add_argument("--cell-regions", type=str, nargs=2, default=None,
                      metavar=("REGION_A", "REGION_B"),
                      help="Edge shown in the histogram column, by two fragments "
                           "of the region names. Survives prefix and 7- vs "
                           "17-network naming differences, so this is the most "
                           "portable option across datasets.")
    grand = parser.add_argument_group(
        "grand explainer",
        "One extra figure: the explainer, with the ranking column drawn for "
        "several datasets at once. Columns A and B stay with the dataset "
        "--raw-nc holds the repetitions of.",
    )
    grand.add_argument("--grand-stats-nc", type=Path, nargs="+", default=None,
                       metavar="STATS_NC",
                       help="Stats files to draw in the ranking column, in the "
                            "order they should be drawn. Needs --raw-nc. Each "
                            "dataset is named after its file.")
    grand.add_argument("--order-by", type=str, default=None, metavar="NAME",
                       help="Dataset whose ranking sets the row order "
                            "(default: the first of --grand-stats-nc)")
    grand.add_argument("--example-dataset", type=str, default=None,
                       metavar="NAME",
                       help="Dataset behind columns A and B (default: named "
                            "after the --raw-nc file)")
    parser.add_argument("--example-subjects", type=str, nargs="*", default=None,
                        help="Subjects overlaid in each histogram (default: all)")
    parser.add_argument("--example-pipelines", type=str, nargs="*", default=None,
                        help="Pipelines illustrated on the right (default: three "
                             "spread across the ranking)")
    return parser.parse_args()


def main():
    args = parse_args()

    stats_nc = args.stats_nc
    if not stats_nc.exists():
        raise FileNotFoundError(f"Statistics file not found: {stats_nc}")

    dataset_name = args.dataset_name or _dataset_label(stats_nc)

    print(f"Loading pre-computed stats from {stats_nc}")
    stats_ds = xr.open_dataset(stats_nc)
    print(f"  {dict(stats_ds.sizes)}")
    subjects = stats_ds.subject.values

    if args.ridge == "binned":
        def ridge(subject):
            plot_ranks_binned(
                stats_ds, metric=args.metric,
                subject=subject, dataset_name=dataset_name,
                output_dir=args.plot_dir, xlim=args.xlim,
            )
    else:
        # The dataframes are only built for the KDE ridge: melting every edge of
        # every subject costs ~17 GB on the large datasets.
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

    if args.raw_nc is not None:
        if not args.raw_nc.exists():
            raise FileNotFoundError(f"Raw connectivity file not found: {args.raw_nc}")
        print(f"Loading raw connectivity from {args.raw_nc}")
        raw_ds = xr.open_dataset(args.raw_nc)
        if args.cell_regions is not None:
            cell = find_edge(raw_ds, *args.cell_regions)
        elif args.cell_label is not None:
            cell = args.cell_label
        else:
            cell = args.cell_index
        plot_ranks_with_examples(
            stats_ds, raw_ds, cell,
            metric=args.metric, dataset_name=dataset_name,
            output_dir=args.plot_dir, xlim=args.xlim,
            subjects=args.example_subjects,
            example_pipelines=args.example_pipelines,
        )
        plot_ranks_explainer(
            stats_ds, raw_ds, cell,
            metric=args.metric, dataset_name=dataset_name,
            output_dir=args.plot_dir, xlim=args.xlim,
            subjects=args.example_subjects,
            example_pipelines=args.example_pipelines,
        )

        if args.grand_stats_nc:
            stats_by_dataset = {}
            for stats_path in args.grand_stats_nc:
                if not stats_path.exists():
                    raise FileNotFoundError(f"Statistics file not found: {stats_path}")
                print(f"Loading {stats_path}")
                # cache=False: three datasets are read in turn, and xarray
                # would otherwise hold every one of them until the process
                # ends rather than the largest one at a time.
                stats_by_dataset[_dataset_label(stats_path)] = xr.open_dataset(
                    stats_path, cache=False,
                )
            plot_ranks_grand_explainer(
                stats_by_dataset, raw_ds, cell,
                example_dataset=args.example_dataset or _dataset_label(args.raw_nc),
                order_by=args.order_by or next(iter(stats_by_dataset)),
                metric=args.metric, output_dir=args.plot_dir, xlim=args.xlim,
                subjects=args.example_subjects,
                example_pipelines=args.example_pipelines,
            )
            for ds in stats_by_dataset.values():
                ds.close()

        raw_ds.close()

    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
