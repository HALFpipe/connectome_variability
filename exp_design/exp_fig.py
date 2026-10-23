#!/usr/bin/env python3
"""Portrait version of experimental_figure.py.

The landscape figure has two stacked rows, each flowing left → right:
    Row a: Dataset × Pipeline × Repetition → matrices → histograms
    Row b: Case-control comparisons → brain maps → t-test → patterns

Here the two rows become two side-by-side columns and each flow runs
top → bottom instead, so the whole figure is portrait and fits an A4
page comfortably.
"""

import os
import warnings

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import (
    Arc,
    Ellipse,
    FancyArrowPatch,
    FancyBboxPatch,
    Polygon,
    Rectangle,
)
from nilearn import datasets, image, plotting
from scipy import stats

# ─── Global styling ──────────────────────────────────────────
plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
    }
)

# Saved figure is squished to 80% of an A4 page's height (see FIG_H below).
# TEXT_SCALE is kept separate (and larger) so text reads well on the
# shorter page; spacing throughout the file was hand-tuned against it.
HEIGHT_SCALE = 0.80
TEXT_SCALE = 0.92
TITLE_SIZE = 17 * TEXT_SCALE
LABEL_SIZE = 13 * TEXT_SCALE
SMALL_SIZE = 10 * TEXT_SCALE
PANEL_LABEL_SIZE = 26 * TEXT_SCALE

ROW_BG = "#FFFFFF"
BORDER_COLOR = "#CCCCCC"

VENN_COLORS = ["#FFB703", "#3A86FF", "#06D6A0", "#E63946", "#8338EC"]
HIST_COLORS = {"sub-01": "C2", "sub-09": "C3", "sub-9040": "C1", "sub-13192": "C0"}

DISEASE_COLOR = "#E63946"
CONTROL_COLOR = "#3A86FF"
BEESWARM_COLOR = "#E8A838"

CELL_INDEX = 18705  # LH_Default_pCunPCC_4 -- LH_Default_PFC_12
HIST_PIPELINE = "icaAroma"

# ─── Portrait figure geometry ────────────────────────────────
FIG_W, FIG_H = 14, 20 * HEIGHT_SCALE
FIG_ASPECT = FIG_W / FIG_H  # < 1 for portrait; square content needs h = w / FIG_ASPECT


# ─── Venn diagram ────────────────────────────────────────────
VENN_SETS = [
    ("GSR", "GSR", (0.428, 0.449, 0.87, 0.50, 155.0), (0.02, 0.72)),
    ("Motion", "Motion", (0.469, 0.543, 0.87, 0.50, 82.0), (0.72, 0.94)),
    ("icaAroma", "ICA-AROMA", (0.558, 0.523, 0.87, 0.50, 10.0), (0.97, 0.74)),
    ("CompCor", "CompCor", (0.578, 0.470, 0.87, 0.50, 118.0), (0.91, 0.05)),
    ("Scrubbing", "Scrubbing", (0.489, 0.420, 0.87, 0.50, 46.0), (0.12, 0.05)),
]
VENN_SPREAD = 1.30
VENN_HSCALE = 0.80


def _spread_ellipses():
    cxs = np.array([e[2][0] for e in VENN_SETS])
    cys = np.array([e[2][1] for e in VENN_SETS])
    mx, my = cxs.mean(), cys.mean()
    return [
        (
            mx + VENN_SPREAD * (cx - mx),
            my + VENN_SPREAD * (cy - my),
            w,
            h * VENN_HSCALE,
            ang,
        )
        for _key, _lbl, (cx, cy, w, h, ang), _anchor in VENN_SETS
    ]


def draw_venn(ax):
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.22, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")

    for (_key, label, _raw, anchor), (cx, cy, w, h, ang), color in zip(
        VENN_SETS, _spread_ellipses(), VENN_COLORS
    ):
        ax.add_patch(
            Ellipse(
                (cx, cy),
                w, h, angle=ang, facecolor=color,
                alpha=0.25, edgecolor=color,
                lw=1.5, zorder=1,
            )
        )
        lx = 0.5 + 1.35 * (anchor[0] - 0.5)
        ly = 0.5 + 1.35 * (anchor[1] - 0.5)
        ax.text(
            lx,
            ly,
            label,
            color=color,
            fontsize=LABEL_SIZE,
            fontweight="bold",
            ha="center",
            va="center",
            zorder=5,
        )


# ─── Repetition circle with curved arrows ────────────────────
def draw_repetition_circle(ax):
    ax.set_xlim(-1.8, 1.8)
    ax.set_ylim(-1.8, 1.8)
    ax.set_aspect("equal")
    ax.axis("off")

    circle_r = 1.15  # wide enough to hold the "×100" label
    arrow_r = circle_r + 0.30

    ax.add_patch(
        plt.Circle((0, 0), circle_r, facecolor="#D6E6F5", edgecolor="#444444", lw=2.5, zorder=2)
    )
    ax.text(
        0, 0, "×100",
        fontsize=TITLE_SIZE + 6, fontweight="bold",
        ha="center", va="center", color="#333333", zorder=3,
    )

    for start in [20, 140, 260]:
        ax.add_patch(
            Arc(
                (0, 0),
                2 * arrow_r,
                2 * arrow_r,
                angle=0,
                theta1=start,
                theta2=start + 85,
                color="#555555",
                lw=2,
                zorder=1,
            )
        )
        end_rad = np.deg2rad(start + 85)
        tip = np.array([arrow_r * np.cos(end_rad), arrow_r * np.sin(end_rad)])
        back = np.array([arrow_r * np.cos(end_rad - 0.12), arrow_r * np.sin(end_rad - 0.12)])
        ax.annotate(
            "",
            xy=tip,
            xytext=back,
            arrowprops=dict(arrowstyle="-|>", color="#555555", lw=2),
        )


# ─── Connectivity matrix display ─────────────────────────────
def _build_lower_tri_matrix(cell_values, n_regions=40):
    """Reconstruct a lower-triangular matrix from cell values."""
    n_cells = n_regions * (n_regions - 1) // 2
    mat = np.full((n_regions, n_regions), np.nan)
    tril = np.tril_indices(n_regions, k=-1)
    mat[tril] = cell_values[:n_cells]
    return mat


def _draw_single_triangle(ax, mat, n):
    """Draw a single lower-triangular matrix with transparent background."""
    cmap = LinearSegmentedColormap.from_list(
        "bcyr",
        ["#00008B", "#0066DD", "#00CCFF", "#88EEFF",
         "#FFFFAA", "#FFCC44", "#FF6600", "#DD0000", "#880000"],
        N=256,
    )
    cmap.set_bad(color="white", alpha=0)
    ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1, aspect="equal", interpolation="nearest")
    tri = Polygon(
        [(-0.5, -0.5), (-0.5, n - 0.5), (n - 0.5, n - 0.5)],
        closed=True,
        fill=False,
        edgecolor="#555555",
        lw=1.0,
        zorder=5,
    )
    ax.add_patch(tri)
    ax.set_xlim(-0.5, n - 0.5)
    ax.set_ylim(n - 0.5, -0.5)
    ax.set_facecolor("none")
    ax.axis("off")


def _draw_circles_horizontal(fig, x, y, n=3, spacing=0.010, size=7, color="#333355"):
    for i in range(n):
        offset = (i - (n - 1) / 2) * spacing
        fig.text(x + offset, y, "●", fontsize=size, ha="center", va="center", color=color)


def _draw_circles_vertical(fig, x, y, n=3, spacing=0.014, size=7, color="#333355"):
    for i in range(n):
        offset = (i - (n - 1) / 2) * spacing
        fig.text(x, y - offset, "●", fontsize=size, ha="center", va="center", color=color)


def draw_connectivity_grid(fig, ds, x0, y0, width, height):
    """Two pipeline columns, each a stack of three repetitions.

    Matrix boxes are kept physically square by shrinking their vertical
    figure-fraction by ``FIG_ASPECT`` (the figure is taller than wide).
    """
    pipe_indices = [0, 24]
    subject_idx = 0
    n_regions = 40
    n_cells = n_regions * (n_regions - 1) // 2

    mid_gap = width * 0.30  # empty middle column separates the two pipelines
    mat_w = (width - mid_gap) / 2
    mat_h = mat_w * FIG_ASPECT  # square on the page
    stack_overlap = mat_h * 0.15

    top_h = mat_h
    stack_h = mat_h + 2 * stack_overlap
    available_gap = height - top_h - stack_h - 0.02
    gap_h = max(available_gap, 0.024)

    bot_y = y0
    gap_y = bot_y + stack_h
    top_y = gap_y + gap_h

    def col_x(col):
        if col == 0:
            return x0
        return x0 + mat_w + mid_gap

    def _place_tri(pipe_idx, rep_idx, x, y_base):
        ax = fig.add_axes([x, y_base, mat_w, mat_h])
        cell_vals = ds.functional_connectivity.isel(
            iteration=rep_idx,
            pipeline=pipe_idx,
            subject=subject_idx,
        ).values[:n_cells]
        mat = _build_lower_tri_matrix(cell_vals, n_regions)
        _draw_single_triangle(ax, mat, n_regions)

    # ── Top row: clean single row, 2 pipelines (repetition 1) ──
    for col in range(2):
        _place_tri(pipe_indices[col], 0, col_x(col), top_y)

    # ── Bottom: 3 stacked matrices per column (showing repetitions) ──
    for col in range(2):
        for i, rep_idx in enumerate([0, 1, 98]):
            y_base = bot_y + stack_h - mat_h - i * stack_overlap
            _place_tri(pipe_indices[col], rep_idx, col_x(col), y_base)

    # ── Column labels ────────────────────────────────────────
    tri_cx_0 = col_x(0) + mat_w * 0.50
    tri_cx_1 = col_x(1) + mat_w * 0.50
    mid_x = x0 + mat_w + mid_gap / 2
    label_y = top_y + mat_h + 0.006

    fig.text(tri_cx_0, label_y, "pipeline 1",
             fontsize=SMALL_SIZE, ha="center", va="bottom", color="#444444")
    fig.text(tri_cx_1, label_y, "pipeline 25",
             fontsize=SMALL_SIZE, ha="center", va="bottom", color="#444444")

    # Big dots (pipelines 2–24) aligned with the pipeline labels.
    DOT_SIZE = 15 * TEXT_SCALE
    _draw_circles_horizontal(fig, mid_x, label_y + 0.006, n=3, spacing=0.020, size=DOT_SIZE, color="#555555")

    # ── Row labels (kept clear of the first column) ──────────
    top_label_y = top_y + mat_h * 0.50
    label_x = col_x(0) - 0.012
    fig.text(label_x, top_label_y, "repetition 1",
             fontsize=SMALL_SIZE - 1, ha="right", va="center", color="#444444")

    bot_label_y = bot_y + stack_h * 0.25
    fig.text(label_x, bot_label_y, "repetition 100",
             fontsize=SMALL_SIZE - 1, ha="right", va="center", color="#444444")

    # ── Vertical dots (repetitions) — same size as the big dots ──
    gap_center_y = gap_y - gap_h * 0.20
    _draw_circles_vertical(fig, tri_cx_0, gap_center_y, n=3, spacing=0.013, size=DOT_SIZE, color="#555555")
    _draw_circles_vertical(fig, tri_cx_1, gap_center_y, n=3, spacing=0.013, size=DOT_SIZE, color="#555555")

    # ── Rectangle around top row (includes the "repetition 1" label) ──
    rx0 = label_x - 0.050
    rx1 = col_x(1) + mat_w + 0.032
    ry0 = top_y - 0.006
    ry1 = label_y + 0.016

    fig.add_artist(Rectangle(
        (rx0, ry0), rx1 - rx0, ry1 - ry0,
        transform=fig.transFigure,
        facecolor="none", edgecolor="#1a5fcc", lw=1.5, ls="--",
        clip_on=False, zorder=0,
    ))

    # "traditional multiverse" outside the box, upper-right corner.
    fig.text(
        rx1, ry1 + 0.003,
        "traditional multiverse",
        fontsize=SMALL_SIZE, ha="right", va="bottom",
        color="#1a5fcc", fontstyle="italic",
    )

    # ── Outer red box: the "repeated multiverse" (grid + traditional box) ──
    red_x0 = rx0 - 0.010
    red_x1 = rx1 + 0.012
    red_y0 = bot_y - 0.010
    red_y1 = ry1 + 0.014
    fig.add_artist(Rectangle(
        (red_x0, red_y0), red_x1 - red_x0, red_y1 - red_y0,
        transform=fig.transFigure,
        facecolor="none", edgecolor="#E63946", lw=1.5, ls="--",
        clip_on=False, zorder=0,
    ))
    fig.text(
        red_x1, red_y1 + 0.003,
        "repeated multiverse",
        fontsize=SMALL_SIZE, ha="right", va="bottom",
        color="#E63946", fontstyle="italic",
    )


# ─── Histograms (real data) ──────────────────────────────────
def draw_histograms(ax, ds):
    """Draw overlapping histograms using actual dataset values."""
    pipe_idx = list(ds.pipeline.values).index(HIST_PIPELINE)

    for subj_idx, subject in enumerate(ds.subject.values):
        data = ds.functional_connectivity.isel(
            cell=CELL_INDEX, pipeline=pipe_idx, subject=subj_idx
        ).values
        color = HIST_COLORS.get(str(subject), f"C{subj_idx}")
        ax.hist(
            data, bins=25, alpha=0.5, label=str(subject), color=color, edgecolor="none"
        )

    ax.set_xlabel("Pearson r", fontsize=LABEL_SIZE)
    ax.set_ylabel("Count", fontsize=LABEL_SIZE)
    ax.legend(fontsize=SMALL_SIZE - 1, framealpha=0.7, loc="upper left")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=SMALL_SIZE)


# ─── T-test illustration ─────────────────────────────────────
def draw_ttest(ax):
    x = np.linspace(-0.2, 0.9, 300)
    mu_d, mu_c = 0.18, 0.52
    sigma = 0.12
    y_dis = stats.norm.pdf(x, mu_d, sigma)
    y_ctl = stats.norm.pdf(x, mu_c, sigma)

    # Outline only, no fill
    ax.plot(x, y_dis, color=DISEASE_COLOR, lw=2.5, zorder=3)
    ax.plot(x, y_ctl, color=CONTROL_COLOR, lw=2.5, zorder=3)

    # Labels above peaks
    peak_y = stats.norm.pdf(mu_d, mu_d, sigma)
    ax.text(
        mu_d, peak_y * 1.08, "Group with\ndisease",
        ha="center", va="bottom", fontsize=LABEL_SIZE,
        color=DISEASE_COLOR, fontweight="bold",
    )
    ax.text(
        mu_c, peak_y * 1.08, "Control\ngroup",
        ha="center", va="bottom", fontsize=LABEL_SIZE,
        color=CONTROL_COLOR, fontweight="bold",
    )

    ax.set_xlim(-0.15, 0.85)
    ax.set_ylim(-0.15, peak_y * 1.6)  # headroom so the two-line labels stay inside the axes
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.set_yticks([])
    ax.tick_params(labelsize=SMALL_SIZE)


# ─── Beeswarm / strip plot ───────────────────────────────────
def _beeswarm_jitter(data, width=0.3, n_bins=25):
    hist, bin_edges = np.histogram(data, bins=n_bins)
    bin_indices = np.clip(np.digitize(data, bin_edges[:-1]) - 1, 0, len(hist) - 1)
    max_count = max(hist)
    jitter = np.zeros_like(data)
    for b in range(len(hist)):
        mask = bin_indices == b
        count = mask.sum()
        if count > 0:
            spread = width * min(count / max_count, 1)
            jitter[mask] = np.linspace(-spread, spread, count)
    return jitter


def draw_beeswarm(ax):
    rng = np.random.default_rng(42)
    pipelines = ["Pipeline with\nno variability", "Pipeline with\nsome variability", "Pipeline with\nhigh variability"]
    pipe_colors = [VENN_COLORS[1], VENN_COLORS[3], VENN_COLORS[0]]  # blue, red, yellow
    pipe_edge = ["#1a5fcc", "#b02a38", "#cc8f00"]

    # Pattern: 1 = mostly above line, 2 = all below line, 3 = spread around line
    sig_line = -np.log10(0.05)  # ≈ 1.3
    data_a = np.full(100, sig_line + 1.5) + rng.uniform(-0.02, 0.02, 100)  # nearly no spread
    data_b = rng.normal(sig_line - 0.7, 0.25, 100)   # all below
    data_c = np.concatenate(
        [
            rng.normal(sig_line + 0.5, 0.5, 50),
            rng.normal(sig_line - 0.5, 0.4, 50),
        ]
    )
    rng.shuffle(data_c)

    all_data = [data_a, data_b, data_c]

    for i, (data, color, edge) in enumerate(zip(all_data, pipe_colors, pipe_edge)):
        jitter = _beeswarm_jitter(data, width=0.30)
        ax.scatter(
            i + jitter,
            data,
            s=16,
            alpha=0.55,
            color=color,
            edgecolors=edge,
            linewidths=0.3,
            zorder=2,
        )

    # Single horizontal line crossing all three columns
    ax.axhline(y=-np.log10(0.05), color="#333333", lw=1.5, ls="-", zorder=3)

    ax.set_xticks(range(len(pipelines)))
    ax.set_xticklabels(pipelines, fontsize=LABEL_SIZE)
    ax.set_ylabel(r"$-\log_{10}(p)$", fontsize=LABEL_SIZE)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=SMALL_SIZE)
    ax.set_ylim(bottom=-0.3)


# ─── Brain stat maps ─────────────────────────────────────────
def prepare_brain_data():
    print("  Loading atlases...")
    schaefer = datasets.fetch_atlas_schaefer_2018(
        n_rois=400, yeo_networks=17, resolution_mm=1
    )
    atlas_img = (
        nib.load(schaefer.maps) if isinstance(schaefer.maps, str) else schaefer.maps
    )
    atlas_data = np.asanyarray(atlas_img.dataobj, dtype=np.int32)

    atlas_labels = {}
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    with open(
        os.path.join(project_dir, "oasis", "atlas-Schaefer2018Combined_dseg.tsv")
    ) as fh:
        for line in fh:
            parts = line.strip().split("\t")
            if len(parts) == 2:
                atlas_labels[int(parts[0])] = parts[1]

    def get_network(label):
        tokens = label.split("_")
        return tokens[3] if len(tokens) >= 4 else ""

    # ── DMN disconnectivity (HC > AD) ────────────────────────
    dmn_map = np.zeros(atlas_data.shape, dtype=np.float64)
    score_map = {
        "pcunpcc": (6.5, -0.3, 0.5),
        "pfcm": (5.8, -0.3, 0.4),
        "ipl": (5.0, -0.3, 0.5),
        "temp": (4.0, -0.3, 0.5),
        "rsp": (4.5, -0.2, 0.3),
        "phc": (4.2, -0.2, 0.3),
        "pfc": (3.8, -0.2, 0.4),
    }
    for idx in range(1, 401):
        label = atlas_labels.get(idx, "")
        net = get_network(label)
        if net not in ("DefaultA", "DefaultB", "DefaultC"):
            continue
        lo = label.lower()
        rng_i = np.random.default_rng(idx)
        base, lo_off, hi_off = 2.5, -0.3, 0.5
        for key, (b, l, h) in score_map.items():
            if key in lo:
                base, lo_off, hi_off = b, l, h
                break
        dmn_map[atlas_data == idx] = np.clip(
            base + rng_i.uniform(lo_off, hi_off), 2.0, 7.0
        )
    dmn_img = image.new_img_like(atlas_img, dmn_map)

    # ── Thalamo-sensory dysconnectivity (HC > SCZ) ───────────
    # Sensory targets of the updated_gp `thalamus_sensory` contrast:
    # Schaefer visual (Vis*) and somatomotor (SomMot*) parcels.
    thal_map = np.zeros(atlas_data.shape, dtype=np.float64)
    for idx in range(1, 401):
        net = get_network(atlas_labels.get(idx, ""))
        if net not in ("SomMotA", "SomMotB", "VisCent", "VisPeri"):
            continue
        rng_i = np.random.default_rng(idx + 1000)
        base = 5.5 if net.startswith("SomMot") else 4.5
        score = base + rng_i.uniform(-0.5, 1.0)
        thal_map[atlas_data == idx] = np.clip(score, 2.0, 7.0)

    ho_sub = datasets.fetch_atlas_harvard_oxford("sub-maxprob-thr25-1mm")
    ho_img = nib.load(ho_sub.maps) if isinstance(ho_sub.maps, str) else ho_sub.maps
    thal_indices = [i for i, lab in enumerate(ho_sub.labels) if "thalam" in lab.lower()]
    ho_resampled = image.resample_to_img(ho_img, atlas_img, interpolation="nearest")
    ho_data = np.asanyarray(ho_resampled.dataobj, dtype=np.int32)
    for ti in thal_indices:
        thal_map[(ho_data == ti) & (thal_map == 0)] = 6.0
    thal_img = image.new_img_like(atlas_img, thal_map)

    return dmn_img, thal_img


def draw_brains(fig, dmn_img, thal_img, specs):
    VMIN, VMAX = 2.0, 7.0
    mni = datasets.load_mni152_template(resolution=1)

    cmap_red = LinearSegmentedColormap.from_list(
        "custom_red",
        ["#4a0000", "#8b0000", "#cc2222", "#e65555", "#ff9999", "#ffe5e5"],
        N=256,
    )
    cmap_purple = LinearSegmentedColormap.from_list(
        "custom_purple",
        ["#1a0033", "#3d0077", "#6622aa", "#8338EC", "#b580f5", "#e5d5ff"],
        N=256,
    )

    stat_kw = dict(
        black_bg=False,
        vmax=VMAX,
        threshold=VMIN,
        symmetric_cbar=False,
        colorbar=False,
        annotate=False,
        draw_cross=False,
        dim=-0.3,
    )

    # Outline colour per map: the darkest shade of its own colormap.
    edge_red, edge_purple = "#4a0000", "#1a0033"

    for pos, img, cmap, edge in zip(
        specs,
        [dmn_img, thal_img],
        [cmap_red, cmap_purple],
        [edge_red, edge_purple],
    ):
        ax = fig.add_axes(pos)
        display = plotting.plot_stat_map(
            img,
            bg_img=mni,
            display_mode="x",
            cut_coords=[-7],
            cmap=cmap,
            axes=ax,
            figure=fig,
            **stat_kw,
        )
        # Border around the suprathreshold areas, so their edges are explicit.
        suprathreshold = image.new_img_like(
            img, (np.asanyarray(img.dataobj) >= VMIN).astype(np.float64)
        )
        display.add_contours(
            suprathreshold, levels=[0.5], colors=[edge], linewidths=0.8
        )


# ─── Flow arrow helper (vertical, pointing down) ─────────────
def flow_arrow(fig, x1, y1, x2, y2):
    arrow = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        transform=fig.transFigure,
        arrowstyle="-|>",
        color="#555555",
        lw=2,
        mutation_scale=15,
        clip_on=False,
    )
    arrow.set_zorder(10)
    fig.add_artist(arrow)


# ─── Card helper ─────────────────────────────────────────────
CARD_X = 0.045
CARD_W = 0.19


def draw_cards(fig, items, y_start, spacing, card_h, card_x=CARD_X, card_w=CARD_W,
               horizontal=False, name_size=LABEL_SIZE, desc_size=SMALL_SIZE):
    """Draw colored cards with left-edge accents.

    Parameters
    ----------
    items : list of (name, description | None, color)
        Each entry gets a card.  If *description* is None the card holds
        a single centered label; otherwise the name sits at the top and
        the description below it.
    horizontal : bool
        When True the cards are laid out left → right (``card_x`` is the
        left edge of the first card, ``spacing`` the horizontal step and
        ``y_start`` the shared top edge).  When False they stack top →
        bottom as before.
    """
    for i, (name, desc, color) in enumerate(items):
        if horizontal:
            x_left = card_x + i * spacing
            y_bot = y_start - card_h
        elif desc is None:
            x_left = card_x
            y_bot = (y_start - i * spacing) - card_h / 2
        else:
            x_left = card_x
            y_bot = y_start - i * spacing - card_h

        card = FancyBboxPatch(
            (x_left, y_bot), card_w, card_h,
            boxstyle="round,pad=0.003",
            facecolor=color, edgecolor="none", alpha=0.12,
            transform=fig.transFigure, clip_on=False,
        )
        fig.add_artist(card)
        edge = FancyBboxPatch(
            (x_left, y_bot), 0.003, card_h,
            boxstyle="round,pad=0.001",
            facecolor=color, edgecolor="none", alpha=0.85,
            transform=fig.transFigure, clip_on=False,
        )
        fig.add_artist(edge)

        if desc is None:
            fig.text(
                x_left + 0.008, y_bot + card_h / 2, name,
                fontsize=name_size, va="center", fontweight="bold", color=color,
            )
        else:
            fig.text(
                x_left + 0.008, y_bot + card_h - 0.006, name,
                fontsize=name_size, fontweight="bold", va="top", color=color,
            )
            fig.text(
                x_left + 0.008, y_bot + card_h - 0.026, desc,
                fontsize=desc_size, va="top", linespacing=1.3, color="#555555",
            )


# ─── Main ────────────────────────────────────────────────────
def main():
    print("Loading connectivity data...")
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_dir = os.path.dirname(script_dir)
    ds = xr.open_dataset(os.path.join(project_dir, "data", "ds_fm25_2.nc"))

    print("Preparing brain data...")
    dmn_img, thal_img = prepare_brain_data()

    print("Building figure...")
    fig = plt.figure(figsize=(FIG_W, FIG_H), facecolor="white", dpi=150)

    # ── Column backgrounds (two side-by-side panels) ─────────
    for x in [0.012, 0.512]:
        bg = FancyBboxPatch(
            (x, 0.012),
            0.476,
            0.976,
            boxstyle="round,pad=0.006",
            facecolor=ROW_BG,
            edgecolor=BORDER_COLOR,
            lw=2,
            transform=fig.transFigure,
            clip_on=False,
        )
        bg.set_zorder(-1)
        fig.add_artist(bg)

    # ── Panel labels ─────────────────────────────────────────
    fig.text(0.022, 0.983, "a", fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")
    fig.text(0.522, 0.983, "b", fontsize=PANEL_LABEL_SIZE, fontweight="bold", va="top")

    # Column centres for arrows / centred content.
    CX_A = 0.250
    CX_B = 0.750

    # ═════════════════════════════════════════════════════════
    # COLUMN A — datasets → pipelines → matrices → histograms
    # ═════════════════════════════════════════════════════════

    # ── Datasets (horizontal row of cards) ──────────────────
    fig.text(
        CX_A, 0.975, "3 datasets",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top", color="#222222",
    )
    draw_cards(
        fig,
        items=[
            ("4subs", "n = 4", "#3A86FF"),
            ("OASIS-3", "n = 86 AD\nn = 86 HC", DISEASE_COLOR),
            ("CNP", "n = 38 SCZ\nn = 91 HC", "#8338EC"),
        ],
        y_start=0.945,
        spacing=0.152,
        card_h=0.056,  # matches the case-control cards in column b
        card_x=0.030,
        card_w=0.143,
        horizontal=True,
        name_size=LABEL_SIZE * 1.15,
        desc_size=SMALL_SIZE * 1.15,
    )

    # ── Preprocessing pipelines (venn + repetition circle) ───
    fig.text(
        CX_A, 0.876, "25 preprocessing pipelines",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top",
    )
    # Venn as large as the brain maps in column b.
    ax_venn = fig.add_axes([0.045, 0.658, 0.220, 0.195])
    draw_venn(ax_venn)

    # ×100 repetition circle sits beside the venn (same row).
    ax_rep = fig.add_axes([0.315, 0.716, 0.115, 0.078])
    draw_repetition_circle(ax_rep)

    flow_arrow(fig, CX_A, 0.654, CX_A, 0.624)  # pipelines → matrices  (aligned with column b)

    # ── Connectivity matrix grid (centred within the column) ──
    fig.text(
        CX_A, 0.610, "25 × 100 = 2500 matrices per participant",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top",
    )
    draw_connectivity_grid(fig, ds, x0=0.100, y0=0.305, width=0.31, height=0.24)

    flow_arrow(fig, CX_A, 0.290, CX_A, 0.260)  # matrices → histograms  (aligned with column b)

    # ── Histograms ───────────────────────────────────────────
    fig.text(
        CX_A, 0.254,
        f"Distribution of FC values of PCC/mPFC\nconnection for {HIST_PIPELINE}",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top", linespacing=1.2,
    )
    ax_hist = fig.add_axes([0.085, 0.045, 0.340, 0.170])
    draw_histograms(ax_hist, ds)

    # ═════════════════════════════════════════════════════════
    # COLUMN B — comparisons → brains → t-test → patterns
    # ═════════════════════════════════════════════════════════

    # ── Case-control comparison cards (horizontal row) ───────
    fig.text(
        CX_B, 0.975, "Case-control comparisons",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top", color="#222222",
    )
    draw_cards(
        fig,
        items=[
            ("Alzheimer's (OASIS-3)", "default mode network\ndysconnectivity", DISEASE_COLOR),
            ("Schizophrenia (CNP)", "thalamus-sensory\ndysconnectivity", "#8338EC"),
        ],
        y_start=0.945,
        spacing=0.233,
        card_h=0.056,
        card_x=0.530,
        card_w=0.215,
        horizontal=True,
        name_size=LABEL_SIZE * 1.15,
        desc_size=SMALL_SIZE * 1.15,
    )

    # ── Brain maps (side by side, tucked under the cards) ────
    brain_w, brain_h = 0.215, 0.200
    brain_y = 0.657
    brain_left_x = 0.525
    brain_right_x = 0.760
    fig.text(
        brain_left_x + brain_w / 2, 0.875, "HC > AD",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top",
    )
    fig.text(
        brain_right_x + brain_w / 2, 0.875, "HC > SCZ",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top",
    )
    draw_brains(
        fig, dmn_img, thal_img,
        [
            [brain_left_x, brain_y, brain_w, brain_h],
            [brain_right_x, brain_y, brain_w, brain_h],
        ],
    )

    flow_arrow(fig, CX_B, 0.654, CX_B, 0.624)  # brains → t-test  (aligned with column a)

    # ── T-test illustration (spans the column, ×100 underneath) ──
    fig.text(
        CX_B, 0.610, "Statistical test",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top",
    )
    ax_ttest = fig.add_axes([0.550, 0.380, 0.40, 0.195])
    draw_ttest(ax_ttest)

    ax_rep_b = fig.add_axes([CX_B - 0.0575, 0.298, 0.115, 0.076])
    draw_repetition_circle(ax_rep_b)

    flow_arrow(fig, CX_B, 0.290, CX_B, 0.260)  # t-test → patterns  (aligned with column a)

    # ── Beeswarm (same size as the column-a histogram) ──────
    fig.text(
        CX_B, 0.254, "Possible between-group differences",
        fontsize=TITLE_SIZE, fontweight="bold", ha="center", va="top",
    )
    ax_bee = fig.add_axes([0.585, 0.045, 0.340, 0.170])
    draw_beeswarm(ax_bee)

    # ── Save ─────────────────────────────────────────────────
    ds.close()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "exp_fig.png")
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
