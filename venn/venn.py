import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# --- the five component circles, in ellipse order ----------------------------
# (key, display label, ellipse: cx, cy, width, height, angle_deg, set-name anchor)
SETS = [
    ("GSR",       "GSR",         (0.428, 0.449, 0.87, 0.50, 155.0), (0.02, 0.72)),
    ("Motion",    "Motion",      (0.469, 0.543, 0.87, 0.50,  82.0), (0.72, 0.94)),
    ("icaAroma",  "ICA-AROMA",   (0.558, 0.523, 0.87, 0.50,  10.0), (0.97, 0.74)),
    ("CompCor",   "CompCor",     (0.578, 0.470, 0.87, 0.50, 118.0), (0.91, 0.05)),
    ("Scrubbing", "Scrubbing",   (0.489, 0.420, 0.87, 0.50,  46.0), (0.12, 0.05)),
]

# Okabe-Ito colour-blind-safe palette: maximally distinguishable hues.
COLORS = ["#0072B2", "#E69F00", "#009E73", "#D55E00", "#CC79A7"]

# Geometry controls for the central all-five overlap. Pushing the centres
# outward (SPREAD) and thinning the ellipses (HSCALE) both shrink the deep
# overlaps. These values keep the centre small while every region the
# pipelines need -- including the all-five centre for "everything" -- survives.
SPREAD = 1.30
HSCALE = 0.80

# --- the pipelines, numbered by the order in the original name array ----------
# number, name, frozenset of the components it contains (of the five above)
PIPELINES = [
    (1,  "GSR",                          {"GSR"}),
    (2,  "Wang2023ACompCor",             {"Motion", "CompCor"}),
    (3,  "Wang2023ACompCorGSR",          {"Motion", "CompCor", "GSR"}),
    (4,  "Wang2023Scrubbing",            {"Motion", "Scrubbing"}),
    (5,  "Wang2023ScrubbingGSR",         {"Motion", "Scrubbing", "GSR"}),
    (6,  "Wang2023Simple",               {"Motion"}),
    (7,  "Wang2023SimpleGSR",            {"Motion", "GSR"}),
    (8,  "aCompCor",                     {"CompCor"}),
    (9,  "baseline",                     set()),
    (10, "cCompCor",                     {"CompCor"}),
    (11, "everything",                   {"icaAroma", "Motion", "CompCor", "GSR", "Scrubbing"}),
    (12, "icaAroma",                     {"icaAroma"}),
    (13, "icaAromaACompCor",             {"icaAroma", "CompCor"}),
    (14, "icaAromaCCompCor",             {"icaAroma", "CompCor"}),
    (15, "icaAromaGSR",                  {"icaAroma", "GSR"}),
    (16, "icaAromaMotionParameters",     {"icaAroma", "Motion"}),
    (17, "icaAromaMotionParameters6",    {"icaAroma", "Motion"}),
    (18, "icaAromaMotionParametersGSR",  {"icaAroma", "Motion", "GSR"}),
    (19, "icaAromaScrubbing",            {"icaAroma", "Scrubbing"}),
    (20, "icaAromaScrubbingGSR",         {"icaAroma", "Scrubbing", "GSR"}),
    (21, "motionParameters",             {"Motion"}),
    (22, "motionParameters6",            {"Motion"}),
    (23, "motionParametersGSR",          {"Motion", "GSR"}),
    (24, "motionParametersScrubbing",    {"Motion", "Scrubbing"}),
    (25, "motionParametersScrubbingGSR", {"Motion", "Scrubbing", "GSR"}),
]


def spread_ellipses():
    """Ellipse params after pushing centres out from their common centroid."""
    cxs = np.array([e[2][0] for e in SETS])
    cys = np.array([e[2][1] for e in SETS])
    mx, my = cxs.mean(), cys.mean()
    out = []
    for _key, _lbl, (cx, cy, w, h, ang), _anchor in SETS:
        out.append((mx + SPREAD * (cx - mx), my + SPREAD * (cy - my),
                    w, h * HSCALE, ang))
    return out


def membership_grid(n=1500):
    """For every point of an n x n grid, which ellipses contain it (n,n,5 bool)."""
    xs = np.linspace(0.0, 1.0, n)
    ys = np.linspace(0.0, 1.0, n)
    gx, gy = np.meshgrid(xs, ys)
    inside = np.empty((n, n, len(SETS)), dtype=bool)
    for k, (cx, cy, w, h, ang) in enumerate(spread_ellipses()):
        t = np.deg2rad(ang)
        dx, dy = gx - cx, gy - cy
        xr = dx * np.cos(t) + dy * np.sin(t)
        yr = -dx * np.sin(t) + dy * np.cos(t)
        inside[:, :, k] = (xr / (w / 2)) ** 2 + (yr / (h / 2)) ** 2 <= 1.0
    return gx, gy, inside


def region_anchor(gx, gy, inside, wanted_keys):
    """Most-interior point of the region that is in exactly `wanted_keys`."""
    keys = [s[0] for s in SETS]
    want = np.array([k in wanted_keys for k in keys])
    mask = np.all(inside == want, axis=2)
    if not mask.any():
        return None
    # pick the point of the region farthest from any other region: maximise the
    # distance to the nearest grid point that is NOT in the region.
    from scipy.ndimage import distance_transform_edt
    dist = distance_transform_edt(mask)
    iy, ix = np.unravel_index(np.argmax(dist), dist.shape)
    return gx[iy, ix], gy[iy, ix]


def main(out="venn.png"):
    fig, ax = plt.subplots(figsize=(11, 11))
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.22, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")

    # ellipses (centres pushed outward so the deep overlaps stay small)
    for (key, label, _raw, anchor), (cx, cy, w, h, ang), color in zip(
            SETS, spread_ellipses(), COLORS):
        ax.add_patch(Ellipse((cx, cy), w, h, angle=ang, facecolor=color,
                             alpha=0.25, edgecolor=color, lw=2.0, zorder=1))
        # push the set name outward from the figure centre so it clears the ellipse
        ax_, ay_ = 0.5 + 1.35 * (anchor[0] - 0.5), 0.5 + 1.35 * (anchor[1] - 0.5)
        ax.text(ax_, ay_, label, color=color, fontsize=18, fontweight="bold",
                ha="center", va="center", zorder=5)

    gx, gy, inside = membership_grid()

    # group pipelines by the region (set of components) they fall into
    regions = {}
    for num, _name, comps in PIPELINES:
        regions.setdefault(frozenset(comps), []).append(num)

    missing = []
    for comps, nums in regions.items():
        label = ", ".join(str(n) for n in sorted(nums))
        if not comps:      # empty set -> outside every circle
            ax.text(0.5, -0.07, label, fontsize=14, fontweight="bold",
                    ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="0.6"))
            continue
        anchor = region_anchor(gx, gy, inside, comps)
        if anchor is None:
            missing.append((sorted(comps), nums))
            continue
        ax.text(*anchor, label, fontsize=12.5, fontweight="bold",
                ha="center", va="center", zorder=5)

    # numbered legend
    legend = "\n".join(f"{num:>2}  {name}" for num, name, _ in PIPELINES)
    ax.text(1.10, 0.5, legend, fontsize=9.5, family="monospace",
            va="center", ha="left", transform=ax.transAxes)
    if missing:
        print("WARNING: no region found for:")
        for comps, nums in missing:
            print(f"  pipelines {nums} -> {comps}")

    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
