import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse

# Pipelines and their component sets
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

# Five-petal symmetric layout: each ellipse sits at a different angle,
# creating a flower pattern where every pair overlaps. Spread and scale
# are tuned so that required regions are comfortably large while spurious
# ones (e.g. {GSR, CompCor} outside Motion) shrink to thin slivers.
#
# (key, label, (cx, cy, w, h, angle), (label_x, label_y))
SETS = [
    ("GSR",       "GSR",       (0.428, 0.449, 0.87, 0.50, 155.0), (0.02, 0.72)),
    ("Motion",    "Motion",    (0.469, 0.543, 0.87, 0.50,  82.0), (0.72, 0.94)),
    ("icaAroma",  "ICA-AROMA", (0.558, 0.523, 0.87, 0.50,  10.0), (0.97, 0.74)),
    ("CompCor",   "CompCor",   (0.578, 0.470, 0.87, 0.50, 118.0), (0.91, 0.05)),
    ("Scrubbing", "Scrubbing", (0.489, 0.420, 0.87, 0.50,  46.0), (0.12, 0.05)),
]

# Vivid palette (accessible for most colour-vision types)
COLORS = ["#FFB703", "#3A86FF", "#06D6A0", "#E63946", "#8338EC"]

SPREAD = 1.30
HSCALE = 0.80

KEYS = [s[0] for s in SETS]


def spread_ellipses():
    """Push ellipse centres outward from their centroid to shrink deep overlaps."""
    cxs = np.array([e[2][0] for e in SETS])
    cys = np.array([e[2][1] for e in SETS])
    mx, my = cxs.mean(), cys.mean()
    out = []
    for _key, _lbl, (cx, cy, w, h, ang), _anchor in SETS:
        out.append((mx + SPREAD * (cx - mx), my + SPREAD * (cy - my),
                    w, h * HSCALE, ang))
    return out


def _point_in_ellipse(px, py, cx, cy, w, h, ang_deg):
    t = np.deg2rad(ang_deg)
    dx, dy = px - cx, py - cy
    xr = dx * np.cos(t) + dy * np.sin(t)
    yr = -dx * np.sin(t) + dy * np.cos(t)
    return (xr / (w / 2)) ** 2 + (yr / (h / 2)) ** 2 <= 1.0


def membership_grid(n=1200):
    xs = np.linspace(-0.2, 1.2, n)
    ys = np.linspace(-0.25, 1.2, n)
    gx, gy = np.meshgrid(xs, ys)
    inside = np.empty((n, n, len(SETS)), dtype=bool)
    for k, (cx, cy, w, h, ang) in enumerate(spread_ellipses()):
        inside[:, :, k] = _point_in_ellipse(gx, gy, cx, cy, w, h, ang)
    return gx, gy, inside


def verify_regions():
    """Check every required pipeline region exists; report spurious ones."""
    _, _, inside = membership_grid(800)

    required = {frozenset(comps) for _, _, comps in PIPELINES}
    occupied = set()
    combos = inside.reshape(-1, len(SETS))
    for row in np.unique(combos, axis=0):
        region = frozenset(k for k, v in zip(KEYS, row) if v)
        occupied.add(region)

    missing = required - occupied
    spurious = occupied - required - {frozenset()}
    if missing:
        print("MISSING regions:")
        for r in sorted(missing, key=lambda s: (len(s), sorted(s))):
            print(f"  {set(r)}")
    else:
        print("All required pipeline regions exist.")
    if spurious:
        print(f"Spurious regions: {len(spurious)}")
        for r in sorted(spurious, key=lambda s: (len(s), sorted(s))):
            print(f"  {set(r)}")
    return missing, spurious


def main(out="venn.png"):
    fig, ax = plt.subplots(figsize=(9, 9))
    ax.set_xlim(-0.18, 1.18)
    ax.set_ylim(-0.22, 1.18)
    ax.set_aspect("equal")
    ax.axis("off")

    ellipses = spread_ellipses()
    for (_key, label, _raw, anchor), (cx, cy, w, h, ang), color in zip(
            SETS, ellipses, COLORS):
        ax.add_patch(Ellipse(
            (cx, cy), w, h, angle=ang,
            facecolor=color, alpha=0.25,
            edgecolor=color, lw=2.0, zorder=1,
        ))
        lx = 0.5 + 1.35 * (anchor[0] - 0.5)
        ly = 0.5 + 1.35 * (anchor[1] - 0.5)
        ax.text(lx, ly, label, color=color, fontsize=17, fontweight="bold",
                ha="center", va="center", zorder=5)

    fig.savefig(out, dpi=250, bbox_inches="tight")
    print(f"saved {out}")


if __name__ == "__main__":
    verify_regions()
    main()
