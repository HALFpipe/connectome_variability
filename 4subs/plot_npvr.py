"""
Compute and plot the Numerical-to-Population Variability Ratio (NPVR)
per edge and pipeline, following Chatelain et al. (Section 4.3.1).

Terminology mapping from the paper to our data:
  - "numerical variability" (within-subject, across MCA repetitions)
    ==> within-subject variance across preprocessing iterations
  - "population variability" (within-repetition, across subjects)
    ==> between-subject variance within each iteration
"""

import warnings
import numpy as np
import xarray as xr
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Suppress expected warnings from variance with insufficient data points
warnings.filterwarnings("ignore", message="Degrees of freedom <= 0 for slice")


def compute_npvr_all_edges(ds, min_subject_frac=1, min_iter_frac=1):
    """
    Compute NPVR for every (edge, pipeline) combination.nvpr = 𝜎 num / 𝜎 pop
    Within-subject variability, sigma_num (Eq. 1).
    For each subject, compute variance across iterations (ddof=1) {use k-1 for unbiased estimate},
    then average across subjects and take the square root (to get 𝜎 instread of 𝜎2).
    Within-iteration variability, sigma_pop (Eq. 2).
    For each iteration, compute variance across subjects (ddof=1),
    then average across iterations and take the square root.
    """

    fc = ds.functional_connectivity
    n_edges = ds.sizes["cell"]
    n_iter = ds.sizes["iteration"]
    n_pipe = ds.sizes["pipeline"]
    n_subj = ds.sizes["subject"]
    print(f"Computing NPVR for {n_edges:,} edges x {n_pipe} pipelines...")

    # sigma_within: var across iterations, mean across subjects, sqrt  (Eq. 1)
    var_within = fc.var(dim="iteration", ddof=1)
    sigma_within = np.sqrt(var_within.mean(dim="subject"))

    # sigma_pop: var across subjects, mean across iterations, sqrt  (Eq. 2)
    var_pop = fc.var(dim="subject", ddof=1)
    sigma_pop = np.sqrt(var_pop.mean(dim="iteration"))

    result = sigma_within / sigma_pop

    # Strict filtering: require sufficient data coverage
    valid_iter_count = fc.count(dim="iteration")
    min_iters_needed = int(n_iter * min_iter_frac)
    subject_has_enough_data = valid_iter_count >= min_iters_needed
    n_valid_subjects = subject_has_enough_data.sum(dim="subject")
    min_subjects_needed = int(n_subj * min_subject_frac)
    result = result.where(n_valid_subjects >= min_subjects_needed)

    n_valid = int(result.count())
    print(f"  {n_valid:,}/{result.size:,} valid NPVR values")
    print(f"  (required: {min_subjects_needed}+ subjects with {min_iters_needed}+ iterations each)")

    return result


def plot_npvr_distributions(npvr_da, output_dir="plots_npvr", dataset_name="fmriprep_25"):
    """
    Plot NPVR distributions across edges for each pipeline.
    Creates a ridgeline-style plot with one KDE per pipeline,sorted by median NPVR.
    Inspiration from plot comes from notebooks_reference_lea/PlotHDL.ipynb
    """
    import pandas as pd
    
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    pipelines = npvr_da.pipeline.values

    # Build a long-form df
    rows = []
    median_npvr = {}
    mean_npvr = {}
    for pipeline in pipelines:
        values = npvr_da.sel(pipeline=pipeline).values
        values = values[np.isfinite(values)]
        median_npvr[pipeline] = np.median(values)
        mean_npvr[pipeline] = np.mean(values)
        for v in values:
            rows.append({"pipeline": str(pipeline), "npvr": v})
    df = pd.DataFrame(rows)
    sorted_pipelines = sorted(mean_npvr, key=lambda p: mean_npvr[p]) #sort by median npvr
    
    plt.rc("font", size=16)
    g = sns.FacetGrid(df, row="pipeline", row_order=sorted_pipelines, height=0.6, aspect=18, despine=False, sharex=True,sharey=False)
    
    for ax, pipeline in zip(g.axes.flat, sorted_pipelines):
        dat = df.loc[df["pipeline"] == pipeline, "npvr"]
        sns.kdeplot(
            x=dat, ax=ax, fill=True, linewidth=1,
            bw_adjust=0.8, clip=(0, None), cut=0, color="#5a7d9a",
        )
        ax.text(-0.05, 0.5, pipeline, transform=ax.transAxes, fontsize=14, ha="right", va="center")
        ax.text(1.02, 0.5, f"mean={mean_npvr[pipeline]:.2f}", transform=ax.transAxes, fontsize=12, ha="left", va="center")
        # ax.set_xlim(0, 4)
        ax.set_title("")
        ax.set_ylabel("")

    g.set_titles(template="")
    g.set_axis_labels("NPVR", "")
    g.set_yticklabels(labels=[])
    sns.despine(left=True, bottom=True)
    g.tight_layout()
    plt.subplots_adjust(hspace=0.05, left=0.2, right=0.88, top=0.92)
    g.figure.suptitle(f"{dataset_name} -- NPVR Distribution for all edges",fontsize=20, fontweight="bold")

    filepath = output_path / f"{dataset_name}_npvr_distribution.png"
    g.figure.savefig(filepath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(g.figure)
    print(f"Saved: {filepath}")


def visualize_npvr_edges(ds, npvr_da, pipeline, n_examples=4, output_dir="plots_npvr", mode="high", threshold=None):
    """
    Visualize edges with certain NPVR values.
    mode="high": within-subject var > between-subject var (NPVR > threshold, default 0.9)
    mode="low": between-subject var > within-subject var (NPVR < threshold, default 0.1)
    """
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    if threshold is None:
        threshold = 0.9 if mode == "high" else 0.1

    npvr_vals = npvr_da.sel(pipeline=pipeline).values
    if mode == "high":
        mask = npvr_vals > threshold
    else:
        mask = npvr_vals < threshold
    selected_indices = np.where(mask)[0]
    op = ">" if mode == "high" else "<"
    if len(selected_indices) == 0:
        print(f"No edges with NPVR {op} {threshold} for pipeline '{pipeline}'")
        return
    print(f"Pipeline '{pipeline}': {len(selected_indices):,} edges with NPVR {op} {threshold}")

    order = np.argsort(npvr_vals[selected_indices])
    if mode == "high":
        order = order[::-1]
    sorted_indices = selected_indices[order]
    step = max(1, len(sorted_indices) // n_examples)
    example_indices = sorted_indices[::step][:n_examples]

    p_idx = list(ds.pipeline.values).index(pipeline)
    fig, axes = plt.subplots(n_examples, 2, figsize=(14, 3 * n_examples))
    if n_examples == 1:
        axes = axes.reshape(1, -1)

    for row, edge_idx in enumerate(example_indices):
        slice_da = ds.functional_connectivity.isel(cell=edge_idx, pipeline=p_idx)
        data = slice_da.transpose("iteration", "subject").values  # (iter, subj)
        edge_npvr = npvr_vals[edge_idx]
        edge_name = ds.cell.values[edge_idx]

        # Left plot: heatmap (subjects x iterations)
        ax_heat = axes[row, 0]
        vmax = np.nanmax(np.abs(data))
        im = ax_heat.imshow(data.T, aspect='auto', cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        ax_heat.set_xlabel('Iteration')
        ax_heat.set_yticks(range(len(ds.subject)))
        ax_heat.set_yticklabels(ds.subject.values, fontsize=7)
        ax_heat.set_title(f'NPVR={edge_npvr:.2f}\n Connection between {edge_name}', fontsize=10)
        plt.colorbar(im, ax=ax_heat, label='FC')
        # Right plot: show the two sources of variability
        ax_var = axes[row, 1]
        within_std = slice_da.std(dim="iteration", ddof=1).values  # one per subject
        within_std = within_std[np.isfinite(within_std)]
        between_std = slice_da.std(dim="subject", ddof=1).values  # one per iteration
        between_std = between_std[np.isfinite(between_std)]

        ax_var.boxplot([within_std, between_std], labels=['Within-subj\n(across iter)', 'Between-subj\n(across subj)'])
        ax_var.set_ylabel('Standard deviation')
        mean_within = np.mean(within_std) if len(within_std) > 0 else np.nan
        mean_between = np.mean(between_std) if len(between_std) > 0 else np.nan
        ax_var.axhline(mean_within, color='C0', ls='--', alpha=0.7, label=f'mean within={mean_within:.3f}')
        ax_var.axhline(mean_between, color='C1', ls='--', alpha=0.7, label=f'mean between={mean_between:.3f}')
        ax_var.legend(fontsize=8)
        ax_var.set_title('Variability comparison', fontsize=10)

    if mode == "high":
        title = f"High NPVR edges: {pipeline}\nWithin-subject var > Between-subject var"
    else:
        title = f"Low NPVR edges: {pipeline}\nBetween-subject var > Within-subject var"
    fig.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    filepath = output_path / f"{mode}_npvr_examples_{pipeline}.png"
    fig.savefig(filepath, dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    print(f"Saved: {filepath}")


if __name__ == "__main__":
    ds = xr.open_dataset("data/ds_fm25_2.nc")
    subjects = ds.subject.values
    pipelines = ds.pipeline.values
    print("Dataset loaded. Computing NPVR for all edges and pipelines...")
    npvr_da = compute_npvr_all_edges(ds)
    plot_npvr_distributions(npvr_da, dataset_name="fmriprep_25")

    # Pick pipeline with highest mean NPVR to visualize all edges
    mean_per_pipe = {p: np.nanmean(npvr_da.sel(pipeline=p).values) for p in pipelines}
    worst_pipeline = max(mean_per_pipe, key=mean_per_pipe.get)
    print(f"\nVisualizing NPVR edges for worst pipeline: {worst_pipeline}")
    visualize_npvr_edges(ds, npvr_da, worst_pipeline, n_examples=4, mode="high")