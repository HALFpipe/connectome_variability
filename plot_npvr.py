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


def compute_npvr_all_edges(ds, min_subject_frac=0.5, min_iter_frac=0.5):
    """
    Compute NPVR for every (edge, pipeline) combination.nvpr = 𝜎 num / 𝜎 pop
    Within-subject variability, sigma_num (Eq. 1).
    For each subject, compute variance across iterations (ddof=1) {use k-1 for unbiased estimate},
    then average across subjects and take the square root (to get 𝜎 instread of 𝜎2).
    Within-iteration variability, sigma_pop (Eq. 2).
    For each iteration, compute variance across subjects (ddof=1),
    then average across iterations and take the square root.
    # TODO: change to min_iter_frac=1? and min_subject_frac=1?
    """

    # Extract numpy array: shape (cell, iteration, pipeline, subject)
    data = ds.functional_connectivity.values
    n_edges, n_iter, n_pipe, n_subj = data.shape
    print(f"Computing NPVR for {n_edges:,} edges x {n_pipe} pipelines (vectorized)...")

    # sigma_within: var across iterations (axis=1), mean across subjects, sqrt
    var_within = np.nanvar(data, axis=1, ddof=1)  # (cell, pipeline, subject)
    sigma_within = np.sqrt(np.nanmean(var_within, axis=2))  # (cell, pipeline)
    # sigma_pop: var across subjects (axis=3), mean across iterations, sqrt to get 𝜎
    var_pop = np.nanvar(data, axis=3, ddof=1)  # (cell, iteration, pipeline)
    sigma_pop = np.sqrt(np.nanmean(var_pop, axis=1))  # (cell, pipeline)

    result = sigma_within / sigma_pop

    # Strict filtering: require sufficient data coverage
    # Count valid iterations per subject: shape (cell, pipeline, subject)
    valid_iter_count = np.sum(~np.isnan(data), axis=1)
    min_iters_needed = int(n_iter * min_iter_frac)
    # A subject is "valid" only if they have at least min_iter_frac of iterations
    subject_has_enough_data = valid_iter_count >= min_iters_needed  # (cell, pipeline, subject)
    n_valid_subjects = np.sum(subject_has_enough_data, axis=2)  # (cell, pipeline)
    min_subjects_needed = int(n_subj * min_subject_frac)
    result[n_valid_subjects < min_subjects_needed] = np.nan

    n_valid = np.sum(np.isfinite(result))
    print(f"  {n_valid:,}/{result.size:,} valid NPVR values")
    print(f"  (required: {min_subjects_needed}+ subjects with {min_iters_needed}+ iterations each)")

    return xr.DataArray(
        result,
        dims=("cell", "pipeline"),
        coords={"cell": ds.cell, "pipeline": ds.pipeline},
    )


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

    g = sns.FacetGrid(df, row="pipeline", row_order=sorted_pipelines, height=0.6,
        aspect=18, despine=False, sharex=True,sharey=False)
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
    g.figure.suptitle(f"{dataset_name} -- NPVR Distribution across edges",fontsize=20, fontweight="bold")

    filepath = output_path / f"{dataset_name}_npvr_distribution.png"
    g.figure.savefig(filepath, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(g.figure)
    print(f"Saved: {filepath}")





if __name__ == "__main__":
    ds = xr.open_dataset("final_data/ds_fm25_2.nc")
    subjects = ds.subject.values
    pipelines = ds.pipeline.values
    print("Dataset loaded. Computing NPVR for all edges and pipelines...")
    npvr_da = compute_npvr_all_edges(ds)
    plot_npvr_distributions(npvr_da, dataset_name="fmriprep_25")