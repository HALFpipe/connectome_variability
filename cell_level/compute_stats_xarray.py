"""
Compute pipeline variability statistics (IQR, robust IQR, STD, robust STD, mean
r, median r, 1-ICC) from xarray connectivity data using vectorised operations.
Works for both ds_fm and oasis datasets. Every statistic is computed across the
repetition dimension and saved as a NetCDF file.

Examples:
    python compute_stats_xarray.py data/ds_fm25.nc --output-dir results
    python compute_stats_xarray.py oasis.nc --output-dir results --use-dask --n-workers 8
    python compute_stats_xarray.py ds000030.nc --subjects ds000030_subjects.txt
    python compute_stats_xarray.py oasis.nc --exclusions exclusions-oasis.tsv \
        --output-dir results_qc
"""

import argparse
import os
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import xarray as xr

from utils import (
    IQR_PER_SIGMA,
    MAD_PER_SIGMA,
    REPETITION_DIMS,
    connectivity_array,
    exclude_repetitions,
    read_exclusions,
    read_subject_list,
    select_subjects,
)
THREADS_PER_WORKER = 2


def chunks_for(ds):
    """Dask chunks that keep the repetition dim whole, whatever it is called.

    The other dims stay "auto", which sizes each dask chunk as a whole multiple
    of the chunks stored on disk. Holding "subject" whole as well leaves too
    little room along "cell", so the dask chunks split the stored ones there
    (xarray warns: "The specified chunks separate the stored chunks") and every
    zlib-compressed chunk of oasis.nc is decompressed four times instead of once.
    """
    _, rep = connectivity_array(ds)
    return {rep: -1, "subject": "auto", "pipeline": "auto", "cell": "auto"}


def _stats_path(output_dir, dataset_name):
    return Path(output_dir) / f"{dataset_name}_stats.nc"


def worker_memory_limit(n_workers, headroom=0.8):
    granted_mib = os.environ.get("SLURM_MEM_PER_NODE")
    if granted_mib is None:
        # Off the cluster there is no allocation to divide up; distributed's own
        # figure already honours a cgroup limit if one is in force.
        from distributed.system import MEMORY_LIMIT

        granted = MEMORY_LIMIT
    else:
        granted = int(granted_mib) * 2**20
    return int(granted * headroom / n_workers)


@contextmanager
def dask_cluster(n_workers):
    """Local Dask cluster, closed explicitly so workers do not linger at exit."""
    from dask.distributed import Client, LocalCluster

    cluster = LocalCluster(
        n_workers=n_workers,
        threads_per_worker=THREADS_PER_WORKER,
        processes=True,
        memory_limit=worker_memory_limit(n_workers),
        # Node-local scratch: a spilling worker that writes to /scratch-shared
        # is slow enough to miss its heartbeats and be killed for it.
        local_directory=os.environ.get("TMPDIR"),
        dashboard_address="localhost:0",
    )
    client = Client(cluster)
    print(
        f"Dask cluster: {n_workers} workers x {THREADS_PER_WORKER} threads, "
        f"{worker_memory_limit(n_workers) / 2**30:.1f}GiB each, "
        f"dashboard: {client.dashboard_link}"
    )
    try:
        yield client
    finally:
        client.close(timeout=60)
        cluster.close(timeout=60)


def compute_stats(ds):
    """Compute variability IQR, robust IQR, STD, robust STD, mean r, median r, and 1-ICC."""
    # Resolved rather than hard-coded so the small four-subject files, which
    # spell these "functional_connectivity" and "iteration", go through exactly
    # the same code path as the large ones.
    fc, rep = connectivity_array(ds)

    print(f"Computing statistics over {dict(ds.sizes)} (repetition dim: {rep!r}) ...")
    t0 = time.perf_counter()

    quantiles = fc.quantile([0.25, 0.5, 0.75], dim=rep)
    iqr = quantiles.sel(quantile=0.75, drop=True) - quantiles.sel(quantile=0.25, drop=True)
    median_r = quantiles.sel(quantile=0.5, drop=True)

    # Median absolute deviation from that median
    mad = abs(fc - median_r).quantile(0.5, dim=rep).drop_vars("quantile")

    # 1 - ICC ≈ Var(repetitions) / Var(total), computed on Fisher z-transformed correlations
    fc_z = np.arctanh(fc.clip(-0.9999, 0.9999))
    # Var(repetitions): average within-subject variance across repetitions
    var_within = fc_z.var(dim=rep, skipna=True).mean(dim="subject", skipna=True)
    # Var(total): variance of the full (subject × repetition) matrix per cell/pipeline
    var_total = fc_z.var(dim=("subject", rep), skipna=True)
    # Cells without total variance (constant or all-NaN correlations) give 0/0, which
    # NumPy reports as "invalid value encountered in divide". Masking the denominator
    # makes those cells NaN by construction instead.
    one_minus_icc = var_within / var_total.where(var_total > 0)

    stats = xr.Dataset({
        "iqr": iqr,
        # The IQR on the scale of a standard deviation: equal to the STD for
        # normally distributed repetitions, and unmoved by a few outlying ones.
        "robust_iqr": iqr / IQR_PER_SIGMA,
        "std":fc.std(dim=rep, skipna=True),
        # The MAD on the same scale (1.4826 x MAD): the usual robust estimate
        # of the STD, and less swayed by outliers still than the robust IQR.
        "robust_std": mad / MAD_PER_SIGMA,
        "mean_r": fc.mean(dim=rep, skipna=True),
        "median_r": median_r,
        "one_minus_icc": one_minus_icc,
    })

    # Force computation if backed by Dask
    if hasattr(stats, "compute"):
        stats = stats.compute()
    elapsed = time.perf_counter() - t0
    print(f"Computation complete in {elapsed:.1f}s.")

    return stats

def report_exclusions(exclusions, ds, path):
    """Say how many repetitions were left out, and whom it leaves with none.

    A subject left with no repetitions gets NaN statistics, which every later
    step skips: it drops out of the analysis without anything else saying so.
    """
    fc, rep = connectivity_array(ds)
    n_repetitions = fc.sizes[rep]
    n_excluded = sum(len(set(positions)) for positions in exclusions.values())
    print(f"Excluding {n_excluded} repetitions of {len(exclusions)} subjects "
          f"listed in {path}")
    emptied = [subject for subject, positions in exclusions.items()
               if len(set(positions)) == n_repetitions]
    if emptied:
        print(f"  every repetition of {emptied} is excluded, so they drop out")


def save_stats(stats_ds, output_dir, dataset_name):
    """Save statistics Dataset to NetCDF."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    path = _stats_path(output_dir, dataset_name)
    stats_ds.to_netcdf(path)
    print(f"Saved statistics: {path}  {dict(stats_ds.sizes)}")
    return path


def load_stats(output_dir, dataset_name):
    """Load statistics Dataset from NetCDF."""
    path = _stats_path(output_dir, dataset_name)
    if not path.exists():
        raise FileNotFoundError(f"Statistics file not found: {path}")
    stats_ds = xr.open_dataset(path)
    print(f"Loaded statistics: {path}  {dict(stats_ds.sizes)}")
    return stats_ds


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compute pipeline variability statistics and save to NetCDF.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("input", type=Path, help="Input NetCDF (.nc) file")
    parser.add_argument("--output-dir", type=Path, default=Path("results"),
                        help="Directory for output NetCDF (default: results)")
    parser.add_argument("--dataset-name", type=str, default=None,
                        help="Name prefix for output file (default: input stem)")
    parser.add_argument("--subjects", type=Path, default=None,
                        help="Text file of subject IDs, one per line, to restrict the "
                             "statistics to (default: every subject in the input)")
    parser.add_argument("--exclusions", type=Path, default=None,
                        help="TSV of (subject, repetition) pairs to leave out of "
                             "the statistics, repetitions counted from 1 "
                             "(default: every repetition)")
    parser.add_argument("--use-dask", action="store_true",
                        help="Use Dask for out-of-core computation (for large datasets)")
    parser.add_argument("--n-workers", type=int, default=4,
                        help="Number of Dask workers (default: 4, only with --use-dask)")
    return parser.parse_args()


def main():
    args = parse_args()

    input_path = args.input
    if not input_path.exists():
        raise FileNotFoundError(f"Input file does not exist: {input_path}")

    dataset_name = args.dataset_name or input_path.stem

    # Read before the cluster starts, so a missing or misspelt list fails now
    # rather than after eight workers have come up.
    wanted_subjects = read_subject_list(args.subjects) if args.subjects else None
    exclusions = read_exclusions(args.exclusions) if args.exclusions else None

    print(f"Loading dataset from {input_path}")

    with dask_cluster(args.n_workers) if args.use_dask else nullcontext():
        ds = xr.open_dataset(input_path)
        if args.use_dask:
            # Reopened once the dim names are known, so the repetition dim is
            # never split across chunks regardless of how it is spelled.
            chunks = chunks_for(ds)
            ds.close()
            ds = xr.open_dataset(input_path, chunks=chunks)

        # Before the subjects are selected, so a subject the list names but
        # the file lacks is caught even when the subject list leaves it out.
        if exclusions is not None:
            ds = exclude_repetitions(ds, exclusions)
            report_exclusions(exclusions, ds, args.exclusions)

        if wanted_subjects is not None:
            ds = select_subjects(ds, wanted_subjects)
            print(f"Restricted to {len(wanted_subjects)} subjects from {args.subjects}")

        subjects = ds.subject.values
        pipelines = ds.pipeline.values
        print(f"Found {len(subjects)} subjects and {len(pipelines)} pipelines")

        stats_ds = compute_stats(ds)
        ds.close()

    # The cluster is down here; everything below runs on in-memory arrays.
    # Recorded in the file, so statistics with and without exclusions can be
    # told apart wherever they end up.
    stats_ds.attrs["exclusions"] = args.exclusions.name if args.exclusions else "none"
    output_path = save_stats(stats_ds, args.output_dir, dataset_name)

    # --- Sanity checks ---
    expected_vars = {
        "iqr", "robust_iqr", "std", "robust_std", "mean_r", "median_r", "one_minus_icc",
    }
    actual_vars = set(stats_ds.data_vars)
    assert expected_vars == actual_vars, (
        f"Expected variables {expected_vars}, got {actual_vars}"
    )

    assert "subject" in stats_ds.dims, "Missing 'subject' dimension"
    assert "pipeline" in stats_ds.dims, "Missing 'pipeline' dimension"
    assert "cell" in stats_ds.dims, "Missing 'cell' dimension"
    for dim in REPETITION_DIMS:
        assert dim not in stats_ds.dims, f"'{dim}' dim should have been reduced"

    assert stats_ds.sizes["subject"] == len(subjects), "Subject count mismatch"
    assert stats_ds.sizes["pipeline"] == len(pipelines), "Pipeline count mismatch"

    # Check no all-NaN variables
    for var in expected_vars:
        assert not stats_ds[var].isnull().all(), f"Variable '{var}' is entirely NaN"

    # Round-trip: reload and verify shapes match
    reloaded = xr.open_dataset(output_path)
    assert dict(reloaded.sizes) == dict(stats_ds.sizes), (
        f"Round-trip size mismatch: {dict(reloaded.sizes)} vs {dict(stats_ds.sizes)}"
    )
    reloaded.close()

    print("All checks passed.")
    print("Done.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
