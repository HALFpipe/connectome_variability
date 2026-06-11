"""
Compute pipeline variability statistics (IQR, STD, mean r, median r) from
xarray connectivity data using vectorised operations. Works for both ds_fm and oasis datasets. 
All four statistics are computed across the repetition dimension and saved as a
NetCDF file.

Examples:
    python compute_stats_xarray.py data/ds_fm25.nc --output-dir results
    python compute_stats_xarray.py ds_oasis.nc --output-dir results --use-dask --n-workers 8
"""

import argparse
import time
from pathlib import Path

import numpy as np
import xarray as xr

def _stats_path(output_dir, dataset_name):
    return Path(output_dir) / f"{dataset_name}_stats.nc"


def compute_stats(ds):
    """Compute variability IQR, STD, mean r, median r, and 1-ICC."""
    fc = ds["functional-connectivity"]

    print(f"Computing statistics over {dict(ds.sizes)} ...")
    t0 = time.perf_counter()

    quantiles = fc.quantile([0.25, 0.5, 0.75], dim="repetition")
    iqr = quantiles.sel(quantile=0.75, drop=True) - quantiles.sel(quantile=0.25, drop=True)
    median_r = quantiles.sel(quantile=0.5, drop=True)

    # 1 - ICC ≈ Var(repetitions) / Var(total), computed on Fisher z-transformed correlations
    fc_z = np.arctanh(fc.clip(-0.9999, 0.9999))
    # Var(repetitions): average within-subject variance across repetitions
    var_within = fc_z.var(dim="repetition", skipna=True).mean(dim="subject", skipna=True)
    # Var(total): variance of the full (subject × repetition) matrix per cell/pipeline
    var_total = fc_z.var(dim=("subject", "repetition"), skipna=True)
    one_minus_icc = var_within / var_total

    stats = xr.Dataset({
        "iqr": iqr,
        "std": fc.std(dim="repetition", skipna=True),
        "mean_r": fc.mean(dim="repetition", skipna=True),
        "median_r": median_r,
        "one_minus_icc": one_minus_icc,
    })

    # Force computation if backed by Dask
    if hasattr(stats, "compute"):
        stats = stats.compute()
    elapsed = time.perf_counter() - t0
    print(f"Computation complete in {elapsed:.1f}s.")

    return stats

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

    print(f"Loading dataset from {input_path}")

    if args.use_dask:
        from dask.distributed import Client, LocalCluster

        cluster = LocalCluster(
            n_workers=args.n_workers,
            threads_per_worker=2,
            processes=True,
            memory_limit="14GiB",
            dashboard_address="localhost:0",
        )
        client = Client(cluster)
        print(f"Dask cluster: {args.n_workers} workers, dashboard: {client.dashboard_link}")

        ds = xr.open_dataset(
            input_path,
            chunks={"repetition": -1, "subject": "auto", "pipeline": "auto", "cell": "auto"},
        )
    else:
        ds = xr.open_dataset(input_path)

    subjects = ds.subject.values
    pipelines = ds.pipeline.values
    print(f"Found {len(subjects)} subjects and {len(pipelines)} pipelines")

    stats_ds = compute_stats(ds)

    output_path = save_stats(stats_ds, args.output_dir, dataset_name)

    # --- Sanity checks ---
    expected_vars = {"iqr", "std", "mean_r", "median_r", "one_minus_icc"}
    actual_vars = set(stats_ds.data_vars)
    assert expected_vars == actual_vars, (
        f"Expected variables {expected_vars}, got {actual_vars}"
    )

    assert "subject" in stats_ds.dims, "Missing 'subject' dimension"
    assert "pipeline" in stats_ds.dims, "Missing 'pipeline' dimension"
    assert "cell" in stats_ds.dims, "Missing 'cell' dimension"
    assert "repetition" not in stats_ds.dims, (
        "'repetition' dim should have been reduced"
    )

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
