import xarray as xr
import glob
import os
import numpy as np


def combine_permutation_results(permutation_dir, output_file):
    """Combine all permutation results into a single dataset"""
    files = sorted(glob.glob(os.path.join(permutation_dir, "permutation_*.nc")))

    if not files:
        raise ValueError(f"No permutation files found in {permutation_dir}")

    print(f"Found {len(files)} permutation files")

    ds_first = xr.open_dataset(files[0])  # Load first file to get dimensions

    # initialize to hold all permutation results
    perm_values = np.zeros(
        (len(files), len(ds_first.cell), len(ds_first.pipeline), len(ds_first.subject))
    )
    for i, f in enumerate(files):
        ds = xr.open_dataset(f)
        perm_values[i, :, :, :] = ds.wasserstein_distance.values
        ds.close()

    permutations_combined = xr.Dataset(
        {
            "permuted_wasserstein": (
                ["permutation", "cell", "pipeline", "subject"],
                perm_values,
            )
        },
        coords=dict(
            permutation=np.arange(len(files)),
            cell=ds_first.cell.values,
            pipeline=ds_first.pipeline.values,
            subject=ds_first.subject.values,
        ),
    )

<<<<<<< HEAD
=======
    ## include the original wassertain distances into this dataset. Label the first one
    #  as the original. 
    
>>>>>>> fe34163 (Add OHBM files and plot_brain.py)
    permutations_combined.to_netcdf(output_file)
    print(f"Combined permutation results saved to {output_file}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--permutation_dir", required=True, help="Directory with permutation results"
    )
    parser.add_argument("--output_file", required=True, help="Output combined file")
    args = parser.parse_args()

    combine_permutation_results(args.permutation_dir, args.output_file)
