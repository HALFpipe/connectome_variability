import numpy as np
import xarray as xr
import scipy.stats
import argparse
import os
from concurrent.futures import ProcessPoolExecutor
import multiprocessing

def process_subject_pipeline(args):
    """
    Helper function to process one subject/pipeline combination in parallel
    """
    cell_range, subject_idx, pipeline_idx, permuted_ds, num_cells = args
    
    fm20_indices = np.where(permuted_ds.iteration.values == "fm20")[0]
    fm24_indices = np.where(permuted_ds.iteration.values == "fm24")[0]
    
    results = np.zeros((len(cell_range), 1))
    
    for i, cell_idx in enumerate(cell_range):
        fc_slice = permuted_ds.functional_connectivity.isel(cell=cell_idx, pipeline=pipeline_idx, subject=subject_idx)
        group_fm20 = fc_slice.isel(iteration=fm20_indices).values
        group_fm24 = fc_slice.isel(iteration=fm24_indices).values
        results[i, 0] = scipy.stats.wasserstein_distance(group_fm20, group_fm24)
    
    return cell_range, subject_idx, pipeline_idx, results

def permute_and_compute_wasserstein(ds: xr.Dataset) -> xr.Dataset:
    subjects = ds.subject.values
    pipelines = ds.pipeline.values
    num_cells = ds.sizes["cell"]

    # Permute labels
    permuted_ds = ds.copy(deep=True)  # Deep copy to avoid modifying the original dataset
    shuffled_labels = permuted_ds.iteration.values.copy()  # Copy original labels
    np.random.shuffle(shuffled_labels) #shuffle in place
    permuted_ds = permuted_ds.assign_coords(iteration=shuffled_labels)  #replace with shuffled labels

    wasserstein_array = np.zeros((num_cells, len(pipelines), len(subjects)))    
    
    # PARALLELIZE computation using available CPUs
    num_workers = multiprocessing.cpu_count()
    print(f"Using {num_workers} CPU cores for parallel processing")
    
    tasks = []
    for subject_idx, subject in enumerate(subjects):
        for pipeline_idx, pipeline in enumerate(pipelines):
            chunk_size = max(1, num_cells // num_workers)       # Split cells into chunks for parallel processing
            for i in range(0, num_cells, chunk_size):
                cell_range = list(range(i, min(i + chunk_size, num_cells)))
                tasks.append((cell_range, subject_idx, pipeline_idx, permuted_ds, num_cells))
    
    with ProcessPoolExecutor(max_workers=num_workers) as executor:
        results = list(executor.map(process_subject_pipeline, tasks))
    
    for cell_range, subject_idx, pipeline_idx, cell_results in results:
        for i, cell_idx in enumerate(cell_range):
            wasserstein_array[cell_idx, pipeline_idx, subject_idx] = cell_results[i, 0]
            
    wasserstein_ds = xr.Dataset(
        {"wasserstein_distance": (["cell", "pipeline", "subject"], wasserstein_array)},
        coords=dict(
            cell=permuted_ds.cell.values,
            pipeline=pipelines,
            subject=subjects
        ),
    )

    return wasserstein_ds

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--job_id", type=int, required=True, help="SLURM job ID")
    parser.add_argument("--task_id", type=int, required=True, help="SLURM array task ID")
    parser.add_argument("--input_file", type=str, required=True, help="Path to the input NetCDF dataset")
    parser.add_argument("--output_dir", type=str, required=True, help="Directory to save output files")
    args = parser.parse_args()
    job_id = args.job_id
    task_id = args.task_id
    input_file = args.input_file
    output_dir = args.output_dir

    ds_combined = xr.open_dataset(input_file)
    wasserstein_ds = permute_and_compute_wasserstein(ds_combined)

    os.makedirs(output_dir, exist_ok=True)

    output_file = os.path.join(output_dir, f"permutation_{job_id}_{task_id}.nc")
    wasserstein_ds.to_netcdf(output_file, engine="netcdf4")

    print(f"Saved permutation results to {output_file}")