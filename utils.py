import numpy as np
import re
import xarray as xr


def load_fm25(filepath="ds_fm25.nc"):
    ds_fm25 = xr.open_dataset(filepath)
    
    # Change old pipeline names to preferred naming from Ilya
    name_map_fm25 = {
        "noConfounds": "noDenoising",
        "icaAromaACompCorCSF": "icaAroma+ACompCorCSF",
        "icaAromaACompCorCSFWM": "icaAroma+ACompCorCSFWM",
        "icaAromaMotionParameters": "icaAroma+mp(6)",
        "icaAromaSimple": "icaAroma+mp(24)",
        "icaAromaGSR": "icaAroma+GSR",
        "icaAromaSimpleGSR": "icaAroma+mp(24)+GSR",
        "motionParameters": "mp(6)",
        "simple": "mp(24)",
        "simpleGSR": "mp(24)+GSR",
        "simpleScrubbing": "mp(24)+Scrubbing",
        "simpleScrubbingGSR": "mp(24)+Scrubbing+GSR",
    }
    
    ds_fm25 = ds_fm25.assign_coords(
        pipeline=[name_map_fm25.get(p, p) for p in ds_fm25.pipeline.values]
    )
    
    # We have our own preference in terms of sorting 
    desired_order_fm25 = [
        'noDenoising', 'GSR', 'aCompCorCSF', 'aCompCorCSFWM',
        'mp(6)', 'mp(24)', 'mp(24)+GSR', 'mp(24)+Scrubbing', 'mp(24)+Scrubbing+GSR',
        'icaAroma', 'icaAroma+ACompCorCSF', 'icaAroma+ACompCorCSFWM', 'icaAroma+GSR',
        'icaAroma+mp(6)', 'icaAroma+mp(24)', 'icaAroma+mp(24)+GSR'
    ]
    
    ordered_pipelines = [p for p in desired_order_fm25 if p in ds_fm25.pipeline.values]
    ds_fm25 = ds_fm25.sel(pipeline=ordered_pipelines)
    
    return ds_fm25


def load_fm20(filepath="ds_fm20.nc"):
    ds_fm20 = xr.open_dataset(filepath)
    
    # Change old pipeline names to preferred naming from Ilya
    name_map_fm20 = {
        "icaAromaACompCor": "icaAroma+ACompCor",
        "icaAromaMotionParameters": "icaAroma+mp(6)",
        "icaAromaSimple": "icaAroma+mp(24)",
        "icaAromaGSR": "icaAroma+GSR",
        "icaAromaSimpleGSR": "icaAroma+mp(24)+GSR",
        "motionParameters": "mp(6)",
        "simple": "mp(24)",
        "simpleGSR": "mp(24)+GSR",
        "noConfounds": "noDenoising",
        "simpleScrubbing": "mp(24)+Scrubbing",
        "simpleScrubbingGSR": "mp(24)+Scrubbing+GSR",
    }

    
    ds_fm20 = ds_fm20.assign_coords(
        pipeline=[name_map_fm20.get(p, p) for p in ds_fm20.pipeline.values]
    )
    
    # We have our own preference in terms of sorting 
    desired_order_fm24orfm20 = [
        'noDenoising', 'GSR', 'aCompCor',
        'mp(6)', 'mp(24)', 'mp(24)+GSR', 'mp(24)+Scrubbing', 'mp(24)+Scrubbing+GSR',
        'icaAroma', 'icaAroma+ACompCor', 'icaAroma+GSR',
        'icaAroma+mp(6)', 'icaAroma+mp(24)', 'icaAroma+mp(24)+GSR'
    ]
    
    ordered_pipelines = [p for p in desired_order_fm24orfm20 if p in ds_fm20.pipeline.values]
    ds_fm20 = ds_fm20.sel(pipeline=ordered_pipelines)
    
    return ds_fm20



def calculate_iqr_values(pipeline_index: int, subject_index: int, ds: xr.Dataset):
    """Calculate IQR values for all cells for a given pipeline/subject."""
    data_subset = ds.functional_connectivity.isel(pipeline=pipeline_index, subject=subject_index)
    q1 = np.nanpercentile(data_subset.values, 25, axis=data_subset.dims.index("iteration"))
    q3 = np.nanpercentile(data_subset.values, 75, axis=data_subset.dims.index("iteration"))
    return q3 - q1  # shape: (n_cells,)


def calculate_std_values(pipeline_index: int, subject_index: int, ds: xr.Dataset):
    """Calculate standard deviation values for all cells for a given pipeline/subject."""
    data_subset = ds.functional_connectivity.isel(pipeline=pipeline_index, subject=subject_index)
    return np.nanstd(data_subset.values, axis=data_subset.dims.index("iteration"))  # shape: (n_cells,)


def slugify(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s)).strip("_").lower()



def make_variability_array(pipeline_index: int, subject_index: int, ds: xr.Dataset, metric: str = "iqr"):
    """
    Create k x k array from variability values (IQR or standard deviation).
    """
    k = 400 # ? not good for combined
    metric = metric.lower()

    if metric == "iqr":
        values = calculate_iqr_values(pipeline_index, subject_index, ds)
    elif metric == "std":
        values = calculate_std_values(pipeline_index, subject_index, ds)
    else:
        raise ValueError(f"Unsupported metric '{metric}'. Must be 'iqr' or 'std'.")

    arr = np.full((k, k), np.nan)
    tril = np.tril_indices(k, -1)
    arr[tril] = values

    return arr

def compute_variability_values(pipeline_index: int, subject_index: int, ds: xr.Dataset, metric: str = "iqr"):
    """
    Compute per-edge variability values directly, without constructing a matrix.

    This is more efficient than make_variability_array when you only need the
    1D vector of edge-level statistics (e.g., for computing averages or building
    DataFrames). The dataset already stores edges as the lower triangle, so
    reconstructing the 400x400 matrix and extracting the triangle again is
    unnecessary overhead.

    Returns
    -------
    np.ndarray
        1D array of variability values (one per edge/cell).
    """
    metric = metric.lower()
    if metric == "iqr":
        return calculate_iqr_values(pipeline_index, subject_index, ds)
    elif metric == "std":
        return calculate_std_values(pipeline_index, subject_index, ds)
    else:
        raise ValueError(f"Unsupported metric '{metric}'. Must be 'iqr' or 'std'.")


def average_iqr_for_pipeline(pipeline_index: int, subject_index: int, ds: xr.Dataset) -> float:
    """Mean of lower-triangle IQR values for a pipeline/subject."""
    mat = make_iqr_array(pipeline_index, subject_index, ds, symmetric=False)
    lt = np.tril_indices_from(mat, k=-1)
    vals = mat[lt]
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.nanmean(vals))