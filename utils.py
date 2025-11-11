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
    data_subset = ds.functional_connectivity[:, :, pipeline_index, subject_index]
    q1 = np.nanpercentile(data_subset, 25, axis=1)
    q3 = np.nanpercentile(data_subset, 75, axis=1)
    return q3 - q1  # shape: (k*(k-1)/2,)


def slugify(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(s)).strip("_").lower()



def make_iqr_array(pipeline_index: int, subject_index: int, ds: xr.Dataset, symmetric: bool = False):
    k=400
    iqr_values = calculate_iqr_values(pipeline_index, subject_index, ds)
    arr = np.full((k, k), np.nan)
    tril = np.tril_indices(k, -1)
    arr[tril] = iqr_values
    if symmetric:
        arr = arr + arr.T  # mirror to upper triangle; diagonal stays NaN
    return arr

def average_iqr_for_pipeline(pipeline_index: int, subject_index: int, ds: xr.Dataset) -> float:
    """Mean of lower-triangle IQR values for a pipeline/subject."""
    mat = make_iqr_array(pipeline_index, subject_index, ds, symmetric=False)
    lt = np.tril_indices_from(mat, k=-1)
    vals = mat[lt]
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.nanmean(vals))