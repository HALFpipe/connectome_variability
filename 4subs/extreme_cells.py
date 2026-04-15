# TODO: script wont be necessary once we have xarray with computed iqrs. in that case we can do this with 
# a couple of lines in the quick_lookup 

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import xarray as xr
from pathlib import Path
import re
from utils import load_fm25, calculate_iqr_values, slugify

ds_fm25 = load_fm25("data/ds_fm25.nc")
k = 400
pipelines = ds_fm25.pipeline.values
subjects = ds_fm25.subject.values

OUTPUT_DIR = Path("plots_iqr")
OUTPUT_DIR.mkdir(exist_ok=True, parents=True)

def find_extreme_iqr_cells(pipeline_index=0, subject_index=0, n_samples=6000):
    """
    Find cells with very high and very low IQR values for a given pipeline/subject.
    """
    # Calculate IQR for all cells
    iqr_values = calculate_iqr_values(pipeline_index, subject_index, ds_fm25)
    sorted_indices = np.argsort(iqr_values)     # Get indices sorted by IQR (ascending)
    valid_indices = sorted_indices[~np.isnan(iqr_values[sorted_indices])] # Remove any NaN values
    
    # Filter candidates by checking actual data length for each cell
    #todo: why do some cells few data points?
    def has_enough_data(cell_idx):
        cell_data = ds_fm25.functional_connectivity.isel(cell=cell_idx, pipeline=pipeline_index, subject=subject_index).values
        non_nan_count = np.sum(~np.isnan(cell_data))
        return non_nan_count >= 90  # Require at least 50 data points
    
    # Pick from the extremes but filter for sufficient data
    low_candidates = [idx for idx in valid_indices[:n_samples] if has_enough_data(idx)]
    high_candidates = [idx for idx in valid_indices[-n_samples:] if has_enough_data(idx)]
    
    print(f"Found {len(low_candidates)} low IQR candidates and {len(high_candidates)} high IQR candidates with sufficient data")
    
    if len(low_candidates) == 0:
        raise ValueError("No low IQR cells found with sufficient data points")
    if len(high_candidates) == 0:
        raise ValueError("No high IQR cells found with sufficient data points")

    #sample one from each extreme
    rng = np.random.default_rng(42) 
    low_iqr_cell = rng.choice(low_candidates)
    high_iqr_cell = rng.choice(high_candidates)
    
    low_cell_raw_data = ds_fm25.functional_connectivity.isel(cell=low_iqr_cell, pipeline=pipeline_index, subject=subject_index).values
    high_cell_raw_data = ds_fm25.functional_connectivity.isel(cell=high_iqr_cell, pipeline=pipeline_index, subject=subject_index).values
    low_data_count = np.sum(~np.isnan(low_cell_raw_data))
    high_data_count = np.sum(~np.isnan(high_cell_raw_data))
    low_clean_data = low_cell_raw_data[~np.isnan(low_cell_raw_data)]
    high_clean_data = high_cell_raw_data[~np.isnan(high_cell_raw_data)]
    
    print(f"  Low IQR cell {low_iqr_cell}: {low_data_count} data points, IQR = {iqr_values[low_iqr_cell]:.4f}")
    print(f"    Range: [{np.min(low_clean_data):.4f}, {np.max(low_clean_data):.4f}]")
    print(f"  High IQR cell {high_iqr_cell}: {high_data_count} data points, IQR = {iqr_values[high_iqr_cell]:.4f}")
    print(f"    Range: [{np.min(high_clean_data):.4f}, {np.max(high_clean_data):.4f}]")
    

    return {
        'low_iqr_cell': low_iqr_cell,
        'high_iqr_cell': high_iqr_cell,
        'low_iqr_value': iqr_values[low_iqr_cell],
        'high_iqr_value': iqr_values[high_iqr_cell],
        'pipeline': pipelines[pipeline_index],
        'subject': subjects[subject_index]
    }

def plot_extreme_iqr_distributions(pipeline_index=0, subject_index=0, figsize=(15, 6)):
    """
    Plot functional connectivity distributions for cells with very high and very low IQR.
    """
    extreme_info = find_extreme_iqr_cells(pipeline_index, subject_index)
    
    low_cell_data = ds_fm25.functional_connectivity.isel(cell=extreme_info['low_iqr_cell'], pipeline=pipeline_index, subject=subject_index).values
    high_cell_data = ds_fm25.functional_connectivity.isel(cell=extreme_info['high_iqr_cell'], pipeline=pipeline_index, subject=subject_index).values
    
    low_cell_data = low_cell_data[~np.isnan(low_cell_data)] #Remove NaNs
    high_cell_data = high_cell_data[~np.isnan(high_cell_data)]
    low_range_diff = np.max(low_cell_data) - np.min(low_cell_data)
    high_range_diff = np.max(high_cell_data) - np.min(high_cell_data)
    
    all_data = np.concatenate([low_cell_data, high_cell_data])
    x_min, x_max = np.percentile(all_data, [1, 99]) 
    x_range = x_max - x_min
    # Add 10% padding around histogram (otherwise it looks a bit weird)
    x_min -= 0.1 * x_range  
    x_max += 0.1 * x_range 
    
    n_bins = 20
    print(f"Using {n_bins} bins for histograms")
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize, sharey=False)
    
    sns.histplot(low_cell_data, kde=False, stat="count", alpha=0.7, color="green", ax=ax1, bins=n_bins, 
                 label=f'Range: [{np.min(low_cell_data):.3f}, {np.max(low_cell_data):.3f}] (Δ={low_range_diff:.3f})')
    ax1.set_xlim(x_min, x_max)
    ax1.set_title(f'Low variability cell (IQR = {extreme_info["low_iqr_value"]:.4f})', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Pearson r')
    ax1.set_ylabel('Count')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    sns.histplot(high_cell_data, kde=False, stat="count", alpha=0.7, color="red", ax=ax2, bins=n_bins,
                 label=f'Range: [{np.min(high_cell_data):.3f}, {np.max(high_cell_data):.3f}] (Δ={high_range_diff:.3f})')
    ax2.set_xlim(x_min, x_max)
    ax2.set_title(f'High variability cell (IQR = {extreme_info["high_iqr_value"]:.4f})', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Pearson r')
    ax2.set_ylabel('Count')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    fig.suptitle(f'FC distributions: {extreme_info["pipeline"]} - {extreme_info["subject"]}', fontsize=16, fontweight='bold')
    
    plt.tight_layout()
    plt.subplots_adjust(top=0.85)  #  room for the title
    
    output_path = OUTPUT_DIR / f"extreme_iqr_comparison_{slugify(extreme_info['pipeline'])}_{slugify(extreme_info['subject'])}.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
    print(f"Saved extreme IQR comparison: {output_path}")
    
    plt.show()
    
    low_range_diff = np.max(low_cell_data) - np.min(low_cell_data)
    high_range_diff = np.max(high_cell_data) - np.min(high_cell_data)

    print(f"\n Summary Statistics:")
    print(f"Pipeline: {extreme_info['pipeline']}")
    print(f"Subject: {extreme_info['subject']}")
    print(f"\nLow IQR Cell (Index {extreme_info['low_iqr_cell']}):")
    print(f"  IQR: {extreme_info['low_iqr_value']:.4f}")
    print(f"  Mean: {np.mean(low_cell_data):.4f}")
    print(f"  Std: {np.std(low_cell_data):.4f}")
    print(f"  Range: [{np.min(low_cell_data):.4f}, {np.max(low_cell_data):.4f}]")
    print(f"\nHigh IQR Cell (Index {extreme_info['high_iqr_cell']}):")
    print(f"  IQR: {extreme_info['high_iqr_value']:.4f}")
    print(f"  Mean: {np.mean(high_cell_data):.4f}")
    print(f"  Std: {np.std(high_cell_data):.4f}")
    print(f"  Range: [{np.min(high_cell_data):.4f}, {np.max(high_cell_data):.4f}]")
    
    return extreme_info

if __name__ == "__main__":
    extreme_info = plot_extreme_iqr_distributions(pipeline_index=11, subject_index=3)
    
