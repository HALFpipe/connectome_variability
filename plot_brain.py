import pickle
from itertools import chain
import numpy as np
import nibabel as nib
from nilearn import datasets
from nilearn.plotting import plot_stat_map
from utils import create_xarray


atlas = datasets.fetch_atlas_schaefer_2018(
    n_rois=400, yeo_networks=7, resolution_mm=1
)

atlas_image = nib.nifti1.load(atlas.maps)

labels = np.asanyarray(atlas_image.dataobj, dtype=np.int32)

data_fm25 = pickle.load(open('data/fm25_feature-matrices.pkl', 'rb'))

ds_fm25 = create_xarray(data_fm25)

p_idx = list(ds_fm25.pipeline.values).index("icaAroma")
# p_idx = 3 # alternative without using name
subject_index = 0

subset = ds_fm25.functional_connectivity.isel(pipeline=p_idx, subject=subject_index)
std_values = subset.std(dim="iteration", ddof=1).values # skip nans by default with float dtypes

k = 400

# Get symmetrical matrix of standard deviations
array = np.zeros((k, k))
array[*np.tril_indices(k, -1)] = std_values  # Fill lower triangle
array += array.transpose()  # Make it symmetric
# Set the diagonal to NaN because we do not want to include it in the mean
array[np.diag_indices(k)] = np.nan

# Calculate the mean of the standard deviations for each region
region_std_values = np.nanmean(array, axis=1)

# Brain atlas contains labels from 1 to 400 and 0 for background, but indices are 0-based
mask = labels > 0
brain_map = np.zeros_like(labels, dtype=np.float64)
brain_map[mask] = region_std_values[labels[mask] - 1]

brain_map_image = nib.Nifti1Image(brain_map, atlas_image.affine, atlas_image.header)
plot_stat_map(brain_map_image)