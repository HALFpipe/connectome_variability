import numpy as np
import pandas as pd
import re
import xarray as xr
from itertools import chain
from pathlib import Path
from nilearn import datasets


# Datasets written at different times spell the same things differently.
# Listing the accepted aliases keeps a mismatch loud rather than guessing at
# whatever happens to be in the file.
FC_VARIABLES = ("functional-connectivity", "functional_connectivity")
REPETITION_DIMS = ("repetition", "iteration")

# The per-edge variability measures in a statistics file, in the order they are
# computed.  ``robust_iqr`` and ``robust_std`` are the IQR and the median
# absolute deviation, each put on the scale of a standard deviation.
METRICS = ("iqr", "robust_iqr", "std", "robust_std")

# IQR of a standard normal distribution, 2 * Phi^-1(0.75): dividing an IQR by it
# gives a spread that equals the standard deviation when the data are normal.
IQR_PER_SIGMA = 1.3489795003921634

# Median absolute deviation of a standard normal distribution, Phi^-1(0.75):
# dividing a MAD by it (multiplying by 1.4826) does the same for the MAD.
MAD_PER_SIGMA = 0.6744897501960817


def _pick_name(candidates, available, what):
    for name in candidates:
        if name in available:
            return name
    raise KeyError(
        f"None of {candidates} found among {what}: {sorted(available)}"
    )


def connectivity_array(ds: xr.Dataset):
    """Return ``(DataArray, repetition_dim)`` for a raw connectivity dataset.

    Accepts either naming convention, so the same code path works for the
    small four-subject files and the large ones.
    """
    variable = _pick_name(FC_VARIABLES, ds.data_vars, "data variables")
    fc = ds[variable]
    return fc, _pick_name(REPETITION_DIMS, fc.dims, "dimensions")


def read_subject_list(path) -> list[str]:
    """Subject IDs from a text file, one per line.

    Blank lines and anything after a ``#`` are ignored, so the file can carry
    its own provenance -- see ``ds000030_subjects.txt``, which keeps the SCZ and
    HC group headings as comments.
    """
    lines = Path(path).read_text().splitlines()
    subjects = [line.split("#", 1)[0].strip() for line in lines]
    return [subject for subject in subjects if subject]


def select_subjects(ds: xr.Dataset, subjects: list[str]) -> xr.Dataset:
    """Restrict ``ds`` to ``subjects``, keeping the order of the dataset.

    Matching ignores the ``sub-`` prefix on either side -- ``ds000030.nc``
    stores ``50005`` where the subject lists write ``sub-50005`` -- and the
    selection itself uses the labels the dataset carries.

    The dataset's order is kept, not the list's: ``ds000030_subjects.txt`` is
    grouped by diagnosis, and selecting a dask-chunked "subject" dim out of
    order breaks it into many times as many chunks. That flood of chunks is what
    brought down the ds000030 run in job 25821777.

    A subject that is not in the file is a mismatch between the list and the
    dataset, not something to quietly drop, so it raises.
    """
    available = {str(label).removeprefix("sub-"): label for label in ds.subject.values}
    wanted = [str(subject).removeprefix("sub-") for subject in subjects]
    missing = [subject for subject in wanted if subject not in available]
    if missing:
        raise KeyError(
            f"{len(missing)} of {len(subjects)} subjects are not in the dataset: "
            f"{missing}. The dataset has {len(available)}, e.g. "
            f"{sorted(str(label) for label in available.values())[:3]}"
        )
    keep = set(wanted)
    return ds.sel(subject=[label for key, label in available.items() if key in keep])


def read_exclusions(path) -> dict[str, list[int]]:
    """Repetitions to leave out, as ``{subject: [position, ...]}``.

    The file is a TSV with a ``subject`` and a ``repetition`` column, one row
    per excluded repetition -- see ``exclusions-oasis.tsv``.  Subjects are
    keyed without the ``sub-`` prefix, as in ``select_subjects``.

    ASSUMPTION, not yet confirmed: ``repetition`` counts from 1 in the order
    rorqual-scripts/make_xarray.py stacks each subject's runs (by job ID,
    then by the archive's last-modified time), so repetition N is position
    N - 1 along the repetition dim, which carries no labels of its own.  If
    the lists were numbered any other way, the ``- 1`` below is what changes.
    """
    table = pd.read_table(path, dtype={"subject": str})
    if list(table.columns) != ["subject", "repetition"]:
        raise ValueError(
            f"{path} should have the columns ['subject', 'repetition'], "
            f"not {list(table.columns)}"
        )
    if (table["repetition"] < 1).any():
        raise ValueError(f"{path} has repetitions below 1, but they count from 1.")

    exclusions: dict[str, list[int]] = {}
    for subject, repetition in table.itertuples(index=False):
        position = int(repetition) - 1
        exclusions.setdefault(subject.removeprefix("sub-"), []).append(position)
    return exclusions


def exclude_repetitions(ds: xr.Dataset, exclusions: dict[str, list[int]]) -> xr.Dataset:
    """``ds`` with the excluded repetitions of its connectivity set to NaN.

    Set to NaN rather than dropped: each subject loses different repetitions,
    and every statistic compute_stats takes skips NaNs.  Stays lazy on a
    dask-backed dataset.  A subject the list names but the dataset lacks is a
    mismatch between the two, so it raises, as in ``select_subjects``.
    """
    fc, rep = connectivity_array(ds)
    n_repetitions = fc.sizes[rep]
    subjects = [str(label).removeprefix("sub-") for label in ds.subject.values]

    missing = [subject for subject in exclusions if subject not in subjects]
    if missing:
        raise KeyError(
            f"{len(missing)} subjects with exclusions are not in the dataset: {missing}"
        )

    keep = np.ones((len(subjects), n_repetitions), dtype=bool)
    for subject, positions in exclusions.items():
        beyond = [position + 1 for position in positions if position >= n_repetitions]
        if beyond:
            raise ValueError(
                f"Subject {subject} has exclusions {beyond}, but the dataset "
                f"holds only {n_repetitions} repetitions."
            )
        keep[subjects.index(subject), positions] = False

    keep = xr.DataArray(keep, dims=("subject", rep), coords={"subject": ds.subject})
    return ds.assign({fc.name: fc.where(keep)})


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



def compute_variability_values(pipeline_index: int, subject_index: int, ds: xr.Dataset, metric: str = "iqr"):
    """Compute per-edge variability values directly, without constructing a matrix.
    More efficient than make_variability_array when you only need the 1D vector
    of edge-level statistics. The dataset already stores edges as the lower
    triangle, so reconstructing the 434x434 matrix is unnecessary overhead.
    """
    metric = metric.lower()
    if metric == "iqr":
        return calculate_iqr_values(pipeline_index, subject_index, ds)
    elif metric == "std":
        return calculate_std_values(pipeline_index, subject_index, ds)
    else:
        raise ValueError(f"Unsupported metric '{metric}'. Must be 'iqr' or 'std'.")


def make_variability_array(pipeline_index: int, subject_index: int, ds: xr.Dataset, metric: str = "iqr"):
    """Create k x k array from variability values (IQR or standard deviation)."""
    k = 434 #TODO: this wont work with 4 subject datasets bc they have a 400x400 atlas
    values = compute_variability_values(pipeline_index, subject_index, ds, metric=metric)
    arr = np.full((k, k), np.nan)
    tril = np.tril_indices(k, -1)
    arr[tril] = values
    return arr


def average_iqr_for_pipeline(pipeline_index: int, subject_index: int, ds: xr.Dataset) -> float:
    """Mean of lower-triangle IQR values for a pipeline/subject."""
    vals = compute_variability_values(pipeline_index, subject_index, ds, metric="iqr")
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan
    return float(np.nanmean(vals))



def create_xarray(
    data: dict[str, dict[str, list[np.ndarray]]],
    version_label: str | None = None,
) -> xr.Dataset:
    """
    Create xarray Dataset from extracted correlation matrices.

    Args:
        data: Nested dict mapping subject_id -> pipeline -> list of matrices
        version_label: Optional version label for iterations (e.g., 'fm20')

    Returns:
        xarray Dataset with dimensions [subject, pipeline, iteration, cell]
    """
    subjects = sorted(data.keys())
    pipelines = sorted(set(chain.from_iterable(d.keys() for d in data.values())))
    iterations = min(len(b) for a in data.values() for b in a.values())
    matrix_sizes = set(
        c.shape[0] for a in data.values() for b in a.values() for c in b
    )

    if len(matrix_sizes) != 1:
        raise ValueError(f"Inconsistent matrix sizes found: {matrix_sizes}")
    matrix_size = matrix_sizes.pop()

    # Fetch atlas labels
    schaefer_atlas = datasets.fetch_atlas_schaefer_2018(
        n_rois=matrix_size, yeo_networks=7, resolution_mm=1
    )
    atlas_labels = schaefer_atlas["labels"]
    if len(atlas_labels) > 0 and isinstance(atlas_labels[0], bytes):
        atlas_labels = [label.decode() for label in atlas_labels]
    atlas_labels = [label.removeprefix("7Networks_") for label in atlas_labels]

    # Create edge labels from lower triangular indices
    indices = np.tril_indices(matrix_size, -1)
    edge_labels = np.array(
        [f"{atlas_labels[i]}, {atlas_labels[j]}" for i, j in zip(*indices)]
    )

    arrays = []
    for subject in subjects:
        subject_arrays = []
        for pipeline in pipelines:
            stacked = np.dstack(data[subject][pipeline])
            lower_tri = stacked[indices[0], indices[1], :iterations]
            array = lower_tri[:, :, np.newaxis, np.newaxis]
            subject_arrays.append(array)
        subject_array = np.concatenate(subject_arrays, axis=2)
        arrays.append(subject_array)
    array = np.concatenate(arrays, axis=3)

    # Transpose from (cell, iteration, pipeline, subject) to (subject, pipeline, iteration, cell)
    array = array.transpose(3, 2, 1, 0)

    if version_label:
        iteration_coords = np.array([version_label] * iterations)
    else:
        iteration_coords = np.arange(iterations)

    ds = xr.Dataset(
        {"functional_connectivity": (["subject", "pipeline", "iteration", "cell"], array)},
        coords={
            "subject": subjects,
            "pipeline": pipelines,
            "iteration": iteration_coords,
            "cell": edge_labels,
        },
    )

    return ds
