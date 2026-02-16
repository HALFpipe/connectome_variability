#!/usr/bin/env python3

"""
Extract correlation matrices from tar.zst archives and create xarray Dataset
with Schaefer 400 ROI atlas labels. It processes multiple tar files in parallel and
slectively reads only the correlation matrix files.

Example usage:
    python extract_tar.py --input-dir data/ --output ds_fm25.nc --workers 4
    python extract_tar.py --input-dir data/ --output ds_fm25.nc --version-label fm25
"""

from __future__ import annotations

import argparse
import io
import os
import re
import sys
import tarfile
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import chain
from pathlib import Path
import numpy as np
import xarray as xr
import zstandard as zstd
from nilearn import datasets


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract correlation matrices from tar.zst archives to xarray Dataset.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=Path("data/"),
        help="Directory containing tar.zst files (default: data/)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output NetCDF filename",
    )
    parser.add_argument(
        "--version-label",
        type=str,
        default=None,
        help="Version label for iterations, e.g., 'fm20' or 'fm25' (optional)",
    )
    parser.add_argument(
        "--workers",
        type=int,
        default=os.cpu_count(),
        help=f"Number of parallel workers (default: {os.cpu_count()})",
    )
    return parser.parse_args()


def extract_subject_id(filename: str) -> str:
    """
    Extract subject ID from tar.zst filename.
    Expected format: ds003540_sub-01_time-20260120-165540_18495626_2.tar.zst
    Returns: sub-01
    """
    match = re.search(r"(sub-[^_]+)", filename)
    if match:
        return match.group(1)
    raise ValueError(f"Could not extract subject ID from filename: {filename}")


def extract_pipeline_name(filepath: str) -> str:
    """
    Extract pipeline name from correlation matrix filepath.
    Expected format: ..._feature-{pipeline}CorrMatrix_atlas-schaefer2018_desc-correlation_matrix.tsv
    Returns: pipeline name (e.g., 'baseline', 'icaAroma', 'icaAromaGSR')
    """
    filename = os.path.basename(filepath)
    parts = filename.split("feature-")
    if len(parts) < 2:
        raise ValueError(f"Could not extract pipeline from: {filepath}")
    return parts[1].split("CorrMatrix")[0]


def process_tar_file(tar_path: Path) -> tuple[str, dict[str, list[np.ndarray]]]:
    """
    Process a single tar.zst file and extract correlation matrices.
    Uses streaming extraction to avoid writing to disk.

    Args:
        tar_path: Path to the tar.zst file

    Returns:
        Tuple of (subject_id, dict mapping pipeline names to list of matrices)
    """
    subject_id = extract_subject_id(tar_path.name)
    matrices = defaultdict(list)

    with open(tar_path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            # Use streaming mode (r|) for sequential access - more memory efficient
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                for member in tar:
                    if not member.isfile():  # Skip directories and non-matching files early
                        continue
                    if "_desc-correlation_matrix.tsv" not in member.name:
                        continue

                    file_obj = tar.extractfile(member) # Extract and parse the matrix
                    if file_obj is None:
                        continue

                    try:
                        pipeline = extract_pipeline_name(member.name)
                        # Read TSV directly from file object
                        content = file_obj.read().decode("utf-8")
                        matrix = np.loadtxt(io.StringIO(content) ,delimiter="\t")

                        if np.issubdtype(matrix.dtype, np.number):
                            matrices[pipeline].append(matrix)
                        else:
                            print(f"Warning: Non-numeric data in {member.name}",file=sys.stderr)
                    except (ValueError, IndexError) as e:
                        print(f"Warning: Error processing {member.name}: {e}", file=sys.stderr)

    return subject_id, dict(matrices)


def fetch_schaefer_labels(n_rois: int = 400) -> list[str]:
    schaefer_atlas = datasets.fetch_atlas_schaefer_2018(n_rois=n_rois, yeo_networks=7, resolution_mm=1)
    labels = schaefer_atlas["labels"]
    # Handle both bytes and str labels (varies by nilearn version)
    if len(labels) > 0 and isinstance(labels[0], bytes):
        labels = [label.decode() for label in labels]
    return [label.removeprefix("7Networks_") for label in labels] # remove this part as it clutters the labels


def create_edge_labels(atlas_labels: list[str], matrix_size: int) -> np.ndarray:
    """
    Create lower triangular edge labels from atlas ROI labels.
    Returns an array of edge labels in format "ROI_i, ROI_j"
    """
    indices = np.tril_indices(matrix_size, -1)
    labels = np.array([f"{atlas_labels[i]}, {atlas_labels[j]}" for i, j in zip(*indices)])
    return labels


def create_xarray_dataset(
    data: dict[str, dict[str, list[np.ndarray]]],
    version_label: str | None = None,
) -> xr.Dataset:
    """
    Create xarray Dataset from extracted matrices.

    Args:
        data: Nested dict mapping subject_id -> pipeline -> list of matrices
        version_label: Optional version label for iterations (e.g., 'fm20')

    Returns:
        xarray Dataset with dimensions [cell, iteration, pipeline, subject]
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

    atlas_labels = fetch_schaefer_labels(n_rois=matrix_size)
    edge_labels = create_edge_labels(atlas_labels, matrix_size)
    indices = np.tril_indices(matrix_size, -1)     # Get lower triangular indices

    arrays = []
    for subject in subjects:
        subject_arrays = []
        for pipeline in pipelines:
            # Stack matrices and extract lower triangular elements
            stacked = np.dstack(data[subject][pipeline])
            # Extract lower triangular elements
            # Shape: (n_edges, iterations, 1, 1) for concatenation
            lower_tri = stacked[indices[0], indices[1], :iterations]
            array = lower_tri[:, :, np.newaxis, np.newaxis]
            subject_arrays.append(array)
        subject_array = np.concatenate(subject_arrays, axis=2)   # Concatenate across pipelines
        arrays.append(subject_array)
    array = np.concatenate(arrays, axis=3) #    # Concatenate across subjects
    
    # Create iteration coordinate values
    if version_label:
        iteration_coords = np.array([version_label] * iterations)
    else:
        iteration_coords = np.arange(iterations)

    ds = xr.Dataset(
        {"functional_connectivity": (["cell", "iteration", "pipeline", "subject"], array)},
        coords={
            "cell": edge_labels,
            "iteration": iteration_coords,
            "pipeline": pipelines,
            "subject": subjects,
        },
    )

    return ds


def main():

    args = parse_args()
    if not args.input_dir.exists():
        print(f"Error: Input directory does not exist: {args.input_dir}", file=sys.stderr)
        sys.exit(1)
        
    tar_files = sorted(args.input_dir.glob("*.tar.zst"))     # Find all tar.zst files
    if not tar_files:
        print(f"Error: No tar.zst files found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(tar_files)} tar.zst files to process")
    print(f"Using {args.workers} parallel workers")
    all_data = defaultdict(lambda: defaultdict(list))

    with ProcessPoolExecutor(max_workers=args.workers) as executor:   # Process tar files in parallel
        future_to_file = {
            executor.submit(process_tar_file, tar_file): tar_file     # Submit all tasks
            for tar_file in tar_files
        }
        for future in as_completed(future_to_file):     # Process results as they complete
            tar_file = future_to_file[future]
            try:
                subject_id, matrices = future.result()
                print(f"Processed {tar_file.name} -> {subject_id}")
                for pipeline, matrix_list in matrices.items():
                    all_data[subject_id][pipeline].extend(matrix_list)
            except Exception as e:
                print(f"Error processing {tar_file.name}: {e}", file=sys.stderr)

    if not all_data:
        print("Error: No data extracted from any files", file=sys.stderr)
        sys.exit(1)

    # Convert defaultdict to regular dict for create_xarray_dataset
    data = {subj: dict(pipelines) for subj, pipelines in all_data.items()}

    subjects = sorted(data.keys())
    pipelines = sorted(set(chain.from_iterable(d.keys() for d in data.values())))
    iterations_per_subject = {
        subj: {pipe: len(data[subj].get(pipe, [])) for pipe in pipelines}
        for subj in subjects
    }

    print(f"\n Summary:")
    print(f"  Subjects: {subjects}")
    print(f"  Pipelines: {pipelines}")
    print(f"  Iterations per subject/pipeline:")
    for subj, pipe_counts in iterations_per_subject.items():
        print(f"    {subj}: {pipe_counts}")

    print(f"\nCreating xarray Dataset...")
    ds = create_xarray_dataset(data, version_label=args.version_label)

    print(f"Dataset dimensions: {dict(ds.sizes)}")
    print(f"Dataset coordinates:")
    for coord_name, coord_values in ds.coords.items():
        if coord_name == "cell":
            print(f"  {coord_name}: {len(coord_values)} edge labels")
        else:
            print(f"  {coord_name}: {coord_values.values}")

    print(f"\nSaving to {args.output}...")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(args.output, engine="netcdf4")
    print(f"Output saved to {args.output}")


if __name__ == "__main__":
    main()
