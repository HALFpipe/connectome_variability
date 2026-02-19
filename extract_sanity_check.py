#!/usr/bin/env python3

"""
Sanity check for extract_tar_oasis.py: verify that a raw TSV correlation
matrix inside a tar.zst archive was transferred correctly into .nc file

Steps
--------
1. Pick one OASIS tar.zst file and parse pipeline/iteration from its name.
2. Read a RANDOM subject's correlation matrix TSV from inside it.
3. Extract the lower triangle as a float32 edge vector (matching the .nc layout).
4. Load the same subject/pipeline/iteration slice from the .nc file.
5. Assert the two edge vectors are identical.


Usage
-----
    # Default (first tar file is picked):
    python extract_sanity_check.py \
        --nc /scratch-shared/$USER/ds_oasis.nc \
        --tar-dir /gpfs/work5/0/prjs1434/case-control-comparison/repacked-repetitions/

    # Or point to a specific tar file:
    python extract_sanity_check.py \
        --nc /scratch-shared/$USER/ds_oasis.nc \
        --tar /gpfs/work5/0/prjs1434/case-control-comparison/repacked-repetitions/pipeline-GSR_repetition-001.tar.zst
"""

from __future__ import annotations

import argparse
import io
import random
import re
import sys
import tarfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zstandard as zstd

MATRIX_SIZE = 434
TRIL_INDICES = np.tril_indices(MATRIX_SIZE, -1)


def parse_tar_filename(filename: str) -> tuple[str, int]:
    """Extract (pipeline, iteration) from ``pipeline-{p}_repetition-{n}.tar.zst``."""
    match = re.match(r"pipeline-(.+?)_repetition-(\d+)\.tar\.zst", filename)
    if match:
        return match.group(1), int(match.group(2))
    raise ValueError(f"Could not parse tar filename: {filename}")


def read_random_matrix_from_tar(tar_path: Path) -> tuple[str, np.ndarray]:
    """Return (subject_id, lower_triangle_float32) for a random subject in *tar_path*."""
    entries = []
    with open(tar_path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    if "_desc-correlation_matrix.tsv" not in member.name:
                        continue

                    file_obj = tar.extractfile(member)
                    if file_obj is None:
                        continue

                    subject_match = re.search(r"(sub-[^/]+)", member.name)
                    if not subject_match:
                        continue

                    subject = subject_match.group(1)
                    content = file_obj.read().decode("utf-8")
                    matrix = (
                        pd.read_csv(io.StringIO(content), delimiter="\t", header=None)
                        .values
                        .astype(np.float32)
                    )

                    if matrix.shape[0] != MATRIX_SIZE:
                        print(
                            f"Skipping {member.name}: unexpected shape {matrix.shape}",
                            file=sys.stderr,
                        )
                        continue

                    lower_tri = matrix[TRIL_INDICES[0], TRIL_INDICES[1]]
                    entries.append((subject, lower_tri))

    if not entries:
        raise RuntimeError(f"No valid correlation matrix found in {tar_path}")

    return random.choice(entries)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sanity-check: compare a raw OASIS TSV against the .nc file.",
    )
    parser.add_argument(
        "--nc",
        type=Path,
        required=True,
        help="Path to the NetCDF file produced by extract_tar_oasis.py",
    )
    parser.add_argument(
        "--tar",
        type=Path,
        default=None,
        help="Specific tar.zst file to check. "
        "If omitted, the first file in --tar-dir is used.",
    )
    parser.add_argument(
        "--tar-dir",
        type=Path,
        default=None,
        help="Directory of OASIS tar.zst files (used when --tar is omitted).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not args.nc.exists():
        print(f"FAIL: NetCDF file not found: {args.nc}", file=sys.stderr)
        sys.exit(1)

    # Resolve which tar file to use.
    tar_path = args.tar
    if tar_path is None:
        if args.tar_dir is None:
            print(
                "FAIL: Provide either --tar or --tar-dir.",
                file=sys.stderr,
            )
            sys.exit(1)
        candidates = sorted(args.tar_dir.glob("pipeline-*_repetition-*.tar.zst"))
        if not candidates:
            print(f"FAIL: No OASIS tar.zst files in {args.tar_dir}", file=sys.stderr)
            sys.exit(1)
        tar_path = candidates[0]

    if not tar_path.exists():
        print(f"FAIL: Tar file not found: {tar_path}", file=sys.stderr)
        sys.exit(1)

    # Step 1 -- Parse pipeline and iteration from the tar filename.
    pipeline, iteration = parse_tar_filename(tar_path.name)
    print(f"Tar file:  {tar_path.name}")
    print(f"Pipeline:  {pipeline}")
    print(f"Iteration: {iteration}")

    # Step 2 -- Read a random subject's edge vector from the tar.
    subject, tar_edges = read_random_matrix_from_tar(tar_path)
    print(f"Subject:   {subject}")
    print(f"Edges:     {len(tar_edges)} (from {MATRIX_SIZE}x{MATRIX_SIZE} matrix)")

    # Step 3 -- Load the corresponding slice from the .nc file.
    ds = xr.open_dataset(args.nc)

    for name, value in [("subject", subject), ("pipeline", pipeline)]:
        if value not in ds.coords[name].values:
            print(f"FAIL: {name} '{value}' not in .nc file.", file=sys.stderr)
            ds.close()
            sys.exit(1)

    if iteration not in ds.coords["iteration"].values:
        print(f"FAIL: iteration {iteration} not in .nc file.", file=sys.stderr)
        ds.close()
        sys.exit(1)

    nc_edges = (
        ds.functional_connectivity
        .sel(subject=subject, pipeline=pipeline, iteration=iteration)
        .values
    )
    ds.close()

    # Step 4 -- Compare.
    if nc_edges.shape != tar_edges.shape:
        print(
            f"FAIL: Shape mismatch -- tar {tar_edges.shape} vs nc {nc_edges.shape}",
            file=sys.stderr,
        )
        sys.exit(1)

    if np.allclose(tar_edges, nc_edges, atol=1e-7, equal_nan=True):
        max_diff = float(np.nanmax(np.abs(tar_edges - nc_edges)))
        print(f"PASS: Edge vectors match (max abs diff = {max_diff:.2e}).")
    else:
        mismatches = ~np.isclose(tar_edges, nc_edges, atol=1e-7, equal_nan=True)
        n_bad = int(mismatches.sum())
        max_diff = float(np.nanmax(np.abs(tar_edges[mismatches] - nc_edges[mismatches])))
        print(
            f"FAIL: {n_bad}/{len(tar_edges)} edges differ (max abs diff = {max_diff:.2e}).",
            file=sys.stderr,
        )
        sys.exit(1)


if __name__ == "__main__":
    main()
