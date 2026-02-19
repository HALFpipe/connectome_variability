#!/usr/bin/env python3

"""
Tar file naming: pipeline-{pipeline}_repetition-{iteration}.tar.zst
Inside tar: derivatives/halfpipe/sub-{subject}/[ses-{session}/]func/task-rest/...

You need to have the tsv file from the atlas in the same directory as this script for it to run.
Other than that it is a self-contained script. 

Example usage:
    python extract_tar_oasis.py --input-dir repacked-repetitions/ --output ds_oasis.nc --workers 8
"""

from __future__ import annotations

import argparse
import io
import re
import sys
import tarfile
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import xarray as xr
import zstandard as zstd

ATLAS_TSV = Path(__file__).parent / "atlas-Schaefer2018Combined_dseg.tsv"

MATRIX_SIZE = 434 # Schaefer 400 + 34 subcortical ROIs
TRIL_INDICES = np.tril_indices(MATRIX_SIZE, -1)
N_EDGES = len(TRIL_INDICES[0])


def parse_args():
    parser = argparse.ArgumentParser(
        description="Extract correlation matrices from OASIS tar.zst archives to xarray Dataset.",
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
        "--workers",
        type=int,
        default=4,
        help="Number of parallel workers (default: 4, keep low to avoid OOM)",
    )
    parser.add_argument(
        "--memmap-dir",
        type=Path,
        default=None,
        help="Directory for memory-mapped temp file (default: system temp)",
    )
    return parser.parse_args()


def parse_tar_filename(filename: str) -> tuple[str, int]:
    """
    Extract pipeline name and iteration from tar.zst filename.
    Expected format: pipeline-{pipeline}_repetition-{iteration}.tar.zst
    """
    match = re.match(r"pipeline-(.+?)_repetition-(\d+)\.tar\.zst", filename)
    if match:
        return match.group(1), int(match.group(2))
    raise ValueError(f"Could not parse filename: {filename}")


def extract_subject_from_path(filepath: str) -> str:
    """
    Extract subject ID from filepath inside tar.
    Expected format: derivatives/halfpipe/sub-{subject}/...
    """
    match = re.search(r"(sub-[^/]+)", filepath)
    if match:
        return match.group(1)
    raise ValueError(f"Could not extract subject from path: {filepath}")


def process_tar_file_to_memmap(
    tar_path: Path,
    memmap_path: str,
    array_shape: tuple[int, ...],
    pipeline_idx: dict[str, int],
    iteration_idx: dict[int, int],
    subject_idx: dict[str, int],
) -> tuple[str, int, int]:
    """
    Process a single tar.zst file and write results directly to memory-mapped array.
    Each worker opens its own memmap view in r+ mode and writes to specific indices.
    This avoids passing large data back to the main process.

    The memmap shape is (subjects, pipelines, iterations, edges) specifically to enable
    contiguous writes. When we write:

        mmap[s_idx, p_idx, it_idx, :] = lower_tri  # 93,961 contiguous floats

    This writes 375KB in a single contiguous block because edges are the last dimension.
    If we had used (edges, iterations, pipelines, subjects) and wrote:

        mmap[:, it_idx, p_idx, s_idx] = lower_tri  # 93,961 SCATTERED locations

    Each write would touch 93,961 locations scattered across the 162GB file (one value
    every ~430,000 elements), causing ~93,961 disk seeks per subject. This resulted in
    936 seconds per tar file vs 0.1 seconds with contiguous writes - a 9000x speedup.

    The data is transposed back to (edges, iterations, pipelines, subjects) when creating
    the final xarray Dataset for analysis compatibility.    

    """
    import time as _time
    _t_start = _time.perf_counter()

    pipeline, iteration = parse_tar_filename(tar_path.name)
    p_idx = pipeline_idx[pipeline]
    it_idx = iteration_idx[iteration]
    count = 0
    _t_parse = _t_read = _t_write = 0.0

    # Open memmap in read-write mode (array already initialized with NaN)
    mmap = np.memmap(memmap_path, dtype=np.float32, mode="r+", shape=array_shape)

    try:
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

                        try:
                            subject = extract_subject_from_path(member.name)
                            if subject not in subject_idx:
                                continue

                            _t0 = _time.perf_counter()
                            content = file_obj.read().decode("utf-8")
                            _t1 = _time.perf_counter()
                            matrix = pd.read_csv(io.StringIO(content), delimiter="\t", header=None).values.astype(np.float32)
                            _t2 = _time.perf_counter()
                            _t_read += _t1 - _t0
                            _t_parse += _t2 - _t1

                            if matrix.shape[0] != MATRIX_SIZE:
                                print(
                                    f"Warning: Unexpected matrix size {matrix.shape} in {member.name}",
                                    file=sys.stderr,
                                )
                                continue

                            lower_tri = matrix[TRIL_INDICES[0], TRIL_INDICES[1]]
                            s_idx = subject_idx[subject]

                            # Write directly to memmap - contiguous write to last dimension
                            _t3 = _time.perf_counter()
                            mmap[s_idx, p_idx, it_idx, :] = lower_tri
                            _t4 = _time.perf_counter()
                            _t_write += _t4 - _t3
                            count += 1

                        except (ValueError, IndexError) as e:
                            print(
                                f"Warning: Error processing {member.name}: {e}",
                                file=sys.stderr,
                            )
    finally:
        # Don't flush - let OS handle it in background. Explicit flush on 162GB file is very slow.
        del mmap

    _t_total = _time.perf_counter() - _t_start
    _t_other = _t_total - _t_read - _t_parse - _t_write
    # Print timing for first 10 files to diagnose bottleneck
    if iteration <= 10 and p_idx == 0:
        print(
            f"TIMING {tar_path.name}: total={_t_total:.1f}s "
            f"(read={_t_read:.1f}s, parse={_t_parse:.1f}s, write={_t_write:.1f}s, other={_t_other:.1f}s)",
            flush=True,
        )

    return pipeline, iteration, count


def get_schaefer400_combined_labels() -> list[str]:
    """Read all 434 ROI labels from the atlas TSV file."""
    df = pd.read_csv(ATLAS_TSV, sep="\t", header=None, names=["index", "label"])
    return df["label"].tolist()


def create_edge_labels(atlas_labels: list[str]) -> np.ndarray:
    """Create lower triangular edge labels from atlas ROI labels."""
    return np.array(
        [
            f"{atlas_labels[i]}, {atlas_labels[j]}"
            for i, j in zip(TRIL_INDICES[0], TRIL_INDICES[1])
        ]
    )


def scan_tar_files(tar_files: list[Path]) -> tuple[list[str], list[int]]:
    """Quick scan to discover all pipelines and iterations from filenames."""
    pipelines = set()
    iterations = set()
    for tar_file in tar_files:
        pipeline, iteration = parse_tar_filename(tar_file.name)
        pipelines.add(pipeline)
        iterations.add(iteration)
    return sorted(pipelines), sorted(iterations)


def discover_subjects(tar_path: Path) -> set[str]:
    """Quick scan of one tar file to discover subject IDs without loading matrices."""
    subjects = set()
    with open(tar_path, "rb") as fh:
        dctx = zstd.ZstdDecompressor()
        with dctx.stream_reader(fh) as reader:
            with tarfile.open(fileobj=reader, mode="r|") as tar:
                for member in tar:
                    if not member.isfile():
                        continue
                    if "_desc-correlation_matrix.tsv" not in member.name:
                        continue
                    try:
                        subjects.add(extract_subject_from_path(member.name))
                    except ValueError:
                        pass
    return subjects


def worker_init(
    memmap_path: str,
    array_shape: tuple[int, ...],
    pipeline_idx: dict[str, int],
    iteration_idx: dict[int, int],
    subject_idx: dict[str, int],
):
    """Initialize worker process with shared configuration."""
    global _WORKER_CONFIG
    _WORKER_CONFIG = {
        "memmap_path": memmap_path,
        "array_shape": array_shape,
        "pipeline_idx": pipeline_idx,
        "iteration_idx": iteration_idx,
        "subject_idx": subject_idx,
    }


def worker_process_tar(tar_path: Path) -> tuple[str, int, int]:
    """Worker function that uses global config to process tar file."""
    return process_tar_file_to_memmap(
        tar_path,
        _WORKER_CONFIG["memmap_path"],
        _WORKER_CONFIG["array_shape"],
        _WORKER_CONFIG["pipeline_idx"],
        _WORKER_CONFIG["iteration_idx"],
        _WORKER_CONFIG["subject_idx"],
    )


def main():
    args = parse_args()
    if not args.input_dir.exists():
        print(f"Error: Input directory does not exist: {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    tar_files = sorted(args.input_dir.glob("*.tar.zst"))
    if not tar_files:
        print(f"Error: No tar.zst files found in {args.input_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(tar_files)} tar.zst files to process")
    print(f"Using {args.workers} parallel workers")

    pipelines, iterations = scan_tar_files(tar_files)
    print(f"Pipelines: {pipelines}")
    print(f"Iterations: {len(iterations)} (from {min(iterations)} to {max(iterations)})")

    # Discover subjects by scanning one tar file per pipeline (sequential to save memory)
    print("Discovering subjects from sample files...")
    sample_files = []
    seen_pipelines = set()
    for tar_file in tar_files:
        pipeline, _ = parse_tar_filename(tar_file.name)
        if pipeline not in seen_pipelines:
            sample_files.append(tar_file)
            seen_pipelines.add(pipeline)

    all_subjects = set()
    for sample_file in sample_files:
        subjects = discover_subjects(sample_file)
        all_subjects.update(subjects)
        print(f"  Scanned {sample_file.name}: found {len(subjects)} subjects")

    subjects = sorted(all_subjects)
    print(f"Discovered {len(subjects)} total unique subjects")

    pipeline_idx = {p: i for i, p in enumerate(pipelines)}
    iteration_idx = {it: i for i, it in enumerate(iterations)}
    subject_idx = {s: i for i, s in enumerate(subjects)}

    # Shape optimized for contiguous writes: (subjects, pipelines, iterations, edges)
    # This allows mmap[s_idx, p_idx, it_idx, :] = lower_tri to be a single contiguous write
    array_shape = (len(subjects), len(pipelines), len(iterations), N_EDGES)
    array_size_bytes = N_EDGES * len(iterations) * len(pipelines) * len(subjects) * 4
    array_size_gb = array_size_bytes / 1e9

    print(f"\nArray dimensions: {len(subjects)} subj x {len(pipelines)} pipelines x {len(iterations)} iters x {N_EDGES} edges (optimized for writes)")
    print(f"Array size: {array_size_gb:.1f} GB")

    # Create memory-mapped file
    memmap_dir = args.memmap_dir or Path(tempfile.gettempdir())
    memmap_dir = Path(memmap_dir)
    memmap_dir.mkdir(parents=True, exist_ok=True)

    memmap_path = memmap_dir / "extract_tar_oasis_memmap.dat"
    print(f"\nCreating memory-mapped file at: {memmap_path}")

    # Initialize memmap with NaN values
    # We create it, fill with NaN, then flush and close
    mmap = np.memmap(str(memmap_path), dtype=np.float32, mode="w+", shape=array_shape)
    mmap.fill(np.nan)
    mmap.flush()
    del mmap
    print("Memory-mapped file initialized with NaN values")

    # Process files using multiprocessing with memmap
    # Each worker writes directly to the memmap file
    print("\nProcessing tar files (workers write directly to memmap)...")

    from concurrent.futures import ProcessPoolExecutor, as_completed

    processed = 0
    total_matrices = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=worker_init,
        initargs=(
            str(memmap_path),
            array_shape,
            pipeline_idx,
            iteration_idx,
            subject_idx,
        ),
    ) as executor:
        future_to_file = {
            executor.submit(worker_process_tar, tar_file): tar_file
            for tar_file in tar_files
        }

        import time
        start_time = time.time()
        last_report = start_time

        for future in as_completed(future_to_file):
            tar_file = future_to_file[future]
            try:
                _pipeline, _iteration, count = future.result()
                processed += 1
                total_matrices += count

                # Report every 10 files OR every 30 seconds
                now = time.time()
                if processed % 10 == 0 or processed == len(tar_files) or (now - last_report) > 30:
                    elapsed = now - start_time
                    rate = processed / elapsed if elapsed > 0 else 0
                    eta = (len(tar_files) - processed) / rate if rate > 0 else 0
                    print(
                        f"Processed {processed}/{len(tar_files)} files "
                        f"({total_matrices} matrices) - "
                        f"{rate:.1f} files/sec - ETA: {eta/60:.1f} min",
                        flush=True,
                    )
                    last_report = now
            except Exception as e:
                print(f"Error processing {tar_file.name}: {e}", file=sys.stderr)
                import traceback
                traceback.print_exc()

    if processed == 0:
        print("Error: No data extracted from any files", file=sys.stderr)
        memmap_path.unlink(missing_ok=True)
        sys.exit(1)

    print(f"\nExtracted {total_matrices} correlation matrices from {processed} tar files")

    # Load memmap in read mode for creating xarray Dataset
    print("Loading memmap for xarray Dataset creation...")
    mmap = np.memmap(str(memmap_path), dtype=np.float32, mode="r", shape=array_shape)

    atlas_labels = get_schaefer400_combined_labels()
    edge_labels = create_edge_labels(atlas_labels)

    # Create xarray Dataset
    # Keep memmap's native order (subjects, pipelines, iterations, edges) for fast I/O
    # xarray's named dimensions handle access regardless of storage order
    print("Creating xarray Dataset (using memmap's native dimension order for speed)...")
    ds = xr.Dataset(
        {"functional_connectivity": (["subject", "pipeline", "iteration", "cell"], mmap)},
        coords={
            "subject": subjects,
            "pipeline": pipelines,
            "iteration": iterations,
            "cell": edge_labels,
        },
    )

    print(f"\nDataset dimensions: {dict(ds.sizes)}")
    print(f"Dataset coordinates:")
    for coord_name, coord_values in ds.coords.items():
        if coord_name in ("cell", "subject"):
            print(f"  {coord_name}: {len(coord_values)} items")
        else:
            print(f"  {coord_name}: {coord_values.values}")

    # Save to NetCDF - xarray will handle chunked writing
    print(f"\nSaving to {args.output}...", flush=True)
    print(f"(Monitor progress: watch -n 30 'ls -lh {args.output}')", flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Use encoding to compress and chunk the output
    # Chunksizes match dimension order: (subject, pipeline, iteration, cell)
    encoding = {
        "functional_connectivity": {
            "zlib": True,
            "complevel": 4,
            "chunksizes": (1, 1, 1, N_EDGES),  # One subject/pipeline/iteration at a time
        }
    }

    import time as _time
    _save_start = _time.perf_counter()
    ds.to_netcdf(args.output, engine="netcdf4", encoding=encoding)
    _save_elapsed = _time.perf_counter() - _save_start
    print(f"NetCDF save completed in {_save_elapsed/60:.1f} minutes", flush=True)

    # Clean up memmap
    del mmap
    del ds

    print(f"Output saved to {args.output}")

    # Remove temporary memmap file
    print("Cleaning up temporary memmap file...")
    memmap_path.unlink(missing_ok=True)
    print("Done!")


if __name__ == "__main__":
    main()
