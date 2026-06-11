## check with lea for
#  bash script to submit this.
# how long does it take

import multiprocessing
import sys
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from operator import attrgetter
from pathlib import Path
from subprocess import check_output
from typing import Self

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
import zstandard
from halfpipe.file_index.bids import BIDSIndex, parse
from tqdm.auto import tqdm

cpu_count = int(check_output(["nproc"]).decode().strip())
decompressor = zstandard.ZstdDecompressor()
base_feature = "CorrMatrix"


@dataclass
class Archive:
    path: Path
    subject: str
    job_id: int
    last_modified: float

    @classmethod
    def from_path(cls, path: Path) -> Self:
        subject, job_id, _ = path.stem.split("_", maxsplit=2)
        subject = subject.removeprefix("sub-")
        return cls(
            path=path,
            subject=subject,
            job_id=int(job_id),
            last_modified=path.stat().st_mtime,
        )


def get_index(archive_path: Path) -> BIDSIndex | None:
    index = BIDSIndex()

    try:
        with (
            archive_path.open("rb") as file_handle,
            decompressor.stream_reader(file_handle) as decompression_handle,
            tarfile.open(mode="r|", fileobj=decompression_handle) as tar_file,
        ):
            for tar_info in tar_file:
                if not tar_info.isfile():
                    continue
                path = Path(tar_info.name)
                tags = parse(path)

                if tags is None:
                    continue  # not a valid path
                if tags.get("sub") is None:
                    continue

                if "sess" in tags:
                    tags["ses"] = tags.pop("sess")
                if "ses" in tags:
                    del tags["ses"]

                for key, value in tags.items():
                    index.paths_by_tags[key][value].add(path)
                index.tags_by_paths[path] = tags
        return index
    except tarfile.ReadError:
        print(f"Failed to read {archive_path}", flush=True)
    return None


@dataclass
class IndexedArchive(Archive):
    index: BIDSIndex

    @classmethod
    def from_archive(cls, archive: Archive) -> Self | None:
        index = get_index(archive.path)
        if index is None:
            return None
        return cls(
            path=archive.path,
            subject=archive.subject,
            job_id=archive.job_id,
            last_modified=archive.last_modified,
            index=index,
        )


def get_cells(
    regions: list[str],
) -> tuple[tuple[npt.NDArray[np.int_], npt.NDArray[np.int_]], list[str]]:
    lower_triangle_indices = np.tril_indices(len(regions), k=-1)
    cells = [f"{regions[i]}, {regions[j]}" for i, j in zip(*lower_triangle_indices)]
    return lower_triangle_indices, cells


def load(
    job: tuple[int, tuple[IndexedArchive, ...]],
    group_by_subject: dict[str, frozenset[tuple[str, str | None]]],
    pipelines: list[str],
    regions: list[str],
) -> tuple[int, npt.NDArray[np.float32]]:
    repetition_index, repetition = job

    lower_triangle_indices, cells = get_cells(regions)

    array = np.full(
        (len(repetition), len(pipelines), len(cells)),
        fill_value=np.nan,
        dtype=np.float32,
    )
    for i, indexed_archive in enumerate(repetition):
        group = dict(group_by_subject[indexed_archive.subject])
        with (
            indexed_archive.path.open("rb") as file_handle,
            decompressor.stream_reader(file_handle) as decompression_handle,
            tarfile.open(mode="r|", fileobj=decompression_handle) as tar_file,
        ):
            paths: dict[Path, int] = {}
            for j, pipeline in enumerate(pipelines):
                feature = f"{pipeline}{base_feature}"
                result = indexed_archive.index.get(
                    feature=feature,
                    desc="correlation",
                    suffix="matrix",
                    extension=".tsv",
                    **group,
                )
                if result is None:
                    raise ValueError(
                        f'Missing feature "{feature}" for "{indexed_archive.path}" and {group}'
                    )
                (path,) = result
                paths[path] = j  # pyright: ignore[reportArgumentType]

            for tar_info in tar_file:
                if not tar_info.isfile():
                    continue
                path = Path(tar_info.name)
                if path in paths:
                    j = paths.pop(path)
                    matrix = np.loadtxt(
                        tar_file.extractfile(tar_info),  # pyright: ignore
                        dtype=np.float32,
                    )  # pyright: ignore[reportCallIssue]
                    array[i, j] = matrix[lower_triangle_indices]

            if paths:
                raise ValueError(
                    f'Missing paths {paths} for "{indexed_archive.path}" and {group}'
                )
    return repetition_index, array


if __name__ == "__main__":
    print(f"Using {cpu_count} CPU cores", flush=True)

    archive_paths = Path.cwd().glob("repetitions*/*.tar.zst")
    archives = [Archive.from_path(path) for path in tqdm(archive_paths)]

    multiprocessing_context = multiprocessing.get_context("fork")
    with multiprocessing_context.Pool(processes=cpu_count) as pool:
        iterator = pool.imap(IndexedArchive.from_archive, archives)
        indexed_archives = [
            indexed_archive
            for indexed_archive in tqdm(iterator, total=len(archives))
            if indexed_archive is not None
        ]
    print(f"Found {len(indexed_archives)} archives", flush=True)

    features: set[str] = set.union(
        *(
            indexed_archive.index.get_tag_values("feature")
            for indexed_archive in indexed_archives
        )
    )
    features = {feature for feature in features if not feature.endswith("DualReg")}
    print(f"Found {len(features)} features {features}", flush=True)

    pipelines = sorted(
        {
            feature.removesuffix(base_feature)
            for feature in features
            if feature.endswith(base_feature)
        }
    )
    print(f"Found {len(pipelines)} pipelines {pipelines}", flush=True)

    complete_indexed_archives: list[IndexedArchive] = []
    for indexed_archive in indexed_archives:
        available_features = indexed_archive.index.get_tag_values("feature")
        missing_features = features - available_features
        if missing_features:
            print(
                f"Excluding archive {indexed_archive.path} due to missing features "
                f"{features - available_features}",
                flush=True,
            )
        else:
            complete_indexed_archives.append(indexed_archive)

    indexed_archives = complete_indexed_archives
    print(f"Found {len(indexed_archives)} complete archives", flush=True)

    indexed_archives_by_subject: dict[str, list[IndexedArchive]] = defaultdict(list)
    for indexed_archive in indexed_archives:
        indexed_archives_by_subject[indexed_archive.subject].append(indexed_archive)
    for subject, subject_indexed_archives in indexed_archives_by_subject.items():
        subject_indexed_archives.sort(key=attrgetter("job_id", "last_modified"))
        print(subject, len(subject_indexed_archives))

    keys = ["sub", "ses", "task", "run"]
    group_by_subject: dict[str, frozenset[tuple[str, str | None]]] = {}
    for subject, subject_indexed_archives in indexed_archives_by_subject.items():
        groups = set.union(
            *(
                set(
                    frozenset(group.items())
                    for group in indexed_archive.index.get_tag_groups(keys)
                    if not any(value is None for value in group.values())
                )
                for indexed_archive in subject_indexed_archives
            )
        )
        if not groups:
            raise ValueError(f"No common groups for subject {subject}")
        for group in groups:
            if all(
                indexed_archive.index.get(**dict(group))
                for indexed_archive in subject_indexed_archives
            ):
                group_by_subject[subject] = group
                break
            else:
                raise ValueError(f"Multiple groups for subject {subject}: {groups}")

    subjects = list(indexed_archives_by_subject.keys())

    repetitions = list(zip(*indexed_archives_by_subject.values(), strict=False))
    repetitions = repetitions[:100]

    regions = (
        pd.read_table("atlas-Schaefer2018Combined_dseg.tsv", index_col=0, header=None)
        .iloc[:, 0]
        .to_list()
    )

    _, cells = get_cells(regions)

    array = np.full(
        (len(subjects), len(pipelines), len(repetitions), len(cells)),
        fill_value=np.nan,
        dtype=np.float32,
    )

    print(f"Found {len(repetitions)} repetitions", flush=True)

    iterable = enumerate(repetitions)
    callable = partial(
        load,
        group_by_subject=group_by_subject,
        pipelines=pipelines,
        regions=regions,
    )
    with multiprocessing_context.Pool(processes=cpu_count) as pool:
        for repetition_index, repetition_array in tqdm(
            pool.imap(callable, iterable), total=len(repetitions)
        ):
            array[:, :, repetition_index] = repetition_array

    data_array = xr.DataArray(
        array,
        name="functional-connectivity",
        dims=["subject", "pipeline", "repetition", "cell"],
        coords={
            "subject": subjects,
            "pipeline": pipelines,
            "cell": cells,
        },
    )
    data_array.to_netcdf(
        f"{sys.argv[1]}.nc",
        format="NETCDF4",
        engine="h5netcdf",
        encoding={"functional-connectivity": {"zlib": True, "complevel": 9}},
    )
