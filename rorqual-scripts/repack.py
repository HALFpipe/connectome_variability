import multiprocessing
import os
from pprint import pformat
from shutil import move
import tarfile
from collections import defaultdict
from dataclasses import dataclass
from functools import partial
from itertools import product
from operator import attrgetter
from pathlib import Path
from typing import Self

import zstandard
from halfpipe.file_index.bids import BIDSIndex, parse  # pyright: ignore[reportMissingImports]
from more_itertools import consume
from tqdm.auto import tqdm  # pyright: ignore[reportMissingModuleSource]

cpu_count = int(os.environ["OMP_NUM_THREADS"])
temporary_directory = Path(os.environ["SLURM_TMPDIR"])

decompressor = zstandard.ZstdDecompressor()
zstd_compressor_threads = 3
compressor = zstandard.ZstdCompressor(level=22, threads=zstd_compressor_threads)
base_features = {"SeedCorr", "FALFF", "ReHo", "CorrMatrix"}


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


def repack(
    job: tuple[tuple[int, tuple[IndexedArchive, ...]], str],
    group_by_subject: dict[str, frozenset[tuple[str, str | None]]],
) -> None:
    (repetition_index, repetition), pipeline = job
    archive_path = (
        temporary_directory
        / f"pipeline-{pipeline}_repetition-{repetition_index:03d}.tar.zst"
    )
    print(f'Compressing {len(repetition)} subjects to "{archive_path}"', flush=True)
    with (
        archive_path.open("wb") as file_handle,
        compressor.stream_writer(file_handle) as compression_handle,
        tarfile.open(mode="w|", fileobj=compression_handle) as repacked_tar_file,
    ):
        for indexed_archive in repetition:
            group = dict(group_by_subject[indexed_archive.subject])
            with (
                indexed_archive.path.open("rb") as file_handle,
                decompressor.stream_reader(file_handle) as decompression_handle,
                tarfile.open(mode="r|", fileobj=decompression_handle) as tar_file,
            ):
                paths: set[Path] = set()
                for base_feature in base_features:
                    feature = f"{pipeline}{base_feature}"
                    result = indexed_archive.index.get(feature=feature, **group)
                    if result is None:
                        raise ValueError(
                            f'Missing feature "{feature}" for "{indexed_archive.path}" and {group}'
                        )
                    paths.update(result)  # type: ignore[arg-type]

                if not paths:
                    raise ValueError(
                        f'No paths for "{indexed_archive.path}" and {group}'
                    )

                for tar_info in tar_file:
                    if not tar_info.isfile():
                        continue
                    path = Path(tar_info.name)
                    if path in paths:
                        repacked_tar_file.addfile(
                            tar_info, fileobj=tar_file.extractfile(tar_info)
                        )
                        paths.remove(path)

                if paths:
                    raise ValueError(
                        f'Missing paths {paths} for "{indexed_archive.path}" and {group}'
                    )
    move(archive_path, Path("repacked-repetitions") / archive_path.name)


if __name__ == "__main__":
    print(f"Using {cpu_count} CPU cores", flush=True)

    archive_paths = Path("repetitions").glob("*.tar.zst")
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

    pipelines = {
        feature.removesuffix("CorrMatrix")
        for feature in features
        if feature.endswith("CorrMatrix")
    }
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

    print(f"Using groups {pformat(group_by_subject)}", flush=True)

    callable = partial(repack, group_by_subject=group_by_subject)
    repetitions = list(zip(*indexed_archives_by_subject.values(), strict=False))
    print(f"Found {len(repetitions)} repetitions", flush=True)
    iterable = list(product(enumerate(repetitions, start=1), sorted(pipelines)))
    with multiprocessing_context.Pool(
        processes=cpu_count // zstd_compressor_threads
    ) as pool:
        consume(tqdm(pool.imap(callable, iterable), total=len(iterable)))
    # for (iteration_index, iteration), pipeline in :
    #     repack(
    #         iteration_index=iteration_index,
    #         pipeline=pipeline,
    #         iteration=iteration,
    #         group_by_subject=group_by_subject,
    #     )
