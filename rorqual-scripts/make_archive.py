import sys
import tarfile
from pathlib import Path

import zstandard

from halfpipe.file_index.bids import BIDSIndex

tmp_path = Path(sys.argv[1])
archive_path = Path(sys.argv[2])

index = BIDSIndex()
index.put(tmp_path / "derivatives")
index.put(tmp_path / "reports")
spec_file = tmp_path / "spec.json"
log_file = tmp_path / "log.txt"

runs = sorted(index.get_tag_values("run"))
if runs:
    run = runs[0]
else:
    run = None

paths = {spec_file, log_file}

for query in [
    dict(suffix="timeseries", extension=".tsv"),
    dict(suffix="timeseries", extension=".json"),
    dict(suffix="matrix", desc="correlation"),
    # dict(suffix="statmap", component="8", stat="z"),
    # dict(suffix="statmap", component="8", extension=".json"),
    # dict(suffix="falff", extension=".nii.gz"),
    # dict(suffix="falff", extension=".json"),
    # dict(suffix="alff", extension=".nii.gz"),
    # dict(suffix="alff", extension=".json"),
    # dict(suffix="reho", extension=".nii.gz"),
    # dict(suffix="reho", extension=".json"),
    # dict(suffix="statmap", seed="PCC", stat="z"),
    # dict(suffix="statmap", extension=".json"),
    # dict(suffix="boldmap", stat="tsnr"),
    # dict(suffix="timeseries", desc="confounds", extension=".json"),
    # dict(suffix="timeseries", desc="confounds", extension=".tsv"),
    dict(extension=".svg"),
]:
    if run is not None:
        query["run"] = run
    result: set[Path] | None = index.get(**query)  # type: ignore[assignment]
    if result is None:
        raise ValueError(f"No result for query {query}")
    paths.update(result)

compressor = zstandard.ZstdCompressor(level=22, threads=24)
with (
    archive_path.open("wb") as file_handle,
    compressor.stream_writer(file_handle) as compression_handle,
    tarfile.open(mode="w|", fileobj=compression_handle) as tar_file,
):
    for path in sorted(paths):
        tar_file.add(path, arcname=str(path.relative_to(tmp_path)))
