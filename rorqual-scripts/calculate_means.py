import os
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from dask.distributed import Client, LocalCluster

if __name__ == "__main__":
    n_workers = int(os.environ.get("SLURM_CPUS_PER_TASK", 32))
    cluster = LocalCluster(
        n_workers=n_workers // 4,
        threads_per_worker=4,
        processes=True,
        dashboard_address="localhost:0",
    )
    client = Client(cluster)

    data_array = xr.open_dataarray(
        sys.argv[1],
        engine="h5netcdf",
        chunks={
            "subject": "auto",
            "pipeline": "auto",
            "repetition": "auto",
            "cell": -1,
        },
    )

    from typing import MutableSequence

    labels: MutableSequence[str | None] = []
    cells = data_array["cell"].values.tolist()
    for cell in cells:
        regions = cell.split(", ")

        label: str | None = None

        networks: set[str] = set()
        for region in regions:
            tokens = region.split("_")
            atlas = tokens[0]
            if atlas == "Buckner2011":
                networks.add("Cerebellum")
            if atlas == "FreeSurfer":
                network: str = tokens[1].removeprefix("Left-").removeprefix("Right-")
                network = {
                    "Caudate": "Striatum",
                    "Putamen": "Striatum",
                    "Pallidum": "Striatum",
                    "Accumbens-area": "Striatum",
                }.get(network, network)
                networks.add(network)

        is_subcortical = len(networks) > 0
        for region in regions:
            tokens = region.split("_")
            atlas = tokens[0]
            if atlas == "Schaefer2018":
                if not is_subcortical:
                    network = (
                        tokens[3].removesuffix("A").removesuffix("B").removesuffix("C")
                    )
                    networks.add(network)
                else:
                    networks.add("Cortex")

        if len(networks) == 1:
            label = f"Within-{networks.pop()}"
        elif len(networks) == 2:
            a, b = sorted(networks)
            label = f"Between-{a}-{b}"

        labels.append(label)

    groupby = data_array.assign_coords(network=("cell", labels)).groupby("network")

    count = groupby.count()
    mean = xr.where(count > 0, groupby.mean(), np.nan)
    standard_error = xr.where(count > 0, groupby.std() / np.sqrt(count), np.nan)

    data_frame = (
        xr.concat([mean, standard_error], dim="statistic")
        .assign_coords(statistic=["mean", "standard_error"])
        .to_dataset(dim="statistic")
        .to_dataframe()
    )
    data_frame.to_csv(
        f"{Path(sys.argv[1]).stem}.tsv.gz",
        sep="\t",
        compression=dict(method="gzip", compresslevel=9, mtime=1),
    )
