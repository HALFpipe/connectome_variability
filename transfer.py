"""Copy the three NetCDF datasets from Snellius straight onto a USB stick.

Nothing is staged on this computer's disk: rsync pulls over SSH and writes
directly into the stick's volume.

    python3 transfer.py USER@snellius.surf.nl /Volumes/TRANSCEND/connectome_variability

Safe to interrupt (Ctrl-C, dropped Wi-Fi, closed lid) and rerun: each file
resumes where it stopped, and files already verified are skipped.

For each file:
  1. transfer  rsync --append writes in place on the stick, retried on errors
  2. verify    sha256 on Snellius and on the stick, computed at the same time;
               matching hashes are recorded in SHA256SUMS on the stick

Check the stick later, without Snellius, from the destination folder:
    shasum -a 256 -c SHA256SUMS
"""

import argparse
import hashlib
import os
import plistlib
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path, PurePosixPath

PROJECT = "/gpfs/work5/0/prjs1434/case-control-comparison"
SOURCES = (
    f"{PROJECT}/ds000030.nc",
    f"{PROJECT}/oasis.nc",
    "IMPORTANT/ds_fm25_2.nc",  # relative paths resolve against $HOME on Snellius
)

SSH_OPTIONS = (
    "-o", "ControlMaster=auto",  # log in once; every later ssh/rsync reuses it
    "-o", "ControlPath=/tmp/ssh-transfer-%C",
    "-o", "ControlPersist=30m",
    "-o", "ServerAliveInterval=30",  # notice a dead connection within 3 minutes
    "-o", "ServerAliveCountMax=6",
)

SUPPORTED_FILESYSTEMS = {"exfat", "apfs", "hfs"}  # not FAT32: 4 GiB file limit
RSYNC_ATTEMPTS = 10
RETRY_WAIT_SECONDS = 60
CHUNK_BYTES = 64 * 2**20
CHECKSUM_FILE = "SHA256SUMS"


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("remote", help="SSH login, e.g. USER@snellius.surf.nl")
    parser.add_argument("destination", type=Path, help="folder on the USB stick")
    args = parser.parse_args()

    sys.stdout.reconfigure(line_buffering=True)  # keep order with rsync under `| tee`
    keep_awake()
    try:
        transfer_all(args.remote, args.destination)
    finally:
        close_shared_connection(args.remote)


def transfer_all(remote, destination):
    volume = check_volume(destination)
    check_writable(destination)

    print(f"Asking {remote} for file sizes (log in here if prompted)...")
    sizes = remote_sizes(remote)
    targets = [destination / PurePosixPath(source).name for source in SOURCES]
    remaining = sum(
        max(size - size_on_stick(target), 0) for target, size in zip(targets, sizes)
    )
    check_space(volume, remaining)

    checksum_path = destination / CHECKSUM_FILE
    checksums = read_checksums(checksum_path)
    for source, target, size in zip(SOURCES, targets, sizes):
        if target.name in checksums and size_on_stick(target) == size:
            print(f"\n{target.name}: already copied and verified, skipping")
            continue
        print(f"\n{target.name} ({gigabytes(size)})")
        pull(remote, source, destination)
        checksums[target.name] = verify(remote, source, target)
        write_checksums(checksum_path, checksums)

    print(f"\nAll files copied and verified. Eject before unplugging:")
    print(f"    diskutil eject {shlex.quote(str(volume))}")


def remote_sizes(remote):
    output = run(ssh_command(remote, "stat", "--format=%s", "--", *SOURCES))
    return [int(line) for line in output.split()]


def check_volume(destination):
    """Refuse anything but an external volume that can hold large files."""
    volume = mount_point(destination)
    info = plistlib.loads(run(["diskutil", "info", "-plist", str(volume)]).encode())

    if info.get("Internal", True):
        raise SystemExit(
            f"{destination} is on the internal disk (mounted at {volume}).\n"
            "Is the USB stick plugged in, and is the path under /Volumes/<stick>?"
        )
    if "Backup" in apfs_roles(info["DeviceIdentifier"]):
        raise SystemExit(
            f"{volume} is a Time Machine backup disk, and macOS does not allow other\n"
            "files on it. Use a different drive."
        )
    if info["FilesystemType"] not in SUPPORTED_FILESYSTEMS:
        raise SystemExit(
            f"{volume} is formatted as {info['FilesystemType']}, which cannot hold "
            "these files.\nReformat it as exFAT in Disk Utility (this erases it)."
        )
    return volume


def apfs_roles(device):
    """Roles macOS gives an APFS volume, e.g. ['Backup'] for Time Machine."""
    listing = plistlib.loads(run(["diskutil", "apfs", "list", "-plist"]).encode())
    volumes = (v for container in listing["Containers"] for v in container["Volumes"])
    roles = {v["DeviceIdentifier"]: v["Roles"] for v in volumes}
    return roles.get(device, [])


def check_writable(destination):
    """Create the folder and a throwaway file in it, as rsync will."""
    try:
        destination.mkdir(parents=True, exist_ok=True)
        tempfile.TemporaryFile(dir=destination).close()
    except PermissionError as error:
        folder = shlex.quote(str(destination))
        raise SystemExit(
            f"Cannot write to {destination}: {error.strerror}.\n"
            "- 'Operation not permitted': macOS is blocking this app from USB drives.\n"
            "  System Settings > Privacy & Security > Files and Folders > your terminal\n"
            "  app > turn on Removable Volumes. Then quit and reopen the app.\n"
            "- 'Permission denied': the folder belongs to another user. Fix it once with\n"
            f"  sudo mkdir -p {folder} && sudo chown \"$USER\" {folder}"
        )


def check_space(volume, needed_bytes):
    free = shutil.disk_usage(volume).free
    print(f"{volume}: {gigabytes(free)} free, {gigabytes(needed_bytes)} to copy")
    if free < needed_bytes:
        raise SystemExit(f"Not enough space on {volume}.")


def mount_point(path):
    path = path.resolve()
    while not os.path.ismount(path):
        path = path.parent
    return path


def pull(remote, source, destination):
    """rsync one file onto the stick, resuming and retrying until it is complete."""
    command = [
        "rsync",
        "--append",  # resume a partial file in place; never a second copy
        "--partial",  # keep what arrived when the connection drops
        "--times",
        "--progress",
        "--timeout=300",  # fail on a stalled connection instead of hanging
        "-e", " ".join(["ssh", *SSH_OPTIONS]),
        f"{remote}:{source}",
        f"{destination}/",
    ]
    for attempt in range(1, RSYNC_ATTEMPTS + 1):
        if attempt > 1:
            print(f"rsync failed, resuming in {RETRY_WAIT_SECONDS} s "
                  f"(attempt {attempt}/{RSYNC_ATTEMPTS})")
            time.sleep(RETRY_WAIT_SECONDS)
        if subprocess.run(command).returncode == 0:
            return
    raise SystemExit(f"rsync kept failing for {source}. Rerun to resume.")


def verify(remote, source, target):
    """Hash the file on Snellius and on the stick in parallel; return the hash."""
    print("Verifying: sha256 on Snellius and on the stick...")
    remote_hash = subprocess.Popen(
        ssh_command(remote, "sha256sum", "--", source),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    local = sha256(target)
    stdout, stderr = remote_hash.communicate()
    if remote_hash.returncode != 0:
        raise SystemExit(f"sha256sum on {remote} failed:\n{stderr}Rerun to retry.")

    expected = stdout.split()[0]
    if local != expected:
        target.unlink()
        raise SystemExit(
            f"{target.name}: checksum mismatch (stick {local}, Snellius {expected}).\n"
            "Deleted the bad copy from the stick. Rerun to fetch it again."
        )
    print(f"  match: {local}")
    return local


def sha256(path):
    size = path.stat().st_size
    digest = hashlib.sha256()
    done = 0
    with path.open("rb") as file:
        while chunk := file.read(CHUNK_BYTES):
            digest.update(chunk)
            done += len(chunk)
            print(f"\r  stick: {done / size:.0%}", end="", flush=True)
    print()
    return digest.hexdigest()


def read_checksums(path):
    """Parse a sha256sum-style file into {file name: hash}."""
    if not path.exists():
        return {}
    pairs = (line.split(maxsplit=1) for line in path.read_text().splitlines())
    return {name: digest for digest, name in pairs}


def write_checksums(path, checksums):
    lines = (f"{digest}  {name}\n" for name, digest in sorted(checksums.items()))
    path.write_text("".join(lines))


def ssh_command(remote, *command):
    return ["ssh", *SSH_OPTIONS, remote, shlex.join(command)]


def close_shared_connection(remote):
    """End the shared SSH login; silenced because there may be none to close."""
    subprocess.run(["ssh", *SSH_OPTIONS, "-O", "exit", remote], capture_output=True)


def keep_awake():
    """Keep the Mac awake while this process runs (-s works on mains power only)."""
    subprocess.Popen(["caffeinate", "-ims", "-w", str(os.getpid())])


def run(command):
    """Run a command and return its stdout; stop with its stderr if it fails."""
    result = subprocess.run(command, capture_output=True, text=True)
    if result.returncode != 0:
        raise SystemExit(f"{shlex.join(command)} failed:\n{result.stderr}")
    return result.stdout


def size_on_stick(path):
    return path.stat().st_size if path.exists() else 0


def gigabytes(n_bytes):
    return f"{n_bytes / 1e9:,.1f} GB"


if __name__ == "__main__":
    main()
