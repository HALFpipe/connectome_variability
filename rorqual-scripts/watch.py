from pathlib import Path
from shutil import which
from subprocess import check_call, check_output

squeue = which("squeue")
if squeue is None:
    raise RuntimeError("squeue command not found")

sbatch = which("sbatch")
if sbatch is None:
    raise RuntimeError("squeue command not found")

subject_list_path = Path("subject-list.txt")
subject_list = subject_list_path.read_text().splitlines()

subject_counts: dict[str, int] = {subject: 0 for subject in subject_list}

repetitions_path = Path("repetitions")
for repetition_path in repetitions_path.glob("*.tar.zst"):
    subject, _ = repetition_path.stem.split("_", maxsplit=1)
    subject = subject.removeprefix("sub-")
    if subject not in subject_list:
        raise ValueError(
            f"Subject {subject} in {repetition_path} not found in subject list"
        )
    subject_counts[subject] += 1

squeue_output = check_output(
    [squeue, "--me", "--noheader", "--array", "--Format=ArrayTaskID:100,Command:100"],
    encoding="utf-8",
)
for line in squeue_output.splitlines():
    array_index_str, command = line.split(maxsplit=1)
    command = command.strip()
    if not command.endswith("halfpipe.sh"):
        continue
    array_index = int(array_index_str.strip())
    subject = subject_list[array_index - 1]
    subject_counts[subject] += 1

# print(subject_counts)

target_count = 100
for count in range(1, target_count + 1):
    subjects_below_count = {
        subject
        for subject, subject_count in subject_counts.items()
        if subject_count < count
    }
    if not subjects_below_count:
        continue
    array_indices = [
        str(i + 1)
        for i, subject in enumerate(subject_list)
        if subject in subjects_below_count
    ]
    # print(count, subjects_below_count)
    check_call([
        sbatch,
        f"--array={','.join(array_indices)}",
        "halfpipe.sh",
    ])
