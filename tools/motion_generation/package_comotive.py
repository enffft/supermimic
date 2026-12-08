"""Bundle audited Go2w demonstrations, the accepted bank and replay code."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path, PurePosixPath
import subprocess
from tempfile import NamedTemporaryFile
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tools.interaction_generation import BOTTLE_TASKS

ROOT = Path(__file__).resolve().parents[2]
GO2W = Path("experiments/go2w_piper_motion_generation")
M1 = Path("experiments/m1_motion_generation")
M1_SAMPLE = M1 / "outputs/20261208_unified_placement_heading/unified_placement_heading"
DEMONSTRATIONS = (*BOTTLE_TASKS, "bottle_lying_to_table")
EPISODE_FILES = (
    "episode.npz", "scene.json", "task_events.json", "events.json", "quality.json",
    "quality_summary.json", "stop_events.json", "manifest.json", "config_snapshot.yaml", "attempt.json",
)


def read(path):
    return json.loads(path.read_text())


def playlist_text(rows):
    return "".join(json.dumps(row, sort_keys=True) + "\n" for row in rows)


def audited_episodes(demonstrations, bank):
    import yaml

    version = yaml.safe_load((ROOT / "configs/robots/go2w_piper.yaml").read_text())["version"]
    current_motion = yaml.safe_load((ROOT / GO2W / "configs/bottle_transfer.yaml").read_text())["motion"]
    bank_rows = [json.loads(line) for line in (bank / "index.jsonl").read_text().splitlines() if line]
    if Counter(row["task"] for row in bank_rows) != dict.fromkeys(BOTTLE_TASKS, 30):
        raise ValueError("The Motion Bank must contain 30 accepted episodes for each bottle task")
    if len({row["directory"] for row in bank_rows}) != len(bank_rows):
        raise ValueError("The Motion Bank index contains duplicate episode directories")

    entries = [(demonstrations / name, Path("examples/go2w") / name, name)
               for name in DEMONSTRATIONS]
    for row in bank_rows:
        relative = Path(row["directory"])
        if row["quality_status"] != "PASS" or relative.is_absolute() or ".." in relative.parts:
            raise ValueError(f"Invalid Motion Bank row for {row['episode_id']}")
        entries.append((bank / relative, Path("motion_bank") / relative, row["episode_id"]))

    for folder, archive_folder, episode_id in entries:
        scene = read(folder / "scene.json")
        quality = read(folder / "quality.json")
        manifest = read(folder / "manifest.json")
        motion = yaml.safe_load((folder / "config_snapshot.yaml").read_text())["motion"]
        if (scene.get("robot_id") != "go2w_piper" or scene.get("robot_configuration_version") != version
                or motion != current_motion
                or not quality["geometric_checks_passed"] or quality["collision_pairs"] or quality["task_errors"]):
            raise ValueError(f"Wrong robot or motion configuration, or failed audit at {folder}")
        if sha256((folder / "episode.npz").read_bytes()).hexdigest() != manifest["archive_sha256"]:
            raise ValueError(f"Episode checksum differs at {folder}")
        yield folder, archive_folder, dict(
            directory=archive_folder.as_posix(), task=scene["task_type"], episode_id=episode_id)


def make_package(demonstrations, bank, output, repository_playlist):
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True)
    paths = (
        "LICENSE", "tools/__init__.py", "tools/ball_collection", "tools/interaction_generation",
        "tools/motion_generation", "resources/robots/go2w_piper", "resources/robots/zg_m1_piper_x",
        "configs/robots/go2w_piper.yaml", str(GO2W / "configs"), str(GO2W / "scenes"),
        str(M1 / "20261208_arm_timing/scene.json"),
        str(M1 / "20261208_unified_placement_heading/unified_placement_heading.yaml"),
    )
    sources = subprocess.check_output(["git", "ls-files", "-z", "--", *paths], cwd=ROOT).decode().split("\0")
    entries = list(audited_episodes(demonstrations, bank))
    package_root = PurePosixPath("comotive-motion")

    def write(file, source, destination):
        compression = ZIP_STORED if source.suffix == ".npz" else ZIP_DEFLATED
        file.write(source, package_root / destination, compress_type=compression)

    def write_episode(file, folder, destination):
        for name in EPISODE_FILES:
            source = folder / name
            if source.is_file():
                write(file, source, destination / name)

    output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output.parent, prefix=".comotive-motion-", suffix=".zip", delete=False) as staged:
        staged_path = Path(staged.name)
    try:
        with ZipFile(staged_path, "w", compression=ZIP_DEFLATED, compresslevel=5) as file:
            for relative in filter(None, sources):
                write(file, ROOT / relative, relative)
            write(file, ROOT / "docs/COMOTIVE_PACKAGE_README.md", "README.md")
            write(file, ROOT / "tools/motion_generation/requirements.txt", "requirements.txt")
            file.writestr(str(package_root / "SOURCE_REVISION"), commit)
            for name in ("index.jsonl", "summary.json", "manifest.json", "randomization.yaml", "bottle_transfer.yaml"):
                write(file, bank / name, Path("motion_bank") / name)
            write_episode(file, ROOT / M1_SAMPLE, Path("examples/m1_ball_collection"))
            for folder, destination, _ in entries:
                write_episode(file, folder, destination)
            file.writestr(str(package_root / "go2w_playlist.jsonl"), playlist_text(row for _, _, row in entries))
        with ZipFile(staged_path) as file:
            corrupt = file.testzip()
            if corrupt:
                raise ValueError(f"ZIP integrity check failed for {corrupt}")
        staged_path.replace(output)
    finally:
        staged_path.unlink(missing_ok=True)

    if repository_playlist is not None:
        base = repository_playlist.parent
        rows = [{**row, "directory": folder.resolve().relative_to(base.resolve()).as_posix()}
                for folder, _, row in entries]
        repository_playlist.write_text(playlist_text(rows))
    print(f"{output} | {len(entries)} audited Go2w episodes | {output.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demonstrations", type=Path, default=ROOT / GO2W / "outputs/demonstrations")
    parser.add_argument("--motion-bank", type=Path, default=ROOT / GO2W / "motion_bank")
    parser.add_argument("--output", type=Path, default=ROOT / GO2W / "outputs/comotive-motion.zip")
    parser.add_argument("--repository-playlist", type=Path)
    args = parser.parse_args()
    make_package(args.demonstrations, args.motion_bank, args.output, args.repository_playlist)


if __name__ == "__main__":
    main()
