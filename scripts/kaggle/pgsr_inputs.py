"""Offline verification for prepared Kaggle scenes and versioned PGSR outputs."""
import json
from pathlib import Path, PurePosixPath
import shutil
import stat
import zipfile

from src.common.io import read_json, sha256, write_json


def has_scene(input_root: Path, pin: dict) -> bool:
    return any(path.is_file() for path in input_root.rglob(pin["archive"])) or any(
        (receipt.parent / "scene" / pin["dataset_id"]).is_dir() for receipt in input_root.rglob("scene.json")
    )


def unpack_scene(archive: Path, destination: Path, dataset_id: str) -> None:
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        names = set()
        for item in members:
            name = PurePosixPath(item.filename)
            if (name.is_absolute() or ".." in name.parts or "\\" in item.filename or ":" in item.filename
                    or name in names or stat.S_ISLNK(item.external_attr >> 16)
                    or not (name.as_posix() in ("scene.json", "metrics.json")
                            or name.parts[:2] == ("scene", dataset_id))):
                raise ValueError(f"Unsafe prepared archive member {item.filename!r}")
            names.add(name)
        destination.mkdir()
        bundle.extractall(destination)


def bind_scene(input_root: Path, scratch: Path, target: Path, pin: dict) -> tuple[Path, dict]:
    """Locate and verify the pinned scene, then bind a read-only source to a stable relative path."""
    dataset_id = pin["dataset_id"]
    for receipt in sorted(input_root.rglob("scene.json")):
        if (receipt.parent / "scene" / dataset_id).is_dir() and sha256(receipt) == pin["receipt_sha256"]:
            package = receipt.parent
            break
    else:
        for archive in sorted(input_root.rglob(pin["archive"])):
            if archive.is_file() and sha256(archive) == pin["archive_sha256"]:
                unpack_scene(archive, scratch, dataset_id)
                package = scratch
                break
        else:
            raise FileNotFoundError(f"Attach the verified dataset {pin['slug']} in Kaggle Add Input")
    readiness = verify_package(package, pin)
    source = package / "scene" / dataset_id
    target.parent.mkdir(parents=True, exist_ok=True)
    target.symlink_to(source.resolve(), target_is_directory=True)
    return package, readiness


def verify_package(package: Path, pin: dict) -> dict:
    from src.data.loader import verify_dataset

    dataset_id = pin["dataset_id"]
    source = package / "scene" / dataset_id
    receipt_path = package / "scene.json"
    receipt = read_json(receipt_path)
    if (
        sha256(receipt_path) != pin["receipt_sha256"]
        or any(receipt[key] != pin[key] for key in ("dataset_id", "video_sha256", "split_hash"))
        or sha256(package / "metrics.json") != receipt["sfm_metrics_sha256"]
        or sha256(source / "integrity.json") != receipt["integrity_sha256"]
    ):
        raise ValueError("Prepared scene receipt, dataset or SfM digest mismatch")
    sfm = read_json(package / "metrics.json")
    ba = sfm["gpu"]["ba"]
    if (sfm["status"] != "SUCCESS" or sfm["source_video_sha256"] != pin["video_sha256"]
            or ba["verified"] is not True or ba["backend"] != "CASPAR"):
        raise ValueError("Prepared scene lacks verified CUDA/CASPAR bundle adjustment")
    metadata = read_json(source / "metadata.json")
    if (metadata["dataset_id"] != dataset_id or metadata["split_hash"] != pin["split_hash"]
            or metadata["source"]["mode"] != "video"
            or metadata["source"]["manifest"]["video_sha256"] != pin["video_sha256"]):
        raise ValueError("Prepared scene metadata differs from the pinned video and split")
    readiness = verify_dataset(source)
    if readiness["status"] != "SUCCESS":
        raise ValueError(f"Prepared dataset verification failed: {readiness}")
    return readiness


def resume_source(input_root: Path, request: dict, iterations: int) -> Path | None:
    candidates = []
    for metadata in sorted(input_root.rglob("training_input.json")):
        if read_json(metadata) != request:
            continue
        source = metadata.parent
        latest = source / "checkpoints/latest.json"
        if not latest.is_file():
            continue
        pointer = read_json(latest)
        step = pointer["iteration"]
        if type(step) is not int or not 1 <= step <= iterations:
            raise ValueError(f"Invalid resume iteration in {latest}")
        candidates.append((step, pointer["sha256"], source))
    if not candidates:
        return None
    maximum = max(item[0] for item in candidates)
    latest = [item for item in candidates if item[0] == maximum]
    if len({item[1] for item in latest}) != 1:
        raise ValueError("Attached runs disagree at the latest iteration. Attach the intended prior output.")
    return latest[0][2]


def copy_pointer(source: Path, destination: Path, identity: dict, name: str = "latest.json") -> dict:
    from src.pgsr.checkpoint import verified_pointer

    original, pointer = verified_pointer(source, identity, name)
    checkpoints = destination / "checkpoints"
    checkpoints.mkdir(parents=True, exist_ok=True)
    path = checkpoints / original.name
    if not path.exists():
        temporary = path.with_suffix(".copying")
        shutil.copyfile(original, temporary)
        if sha256(temporary) != pointer["sha256"]:
            raise ValueError("Copied checkpoint SHA-256 differs from its verified source")
        temporary.rename(path)
    elif sha256(path) != pointer["sha256"]:
        raise ValueError("Destination already contains a different checkpoint at this iteration")
    write_json(checkpoints / name, pointer)
    return pointer


def copy_history(source: Path, destination: Path, iteration: int) -> None:
    for name in ("training.jsonl", "density.jsonl"):
        log = source / name
        if log.is_file():
            with log.open(encoding="utf-8") as lines, (destination / name).open("x", encoding="utf-8") as output:
                for line in lines:
                    if line.strip() and json.loads(line)["iteration"] <= iteration:
                        output.write(line.rstrip("\n") + "\n")
    for path in sorted((source / "validation").glob("iteration_*.json")):
        if read_json(path)["iteration"] <= iteration:
            folder = destination / "validation"
            folder.mkdir(exist_ok=True)
            shutil.copyfile(path, folder / path.name)


def stage_resume(source: Path, run: Path, identity: dict, config: dict) -> dict:
    if read_json(source / "identity.json") != identity or read_json(source / "resolved_config.json") != config:
        raise ValueError("Attached PGSR checkpoint disagrees with the code, configuration or frozen data")
    run.mkdir(parents=True, exist_ok=False)
    latest = copy_pointer(source, run, identity)
    if (source / "checkpoints/best.json").is_file():
        best = copy_pointer(source, run, identity, "best.json")
        if best["iteration"] > latest["iteration"]:
            raise ValueError("Best-validation checkpoint is newer than the published latest checkpoint")
    copy_history(source, run, latest["iteration"])
    for name in ("identity.json", "resolved_config.json", "run_manifest.json", "training_result.json"):
        path = source / name
        if path.is_file():
            shutil.copyfile(path, run / name)
    return latest
