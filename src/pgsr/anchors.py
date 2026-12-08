"""Phase 05 train-only COLMAP evidence and a sparse PGSR plane-depth objective."""
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.common.io import fingerprint, read_json, sha256, staging_directory, write_json
from src.data.colmap import Model, read_model

SCHEMA = "pgsr-colmap-anchors-v1"
MODEL_FILES = ["sparse/0/" + name for name in ("cameras.bin", "images.bin", "points3D.bin")]


def extract(model: Model, cameras: dict, train_ids: list[int]) -> tuple[dict, dict]:
    """Recompute observed-pixel residuals, axial Z and world-ray angles for train tracks."""
    poses = {iid: np.asarray(cameras[iid]["Tcw"], dtype=np.float64) for iid in train_ids}
    intrinsics = {iid: np.asarray(cameras[iid]["K"], dtype=np.float64) for iid in train_ids}
    inverse = {iid: np.linalg.inv(k) for iid, k in intrinsics.items()}
    views = defaultdict(list)
    point_stats = []
    duplicate_tracks = 0
    for point in sorted(model.points.values(), key=lambda point: point.id):
        track = sorted((int(iid), int(index)) for iid, index in point.track if iid in poses)
        if len({iid for iid, _ in track}) != len(track):
            duplicate_tracks += 1
            continue
        observations = []
        for iid, index in track:
            view = model.images[iid]
            if not 0 <= index < len(view.xys) or view.point3D_ids[index] != point.id:
                raise ValueError(f"Nonreciprocal train observation for COLMAP point {point.id}")
            xy = view.xys[index]
            pose = poses[iid]
            local = pose[:3, :3] @ point.xyz + pose[:3, 3]
            z = local[2]
            if not (
                np.isfinite(local).all() and z > 0
                and 0 <= xy[0] <= cameras[iid]["width"] and 0 <= xy[1] <= cameras[iid]["height"]
            ):
                continue
            pixel = intrinsics[iid] @ local
            residual = np.linalg.norm(pixel[:2] / z - xy)
            ray = pose[:3, :3].T @ (inverse[iid] @ [*xy, 1.0])
            observations.append((iid, index, xy, z, residual, ray / np.linalg.norm(ray)))
        count = len(observations)
        if count < 2:
            continue
        rays = np.stack([observation[-1] for observation in observations])
        cosines = (rays @ rays.T)[np.triu_indices(count, k=1)]
        parallax = np.median(np.arccos(np.clip(cosines, -1, 1)))
        point_idx = len(point_stats)
        point_stats.append((point.id, count, np.median([row[4] for row in observations]), parallax))
        for iid, index, xy, z, residual, _ in observations:
            views[iid].append((index, point_idx, *xy, z, residual))

    point_ids, lengths, residuals, angles = zip(*point_stats) if point_stats else ((), (), (), ())
    arrays = {
        "point_id": np.asarray(point_ids, dtype=np.int64),
        "train_camera_count": np.asarray(lengths, dtype=np.int64),
        "median_residual_px": np.asarray(residuals, dtype=np.float64),
        "median_parallax_rad": np.asarray(angles, dtype=np.float64),
    }
    for iid, observations in views.items():
        arrays[f"view_{iid}"] = np.asarray(sorted(observations), dtype=np.float64)
    summary = {"points": len(point_ids), "observations": sum(map(len, views.values())),
               "images_with_anchors": len(views), "duplicate_train_tracks_excluded": duplicate_tracks}
    return arrays, summary


def cache(directory: Path, destination: Path, train_ids: list[int]) -> tuple[dict, dict]:
    """Cache prepared-space observations by frozen model, split and image transformations."""
    metadata = read_json(directory / "metadata.json")
    integrity = read_json(directory / "integrity.json")
    split = read_json(directory / "splits.json")
    selected = set(train_ids)
    if len(selected) != len(train_ids) or not selected <= set(split["image_ids"]["train"]):
        raise ValueError("Anchor cache requires unique IDs from the frozen training split")
    cameras = {row["image_id"]: row for row in metadata["images"] if row["image_id"] in selected}
    identity = {
        "schema": SCHEMA,
        "dataset_id": metadata["dataset_id"],
        "split_hash": split["hash"],
        "train_ids": train_ids,
        "sparse_model_sha256": {name: integrity[name] for name in MODEL_FILES},
        "train_transform_sha256": fingerprint({"cameras": cameras, "world": metadata["normalization"]}),
    }
    target = destination / fingerprint(identity)
    if not target.exists():
        arrays, summary = extract(read_model(directory / "sparse/0"), cameras, train_ids)
        stage = staging_directory(target)
        np.savez_compressed(stage / "observations.npz", **arrays)
        write_json(stage / "manifest.json", {**identity, **summary, "train_only": True,
                   "depth": "positive axial camera Z in prepared scene units",
                   "xy": "undistorted COLMAP pixel centers at prepared resolution",
                   "observations_sha256": sha256(stage / "observations.npz")})
        stage.rename(target)
    receipt = read_json(target / "manifest.json")
    source = target / "observations.npz"
    if any(receipt[key] != value for key, value in identity.items()) or sha256(source) != receipt["observations_sha256"]:
        raise ValueError("Anchor cache identity or checksum mismatch")
    with np.load(source, allow_pickle=False) as observations:
        return dict(observations), receipt


def confidence(length, residual, angle, length_cap, sigma_px, mode, seed):
    """Apply the Phase 05 ablations to fixed, per-point observations."""
    length_factor = np.minimum(1, np.log1p(length) / np.log1p(length_cap))
    error_factor = np.exp(-0.5 * (residual / sigma_px) ** 2)
    angle_factor = np.sin(np.minimum(angle, np.pi / 2)) ** 2
    full = np.clip(length_factor * error_factor * angle_factor, 0, 1)
    return {
        "uniform": lambda: np.ones_like(residual),
        "error": lambda: error_factor,
        "track": lambda: length_factor * error_factor,
        "full": lambda: full,
        "shuffled": lambda: np.random.default_rng(seed).permutation(full),
    }[mode]()


def batches(data, destination: Path, config: dict) -> tuple[dict, dict]:
    """Bind prepared observed pixels to tensor indices at this declared training resolution."""
    arrays, receipt = cache(data.directory, destination, data.ids["train"])
    settings = config["anchor"]
    weights = confidence(arrays["train_camera_count"], arrays["median_residual_px"],
                         arrays["median_parallax_rad"], settings["track_length_cap"],
                         settings["sigma_px"], settings["mode"], config["seed"])
    by_image = {}
    for row in data.metadata["images"]:
        iid = row["image_id"]
        key = f"view_{iid}"
        if key in arrays:
            _, point, x, y, z, _ = arrays[key].T
            camera = data.camera(iid)
            u = x * (camera.image_width / row["width"]) - 0.5
            v = y * (camera.image_height / row["height"]) - 0.5
            by_image[iid] = np.column_stack((u, v, z, weights[point.astype(np.int64)])).astype(np.float32)
    return by_image, receipt


def coefficient(settings: dict, iteration: int) -> float:
    fraction = (iteration - settings["start"]) / settings["ramp"]
    return settings["lambda_max"] * min(1.0, max(0.0, fraction))


def depth_loss(depth, valid, observations, delta: float, epsilon: float, diagnostics: bool = False):
    """Guard every contributing bilinear neighbor before taking a log or backpropagating."""
    import torch

    height, width = depth.shape
    x, y, target, weight = observations.detach().unbind(1)
    inside = (torch.isfinite(x) & torch.isfinite(y)
              & (x >= 0) & (x <= width - 1) & (y >= 0) & (y <= height - 1))
    x, y = torch.where(inside, x, 0), torch.where(inside, y, 0)
    x0, y0 = x.floor().long(), y.floor().long()
    x1, y1 = (x0 + 1).clamp(max=width - 1), (y0 + 1).clamp(max=height - 1)
    dx, dy = x - x0, y - y0
    xx = torch.stack((x0, x1, x0, x1), dim=1)
    yy = torch.stack((y0, y0, y1, y1), dim=1)
    fractions = torch.stack(((1 - dx) * (1 - dy), dx * (1 - dy), (1 - dx) * dy, dx * dy), dim=1)
    corners = depth[yy, xx]
    supported = valid[yy, xx].detach() & torch.isfinite(corners) & (corners > epsilon)
    sample = (torch.where(supported, corners, 0) * fractions).sum(1)
    active = (inside & (supported | (fractions == 0)).all(1)
              & torch.isfinite(sample) & (sample > epsilon)
              & torch.isfinite(target) & (target > epsilon) & torch.isfinite(weight) & (weight > 0))
    residual = torch.where(active, sample, 1).log() - torch.where(active, target, 1).log()
    abs_residual = residual.abs()
    huber = torch.where(abs_residual <= delta, 0.5 * residual.square(), delta * (abs_residual - 0.5 * delta))
    weight = torch.where(active, weight, 0)
    loss = (weight * huber).sum() / weight.sum().clamp_min(1e-8)
    if not diagnostics:
        return loss, {}
    with torch.no_grad():
        covered = torch.zeros_like(valid)
        contributing = active[:, None] & (fractions > 0)
        covered[yy[contributing], xx[contributing]] = True
        non_anchor_depth = depth[valid & ~covered & torch.isfinite(depth) & (depth > epsilon)]
        return loss, {
            "anchor_active_observations": int(active.sum()),
            "anchor_active_pixels": int(covered.sum()),
            "anchor_mean_predicted_z": float(sample[active].mean()) if active.any() else None,
            "anchor_mean_target_z": float(target[active].mean()) if active.any() else None,
            "non_anchor_valid_pixels": non_anchor_depth.numel(),
            "non_anchor_mean_predicted_z": float(non_anchor_depth.mean()) if non_anchor_depth.numel() else None,
        }


def add_objective(objective, package, camera, observations, settings, iteration, epsilon, diagnostics):
    """Leave the native loss tensor and its autograd graph intact when lambda is zero."""
    import torch

    loss, terms, coefficients, counts, photometric = objective
    weight = coefficient(settings, iteration)
    if weight > 0:
        from .geometry import valid_geometry

        depth = package["plane_depth"].squeeze(0)
        valid = valid_geometry(package, camera, epsilon)
        batch = torch.as_tensor(observations, dtype=depth.dtype, device=depth.device)
        anchor, details = depth_loss(depth, valid, batch, settings["huber_delta"], epsilon, diagnostics)
        loss = loss + weight * anchor
    else:
        anchor = loss.new_zeros(())
        details = {"anchor_active_observations": 0, "anchor_active_pixels": 0}
    return loss, {**terms, "anchor": anchor}, {**coefficients, "anchor": weight}, {**counts, **details}, photometric
