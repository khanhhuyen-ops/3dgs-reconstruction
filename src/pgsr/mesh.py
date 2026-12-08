"""Stream native PGSR axial depth into a strict CUDA Open3D tensor TSDF."""
import argparse
import math
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np

from src.common.io import read_json, sha256, staging_directory, write_json
from .native import initialize


def require_open3d_cuda():
    import open3d as o3d

    if not o3d.core.cuda.is_available():
        raise RuntimeError("BLOCKED_BACKEND: install a CUDA-enabled Open3D wheel on the Kaggle T4")
    device = o3d.core.Device("CUDA:0")
    probe = o3d.core.Tensor([1.0], device=device) + 1.0
    if float(probe.cpu().numpy()[0]) != 2.0:
        raise RuntimeError("Open3D CUDA tensor probe failed")
    return o3d, device


class CudaVolume:
    def __init__(self, o3d, device, voxel_size: float, max_depth: float, block_count: int):
        self.o3d = o3d
        self.device = device
        self.max_depth = max_depth
        self.block_count = block_count
        self.truncation_multiplier = 4.0
        self.grid = o3d.t.geometry.VoxelBlockGrid(
            attr_names=("tsdf", "weight", "color"),
            attr_dtypes=(o3d.core.float32,) * 3, attr_channels=(1, 1, 3),
            voxel_size=voxel_size, block_resolution=16, block_count=block_count, device=device,
        )
        if self.grid.attribute("tsdf").device != device:
            raise RuntimeError("TSDF grid is outside CUDA:0")

    def integrate(self, depth, rgb, intrinsic, world_to_camera) -> bool:
        import torch

        core, geometry = self.o3d.core, self.o3d.t.geometry
        # DLPack keeps the Float32 depth/RGB pair in device memory. Synchronize
        # ownership across frameworks before and after Open3D consumes it.
        depth = depth.contiguous()
        rgb = rgb.contiguous()
        torch.cuda.synchronize()
        d = geometry.Image(core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(depth)))
        c = geometry.Image(core.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(rgb)))
        k = core.Tensor(intrinsic, dtype=core.float64)
        t = core.Tensor(world_to_camera, dtype=core.float64)
        blocks = self.grid.compute_unique_block_coordinates(d, k, t, 1.0, self.max_depth, self.truncation_multiplier)
        if not blocks.shape[0]:
            return False
        table = self.grid.hashmap()
        _, existing = table.find(blocks)
        new_blocks = blocks.shape[0] - int(existing.to(core.int64).sum().item())
        if table.size() + new_blocks > self.block_count:
            raise RuntimeError("BLOCKED_RESOURCE: CUDA TSDF exceeds the declared voxel block cap")
        self.grid.integrate(blocks, d, c, k, k, t, 1.0, self.max_depth, self.truncation_multiplier)
        torch.cuda.synchronize()
        return True

    def extract(self):
        surface = self.grid.extract_triangle_mesh(weight_threshold=1.0)
        if surface.device != self.device:
            raise RuntimeError("TSDF extraction did not return a CUDA triangle mesh")
        if surface.is_empty() or "indices" not in surface.triangle or not len(surface.triangle.indices):
            raise ValueError("CUDA TSDF returned an empty triangle mesh")
        surface.compute_vertex_normals()
        return surface.cpu().to_legacy()


def validate_triangles(mesh):
    vertices = np.asarray(mesh.vertices)
    faces = np.asarray(mesh.triangles)
    if (not len(vertices) or not len(faces) or not np.isfinite(vertices).all()
            or faces.min() < 0 or faces.max() >= len(vertices)):
        raise ValueError("TSDF triangle mesh has empty or invalid vertex/face arrays")
    edges_a = vertices[faces[:, 1]] - vertices[faces[:, 0]]
    edges_b = vertices[faces[:, 2]] - vertices[faces[:, 0]]
    return (np.cross(edges_a, edges_b) == 0).all(1)


def export_mesh(run: Path, output: Path, voxel_size: float, max_depth: float, block_count: int):
    import torch

    if not (math.isfinite(voxel_size) and voxel_size > 0 and math.isfinite(max_depth)
            and max_depth > 0 and block_count > 0):
        raise ValueError("TSDF voxel size, maximum depth and block cap must be positive")
    environment = initialize()
    o3d, device = require_open3d_cuda()

    from gaussian_renderer import render
    from scene.gaussian_model import GaussianModel
    from .data import SceneAdapter
    from .geometry import valid_geometry

    config = read_json(run / "resolved_config.json")
    result = read_json(run / "training_result.json")
    active = read_json(run / "checkpoints/latest.json")
    iteration = active["iteration"]
    ply = run / "point_cloud" / f"iteration_{iteration:06d}" / "point_cloud.ply"
    if result["checkpoint_sha256"] != active["sha256"] or sha256(ply) != result["export"]["sha256"]:
        raise ValueError("Mesh input disagrees with the verified PGSR checkpoint and PLY")
    staging = staging_directory(output)
    data = SceneAdapter(config, staging)
    if data.identity != result["dataset_identity"]:
        raise ValueError("Mesh input scene differs from the training scene")

    model = GaussianModel(config["sh_degree"])
    model.load_ply(str(ply))
    model.active_sh_degree = result["export"]["active_sh_degree"]
    model.use_app = False
    pipe = SimpleNamespace(convert_SHs_python=False, compute_cov3D_python=False, debug=False)
    bg = torch.full((3,), float(config["white_background"]), device="cuda:0")
    volume = CudaVolume(o3d, device, voxel_size, max_depth, block_count)
    views = []
    angle_threshold = math.cos(math.radians(80))
    started = time.monotonic()
    with torch.no_grad():
        for camera in data.train:
            package = render(camera, model, pipe, bg, app_model=None,
                             return_plane=True, return_depth_normal=True)
            plane = package["plane_depth"].squeeze(0)
            valid = valid_geometry(package, camera, config["depth_epsilon"]) & (plane < max_depth)
            normal = package["depth_normal"].permute(1, 2, 0)
            rays = torch.nn.functional.normalize(camera.get_rays(), dim=-1)
            cosine = (rays * torch.nn.functional.normalize(normal, dim=-1)).sum(-1).abs()
            valid &= torch.isfinite(cosine) & (cosine >= angle_threshold)
            depth = torch.where(valid, plane, 0).to(torch.float32)
            rgb = package["render"].permute(1, 2, 0).clamp(0, 1).to(torch.float32)
            pixels = int(valid.sum())
            integrated = pixels > 0 and volume.integrate(
                depth, rgb, camera.get_k().cpu().numpy(), camera.world_view_transform.T.cpu().numpy())
            views.append({"image_id": camera.image_id, "valid_pixels": pixels, "integrated": integrated})
            del package, plane, normal, rays, cosine, depth, rgb
        integrated = sum(view["integrated"] for view in views)
        if not integrated:
            raise ValueError("No frozen train views contributed to CUDA TSDF")
        mesh = volume.extract()
    blocks = volume.grid.hashmap().size()
    del volume, model

    zero_area = validate_triangles(mesh)
    raw_sha256 = None
    if zero_area.any():
        raw_path = staging / "mesh_raw.ply"
        if not o3d.io.write_triangle_mesh(str(raw_path), mesh) or raw_path.stat().st_size == 0:
            raise RuntimeError("Failed to preserve the raw TSDF mesh before removing zero-area faces")
        raw_sha256 = sha256(raw_path)
        mesh.remove_triangles_by_mask(zero_area.tolist())
        mesh.remove_unreferenced_vertices()
        mesh.compute_vertex_normals()

    target = staging / "mesh.ply"
    if not o3d.io.write_triangle_mesh(str(target), mesh) or not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError("Failed to write the TSDF triangle PLY")
    reopened = o3d.io.read_triangle_mesh(str(target))
    vertices, faces = np.asarray(reopened.vertices), np.asarray(reopened.triangles)
    if (validate_triangles(reopened).any() or len(vertices) != len(mesh.vertices)
            or len(faces) != len(mesh.triangles) or not reopened.has_vertex_normals()
            or not np.isfinite(np.asarray(reopened.vertex_normals)).all()):
        raise ValueError("Invalid or empty triangle PLY after reopen")
    del mesh
    _, components, areas = reopened.cluster_connected_triangles()
    boundary_free = reopened.is_edge_manifold(allow_boundary_edges=False)
    report = {
        "status": "SUCCESS", "backend": "Open3D CUDA:0 tensor TSDF", "open3d": o3d.__version__,
        "checkpoint_sha256": active["sha256"], "gaussian_ply_sha256": result["export"]["sha256"],
        "iteration": iteration, "training_status": result["status"],
        "training_complete": iteration == config["iterations"], "variant": config["variant"],
        "dataset_identity": data.identity, "vertices": len(vertices), "faces": len(faces),
        "watertight": bool(boundary_free and reopened.is_watertight()),
        "edge_manifold_with_boundary": bool(reopened.is_edge_manifold()),
        "components": len(components), "largest_component_faces": int(max(components)),
        "total_surface_area": float(sum(areas)),
        "bounds": {"min": vertices.min(0).tolist(), "max": vertices.max(0).tolist()},
        "mesh_sha256": sha256(target), "mesh_size_bytes": target.stat().st_size,
        "cleanup_policy": "Zero-area faces and resulting unreferenced vertices only",
        "removed_zero_area_faces": int(zero_area.sum()), "raw_mesh_sha256": raw_sha256,
        "voxel_size": voxel_size, "truncation_distance": 4 * voxel_size, "depth_max": max_depth,
        "voxel_blocks": blocks, "voxel_block_cap": block_count, "integrated_train_views": integrated,
        "views": views, "units": "Prepared monocular SfM units with no GT alignment",
        "projection": "Positive axial Z, export-resolution K and world-to-camera Tcw",
        "chamfer_distance": None, "f_score": None,
        "extraction_seconds": time.monotonic() - started, "environment": environment,
    }
    write_json(staging / "mesh_metrics.json", report)
    staging.rename(output)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--voxel-size", type=float, default=0.01)
    parser.add_argument("--max-depth", type=float, default=5.0)
    parser.add_argument("--block-count", type=int, default=30000)
    args = parser.parse_args()
    report = export_mesh(args.run, args.output, args.voxel_size, args.max_depth, args.block_count)
    print({key: report[key] for key in ("status", "vertices", "faces", "components", "mesh_sha256")})


if __name__ == "__main__":
    main()
