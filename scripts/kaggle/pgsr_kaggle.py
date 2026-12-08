"""Run commit-pinned PGSR training, recovery, evaluation and optional meshing on Kaggle."""
import argparse
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

from src.common.io import fingerprint, read_json, sha256, write_json
from .pgsr_inputs import bind_scene, copy_history, copy_pointer, has_scene, resume_source, stage_resume

ROOT = Path(__file__).resolve().parents[2]
SCENES = read_json(ROOT / "configs/training/pgsr_kaggle_scenes.json")
VARIANTS = {
    "b2_baseline": "museum/pgsr_research_quality.yaml",
    "pgsr_tuned": "pgsr_tuned_v1.yaml",
    **{f"ours_v0_ablation_a{index}": f"pgsr_ours_v0_ablation_a{index}.yaml" for index in range(6)},
}
VARIANTS["ours_v0_full"] = VARIANTS["ours_v0_ablation_a4"]
ALLOCATOR = "backend:native,garbage_collection_threshold:0.65,max_split_size_mb:128"
SESSION_SECONDS = 8 * 3600
EXPORT_RESERVE = 45 * 60
B0_REF = "414b553ef1d3032ea634b7b7a1d121173f36592c"
MATPLOTLIB = "matplotlib==3.10.9"
OPEN3D = "open3d==0.19.0"
CUDA_BOOTSTRAP = (
    "import runpy, sys, torch\n"
    "torch.cuda.set_per_process_memory_fraction(1.0, device=0)\n"
    "module = sys.argv.pop(1)\n"
    "runpy.run_module(module, run_name='__main__', alter_sys=True)\n"
)


def run_command(command, deadline):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("The session deadline was reached before this stage could start")
    subprocess.run([str(part) for part in command], cwd=ROOT, check=True, timeout=remaining)


def cuda_command(module, *args):
    return [sys.executable, "-u", "-c", CUDA_BOOTSTRAP, module, *args]


def fetch_ssim_reference(deadline):
    reference = ROOT / "external/gaussian-splatting"
    if not reference.exists():
        reference.mkdir(parents=True)
        run_command(["git", "-C", reference, "init", "-q"], deadline)
        run_command(["git", "-C", reference, "fetch", "-q", "--depth=1", "--no-tags",
                     "https://github.com/graphdeco-inria/gaussian-splatting.git", B0_REF], deadline)
        run_command(["git", "-C", reference, "checkout", "-q", "--detach", B0_REF], deadline)
    revision = subprocess.check_output(["git", "-C", reference, "rev-parse", "HEAD"], text=True).strip()
    if revision != B0_REF:
        raise ValueError("B0 SSIM source revision differs from the pinned PNG evaluator reference")


def publish_summary(output: Path, summary: dict) -> None:
    for name in ("run_summary.json", "summary.json"):
        write_json(output / name, summary)
    print(json.dumps(summary, indent=2, allow_nan=False), flush=True)


def process_run(args, deadline):
    from src.pgsr.config import load
    from src.pgsr.runner import identity_for

    output = args.output
    pin = SCENES[args.scene]
    dataset_path = Path("datasets/kaggle/pgsr") / pin["dataset_id"]
    package, readiness = bind_scene(args.input_root, ROOT / ".tools/pgsr_scene", ROOT / dataset_path, pin)
    for name in ("scene.json", "metrics.json"):
        shutil.copyfile(package / name, output / name)
    write_json(output / "scene_verification.json", {**pin, "readiness": readiness})

    profile = load(ROOT / "configs/training" / VARIANTS[args.variant])
    profile.update(dataset=dataset_path.as_posix(), output_root="outputs/kaggle/B2_PGSR",
                   checkpoint_interval=3000)
    config_path = output / "resolved_config.json"
    write_json(config_path, profile)
    identity = identity_for(profile, {"metadata": sha256(ROOT / dataset_path / "metadata.json"),
                                      "split": pin["split_hash"]})
    request = {"schema": "pgsr-kaggle-run-v1", "scene": args.scene, "variant": args.variant,
               "code_commit_sha": args.code_commit, "dataset_id": pin["dataset_id"],
               "video_sha256": pin["video_sha256"], "scene_receipt_sha256": pin["receipt_sha256"],
               "split_hash": pin["split_hash"], "config_sha256": fingerprint(profile)}
    write_json(output / "training_input.json", request)
    write_json(output / "identity.json", identity)

    run = ROOT / profile["output_root"] / "run"
    previous = resume_source(args.input_root, request, profile["iterations"]) if args.auto_resume else None
    resumed = stage_resume(previous, run, identity, profile) if previous else None
    train_cutoff = deadline - EXPORT_RESERVE
    runner = ["--config", config_path, "--run", run]
    summary = {**request, "status": "FAILED", "target_iterations": profile["iterations"],
               "iteration": None, "training_complete": False,
               "resume": {"iteration": resumed["iteration"], "sha256": resumed["sha256"]} if resumed else None,
               "stages": {}}

    def stage(name, operation):
        print(f"Running {name}", flush=True)
        try:
            value = operation()
        except (Exception, KeyboardInterrupt) as exc:
            summary["stages"][name] = {"status": "FAILED", "error": str(exc)}
            print(f"{name} failed ({exc})", flush=True)
            return False
        summary["stages"][name] = {"status": "SUCCESS", **(value or {})}
        return True

    def train():
        if resumed and resumed["iteration"] == profile["iterations"]:
            return {"status": "REUSED_COMPLETED_CHECKPOINT"}
        if time.monotonic() >= train_cutoff:
            if resumed:
                return {"status": "POSTPROCESS_ONLY_SESSION_BUDGET"}
            raise TimeoutError("No training time remains before the reserved export window")
        command = cuda_command("src.pgsr.runner", *runner, "--training-deadline", train_cutoff, "--keep-checkpoints")
        if resumed:
            command.append("--resume")
        run_command(command, train_cutoff + 10 * 60)

    def publish_checkpoint():
        latest = copy_pointer(run, output, identity)
        summary.update(iteration=latest["iteration"], checkpoint_sha256=latest["sha256"],
                       gaussians=latest["validation"]["gaussians"],
                       training_complete=latest["iteration"] == profile["iterations"])
        if (run / "run_manifest.json").is_file():
            manifest_path = run / "run_manifest.json"
            manifest = read_json(manifest_path)
            if summary["stages"]["training"]["status"] == "FAILED" and manifest["status"] in ("INITIALIZING", "TRAINING"):
                manifest["status"] = "INTERRUPTED"
                write_json(manifest_path, manifest)
            summary["training_status"] = manifest["status"]
            shutil.copyfile(run / "run_manifest.json", output / "run_manifest.json")
        if (run / "failure.json").is_file():
            shutil.copyfile(run / "failure.json", output / "training_failure.json")
        return {"sha256": latest["sha256"]}

    def publish_history():
        copy_history(run, output, summary["iteration"])
        if (run / "checkpoints/best.json").is_file():
            best = copy_pointer(run, output, identity, "best.json")
            summary["best_validation"] = {key: best[key] for key in ("iteration", "sha256", "mean_val_psnr")}
        final_val = output / "validation" / f"iteration_{summary['iteration']:06d}.json"
        if final_val.is_file():
            summary["latest_validation"] = read_json(final_val)["mean"]
        for receipt in sorted(run.glob("anchors/*/manifest.json")):
            shutil.copytree(receipt.parent, output / "anchors" / receipt.parent.name)
        for receipt in run.glob("resume_*.json"):
            shutil.copyfile(receipt, output / receipt.name)

    def export_ply():
        run_command(cuda_command("src.pgsr.runner", *runner, "--stage", "export"), deadline - 15 * 60)
        result_path = run / "training_result.json"
        result = read_json(result_path)
        folder = f"iteration_{summary['iteration']:06d}"
        target = output / "point_cloud" / folder
        shutil.copytree(run / "point_cloud" / folder, target)
        digest = sha256(target / "point_cloud.ply")
        if digest != result["export"]["sha256"]:
            raise ValueError("Published Gaussian PLY checksum mismatch")
        summary["gaussian_ply_sha256"] = digest
        summary["training_status"] = result["status"]
        summary["peak_reserved_vram_bytes"] = result.get("memory", {}).get("peak_reserved_bytes")
        summary["peak_allocated_vram_bytes"] = result.get("memory", {}).get("peak_allocated_bytes")
        shutil.copyfile(result_path, output / result_path.name)

    def evaluate():
        try:
            run_command(cuda_command("src.pgsr.runner", *runner, "--stage", "evaluate", "--rgb-only"),
                        deadline - 5 * 60)
            run_command(cuda_command("scripts.pgsr.score_png", "--run", run, "--comparisons"), deadline - 5 * 60)
        finally:
            if (run / "evaluation").is_dir():
                shutil.copytree(run / "evaluation", output / "evaluation")
        metrics = read_json(run / "evaluation/rendering_metrics_png.json")
        if metrics["checkpoint_sha256"] != summary["checkpoint_sha256"]:
            raise ValueError("PNG metrics disagree with the active checkpoint")
        summary["held_out_rgb"] = {"views": metrics["count"], **metrics["mean"]}
        point_folder = output / "point_cloud" / f"iteration_{summary['iteration']:06d}"
        validation = read_json(point_folder / "validation.json")
        reload_report = read_json(run / "evaluation/reload_validation.json")
        write_json(point_folder / "validation.json", {**validation, "status": reload_report["status"],
                   "ply_reload_max_abs_errors": reload_report["max_abs_errors"]})

    def losses():
        run_command([sys.executable, "-u", "-m", "scripts.kaggle.loss_report",
                     output / "training.jsonl", output / "losses"], deadline - 60)

    def mesh():
        run_command([sys.executable, "-m", "pip", "install", OPEN3D], deadline - 60)
        run_command(cuda_command("src.pgsr.mesh", "--run", run, "--output", output / "mesh"), deadline - 60)
        receipt = output / "mesh/mesh_metrics.json"
        metrics = read_json(receipt)
        metrics.update(scene=args.scene, video_sha256=pin["video_sha256"], split_hash=pin["split_hash"],
                       scene_receipt_sha256=pin["receipt_sha256"],
                       world_normalization=read_json(ROOT / dataset_path / "normalization.json"))
        write_json(receipt, metrics)
        summary["mesh"] = {key: metrics[key] for key in (
            "vertices", "faces", "components", "watertight", "integrated_train_views", "mesh_sha256", "bounds"
        )}

    try:
        stage("training", train)
    finally:
        if (run / "checkpoints/latest.json").is_file():
            checkpoint_ok = stage("checkpoint", publish_checkpoint)
            if checkpoint_ok:
                # Evaluation takes precedence over visualization and meshing in the reserved window.
                ply_ok = stage("gaussian_export", export_ply)
                if ply_ok:
                    stage("evaluation", evaluate)
                stage("history", publish_history)
                if (output / "training.jsonl").is_file():
                    stage("loss_report", losses)
                if not args.mesh:
                    summary["stages"]["mesh"] = {"status": "DISABLED"}
                elif not ply_ok:
                    summary["stages"]["mesh"] = {"status": "SKIPPED_GAUSSIAN_EXPORT_FAILED"}
                elif deadline - time.monotonic() < 12 * 60:
                    summary["stages"]["mesh"] = {"status": "SKIPPED_SESSION_BUDGET"}
                elif not stage("mesh", mesh):
                    write_json(output / "mesh/mesh_metrics.json", {**summary["stages"]["mesh"],
                               "checkpoint_sha256": summary["checkpoint_sha256"],
                               "iteration": summary["iteration"], "training_status": summary["training_status"]})
        else:
            summary["stages"]["checkpoint"] = {"status": "FAILED", "error": "No verified checkpoint was published"}
        failures = [name for name, report in summary["stages"].items() if report["status"] == "FAILED"]
        if not failures:
            summary["status"] = "SUCCESS" if summary["training_complete"] else "PARTIAL_SESSION_BUDGET"
        publish_summary(output, summary)
    if failures:
        reason = f"PGSR stage failures in {', '.join(failures)}. See {output / 'run_summary.json'}"
        if summary["iteration"] is None:
            raise RuntimeError(reason)
        # Allow Kaggle to publish the verified checkpoint and any successful stages.
        print(reason, file=sys.stderr, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", choices=SCENES, required=True)
    parser.add_argument("--variant", choices=VARIANTS, required=True)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--mesh", action="store_true")
    parser.add_argument("--auto-resume", action="store_true")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--output", type=Path, default=Path("/kaggle/working/output"))
    parser.add_argument("--session-start", type=float, default=time.monotonic())
    parser.add_argument("--session-seconds", type=float, default=SESSION_SECONDS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if not math.isfinite(args.session_seconds) or not EXPORT_RESERVE < args.session_seconds <= 11 * 3600:
        parser.error("The Kaggle session budget must leave 45 minutes for export and be at most 11 hours")
    args.output = args.output.resolve()
    deadline = args.session_start + args.session_seconds
    if args.worker:
        process_run(args, deadline)
        return

    args.output.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES="0", PYTORCH_CUDA_ALLOC_CONF=ALLOCATOR,
                      PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1")
    write_json(args.output / "runtime_policy.json", {
        "device": "cuda:0", "allow_cpu_fallback": False, "pytorch_cuda_alloc_conf": ALLOCATOR,
        "per_process_memory_fraction": 1.0, "session_seconds": args.session_seconds,
        "postprocessing_reserve_seconds": EXPORT_RESERVE, "checkpoint_interval": 3000,
        "start_mesh_with_at_least_seconds": 12 * 60,
    })
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
        if revision != args.code_commit:
            raise ValueError("Checked-out PGSR source differs from the pinned code commit")
        if not has_scene(args.input_root, SCENES[args.scene]):
            raise FileNotFoundError(f"Attach {SCENES[args.scene]['slug']} in Kaggle Add Input")
        setup_deadline = deadline - EXPORT_RESERVE
        run_command(["bash", ROOT / "scripts/kaggle_pgsr/setup_linux.sh"], setup_deadline)
        python = ROOT / ".tools/pgsr_env/bin/python"
        run_command([python, "-m", "pip", "install", MATPLOTLIB], setup_deadline)
        probe = (
            "from src.pgsr.native import initialize; "
            "from src.common.io import write_json; from pathlib import Path; import sys, torch; "
            "environment = initialize(); torch.cuda.set_per_process_memory_fraction(1.0, device=0); "
            "value = (torch.ones(2, device='cuda:0') * 3).sum().item(); assert value == 6; "
            "write_json(Path(sys.argv[1]), dict(environment, cuda_tensor_probe=value, code_commit_sha=sys.argv[2]))"
        )
        run_command([python, "-c", probe, args.output / "environment.json", revision], setup_deadline)
        fetch_ssim_reference(setup_deadline)
        # Forward the parent's monotonic start explicitly for direct CLI invocations.
        run_command([python, "-u", "-m", "scripts.kaggle.pgsr_kaggle", *sys.argv[1:],
                     "--session-start", args.session_start, "--worker"], deadline)
    except (Exception, KeyboardInterrupt) as exc:
        if not (args.output / "run_summary.json").is_file():
            publish_summary(args.output, {"status": "FAILED", "scene": args.scene,
                            "variant": args.variant, "code_commit_sha": args.code_commit, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
