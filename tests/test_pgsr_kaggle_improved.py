"""The one-click Kaggle workflow preserves actual checkpoint status through postprocessing."""
import json
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace
import zipfile

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.kaggle import pgsr_kaggle as workflow
from scripts.kaggle.build_pgsr_improved_notebook import notebook
from scripts.kaggle.loss_report import export as export_losses
from scripts.kaggle.pgsr_diagnostics import LoggedCommandError, StageDiagnostics, run_logged
from scripts.kaggle.pgsr_inputs import resume_source, unpack_scene
from src.common.io import fingerprint, read_json, sha256, write_json
from src.pgsr.config import load


def test_loss_report_prints_sampled_phases_and_retains_missing_values(tmp_path):
    pytest.importorskip("matplotlib")
    config = load(ROOT / "configs/training/pgsr_ours_v0_ablation_a4.yaml")
    history = tmp_path / "training.jsonl"
    with history.open("w", encoding="utf-8") as stream:
        for iteration, raw_anchor, weight in ((7000, 0, 0), (7100, 0.2, 0.0025),
                                               (8000, 0.3, 0.025), (9000, 0.1, 0.05)):
            weighted_anchor = raw_anchor * weight
            stream.write(json.dumps({"iteration": iteration, "losses": {
                "total": 0.1 + weighted_anchor,
                "raw": {"rgb": 0.1, "anchor": raw_anchor},
                "weighted": {"rgb": 0.1, "anchor": weighted_anchor},
                "coefficients": {"rgb": 1.0, "anchor": weight},
                "photometric": {"l1_selected": 0.08, "l1_appearance": 0.08 if iteration < 8000 else None},
                "coverage": {"anchor_active_pixels": 5 if weight else 0},
            }}) + "\n")

    destination = tmp_path / "losses"
    report = export_losses(history, destination, config=config, scope="verified-checkpoint",
                           training_status="PARTIAL_SESSION_BUDGET", checkpoint_iteration=9100)
    assert report["observations"] == 4 and report["last_iteration"] == 9000
    assert [(phase["first_iteration"], phase["last_iteration"]) for phase in report["phases"]] == [
        (7000, 7000), (7100, 8000), (9000, 9000)
    ]
    ramp = report["phases"][1]
    assert "anchor ramp" in ramp["phase"]
    assert ramp["components"]["anchor"]["raw"]["mean"] == pytest.approx(0.25)
    assert ramp["components"]["anchor"]["weighted"]["mean"] == pytest.approx(0.004)
    assert ramp["photometric"]["l1_appearance"] == {"mean": 0.08, "observations": 1, "last": None}
    assert report["phases"][0]["coverage"]["anchor_active_pixels"]["last"] == 0
    text = (destination / "loss_report.txt").read_text(encoding="utf-8")
    assert "PARTIAL_SESSION_BUDGET" in text and "NOT RECORDED" in text and "Weighted mean" in text
    assert (destination / "loss_curves.png").stat().st_size > 0
    with pytest.raises(ValueError, match="beyond the verified checkpoint"):
        export_losses(history, tmp_path / "invalid", config=config,
                      scope="verified-checkpoint", checkpoint_iteration=8000)


def test_resolved_json_preserves_geometry_parameters_and_checkpoint_fingerprint(tmp_path):
    config = load(ROOT / "configs/training/pgsr_ours_v0_ablation_a4.yaml")
    path = tmp_path / "resolved_config.json"
    write_json(path, config)
    assert "1e-06" in path.read_text(encoding="utf-8")
    restored = load(path)
    for key in ("depth_epsilon", "normal_epsilon", "ncc_variance_epsilon"):
        assert type(restored[key]) is float
    assert fingerprint(restored) == fingerprint(config)
    write_json(path, {**config, "depth_epsilon": "1e-06"})
    with pytest.raises(ValueError, match=r"depth_epsilon.*'1e-06'"):
        load(path)


def test_failed_child_preserves_specific_error_exit_code_and_transcript(tmp_path, capsys):
    diagnostics = StageDiagnostics(tmp_path)
    script = "import sys; print('step 7000', flush=True); raise TypeError('invalid depth tolerance')"
    with pytest.raises(LoggedCommandError, match="TypeError: invalid depth tolerance"):
        with diagnostics.stage("training"):
            run_logged([sys.executable, "-B", "-c", script], tmp_path, 10, diagnostics.log("training"))

    receipt = read_json(tmp_path / "diagnostics/training.json")
    assert receipt["status"] == "FAILED"
    assert receipt["exit_code"] == 1
    assert "TypeError: invalid depth tolerance" in receipt["error"]
    assert "TypeError: invalid depth tolerance" in receipt["output_tail"][-1]
    log = (tmp_path / receipt["log"]).read_text(encoding="utf-8")
    assert "step 7000" in log and "TypeError: invalid depth tolerance" in log
    assert "[training] FAILED" in capsys.readouterr().out


def test_resume_selects_latest_exact_request_and_rejects_ambiguous_latest(tmp_path):
    request = {"scene": "museum", "variant": "ours_v0_full", "commit": "a" * 40}

    def prior(name, iteration, digest, input_data):
        root = tmp_path / name
        write_json(root / "training_input.json", input_data)
        write_json(root / "checkpoints/latest.json", {"iteration": iteration, "sha256": digest})
        return root

    prior("older", 1000, "1", request)
    newest = prior("same-workflow", 20000, "2", request)
    prior("other-commit", 30000, "3", {**request, "commit": "b" * 40})
    prior("other-variant", 30000, "4", {**request, "variant": "pgsr_tuned"})
    assert resume_source(tmp_path, request, 30000) == newest
    prior("conflicting-workflow", 20000, "5", request)
    with pytest.raises(ValueError, match="disagree"):
        resume_source(tmp_path, request, 30000)


def test_scene_archive_rejects_traversal_before_extraction(tmp_path):
    archive = tmp_path / "scene.bundle"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("scene.json", "{}")
        bundle.writestr("scene/dataset/../../unexpected.txt", "outside the scene")
    with pytest.raises(ValueError, match="Unsafe"):
        unpack_scene(archive, tmp_path / "scene", "dataset")
    assert not (tmp_path / "scene").exists()


@pytest.mark.parametrize("failure", [None, "training", "checkpoint", "png_scoring"])
def test_partial_checkpoint_diagnostics_and_postprocessing(tmp_path, monkeypatch, failure):
    project = tmp_path / "project"
    package = tmp_path / "package"
    output = tmp_path / "output"
    output.mkdir()
    run = project / "outputs/kaggle/B2_PGSR/run"
    pin = workflow.SCENES["museum"]
    cfg_relative = Path("configs/training") / workflow.VARIANTS["b2_baseline"]
    (project / cfg_relative).parent.mkdir(parents=True)
    shutil.copyfile(ROOT / cfg_relative, project / cfg_relative)
    write_json(package / "scene.json", pin)
    write_json(package / "metrics.json", {})
    monkeypatch.setattr(workflow, "ROOT", project)

    def fake_bind_scene(_root, _scratch, target, _pin):
        write_json(target / "metadata.json", {})
        return package, {"status": "SUCCESS"}

    pointer = {"iteration": 18000, "sha256": "a" * 64, "validation": {"gaussians": 16000}}

    def fake_copy_pointer(_source, destination, _identity):
        write_json(destination / "checkpoints/latest.json", pointer)
        return pointer

    calls = []
    training_failed = failure in ("training", "checkpoint")
    status = "BLOCKED_RESOURCE" if training_failed else "PARTIAL_SESSION_BUDGET"

    def fake_subprocess(command, _deadline, *, log=None):
        if command[2:4] == ["-m", "scripts.kaggle.loss_report"]:
            calls.append("loss_report")
            assert command[command.index("--scope") + 1] == "training-attempt"
            write_json(command[5] / "loss_summary.json", {
                "scope": "training-attempt", "observations": 1, "first_iteration": 7000, "last_iteration": 7000,
            })
            return
        module = command[4]
        pts = run / "point_cloud/iteration_018000"
        if module == "src.pgsr.runner" and "--stage" not in command:
            calls.append("train")
            write_json(run / "checkpoints/latest.json", pointer)
            write_json(run / "run_manifest.json", {"status": status})
            if training_failed:
                write_json(run / "failure.json", {"reason": "Geometry activation failed",
                                                    "iteration_in_progress": 7001})
                if failure == "checkpoint":
                    write_json(run / "identity.json", {**read_json(output / "identity.json"), "config": "different"})
                    (run / "training.jsonl").write_text('{"iteration":7000}\n', encoding="utf-8")
                raise RuntimeError("CUDA resource stop after checkpoint publication")
        elif module == "src.pgsr.runner" and command[-1] == "export":
            calls.append("export")
            ply = pts / "point_cloud.ply"
            pts.mkdir(parents=True)
            ply.write_bytes(b"test fixture")
            write_json(pts / "validation.json", {})
            write_json(run / "training_result.json", {"export": {"sha256": sha256(ply)}, "status": status})
        elif module == "src.pgsr.runner" and "--rgb-only" in command:
            calls.append("evaluate")
            write_json(run / "evaluation/reload_validation.json", {"status": "SUCCESS", "max_abs_errors": {}})
        else:
            assert module == "scripts.pgsr.score_png"
            calls.append("score_png")
            if failure == "png_scoring":
                raise RuntimeError("PNG parity failed for image 41")
            write_json(run / "evaluation/rendering_metrics_png.json", {
                "checkpoint_sha256": pointer["sha256"], "training_status": status,
                "count": 20, "mean": {"psnr": 15.0, "ssim": 0.5, "lpips": 0.3},
            })

    monkeypatch.setattr(workflow, "bind_scene", fake_bind_scene)
    monkeypatch.setattr(workflow, "copy_pointer", fake_copy_pointer)
    monkeypatch.setattr(workflow, "run_command", fake_subprocess)
    args = SimpleNamespace(output=output, input_root=tmp_path, scene="museum", variant="b2_baseline",
                           code_commit="a" * 40, auto_resume=False, mesh=False)
    if failure == "checkpoint":
        with pytest.raises(RuntimeError, match="checkpoint"):
            workflow.process_run(args, time.monotonic() + 3600)
        summary = read_json(output / "run_summary.json")
        assert calls == ["train", "loss_report"]
        assert summary["iteration"] is None
        assert "identity mismatch" in summary["stages"]["checkpoint"]["error"]
        assert summary["stages"]["evaluation"]["status"] == "SKIPPED"
        assert summary["training_failure"]["iteration_in_progress"] == 7001
        assert summary["training_loss_report"]["scope"] == "training-attempt"
        assert (output / "training_failure.json").is_file()
        assert (output / "diagnostics/training_attempt.jsonl").is_file()
        return

    workflow.process_run(args, time.monotonic() + 3600)
    assert calls == ["train", "export", "evaluate", "score_png"]
    summary = read_json(output / "run_summary.json")
    assert summary["status"] == ("FAILED" if failure else "PARTIAL_SESSION_BUDGET")
    assert summary["training_status"] == status
    assert summary["iteration"] == pointer["iteration"] and summary["training_complete"] is False
    if failure == "png_scoring":
        assert summary["stages"]["evaluation"]["status"] == "SUCCESS"
        assert summary["stages"]["png_scoring"]["error"] == "PNG parity failed for image 41"
        assert (output / "evaluation/reload_validation.json").is_file()
        return
    assert summary["held_out_rgb"]["views"] == 20
    assert read_json(output / "evaluation/rendering_metrics_png.json")["training_status"] == status


def test_bootstrap_failure_reports_later_stages_as_skipped(tmp_path, monkeypatch):
    output = tmp_path / "output"
    revision = "f" * 40
    monkeypatch.setattr(sys, "argv", ["pgsr", "--scene", "museum", "--variant", "ours_v0_full",
                                   "--code-commit", revision, "--output", str(output)])
    monkeypatch.setattr(workflow.subprocess, "check_output", lambda *args, **kwargs: revision)
    monkeypatch.setattr(workflow, "has_scene", lambda *args: True)

    def failed_setup(*args, **kwargs):
        raise RuntimeError("Pinned CUDA compiler failed")

    monkeypatch.setattr(workflow, "run_command", failed_setup)
    with pytest.raises(RuntimeError, match="Pinned CUDA compiler failed"):
        workflow.main()
    summary = read_json(output / "run_summary.json")
    assert summary["stages"]["environment_setup"]["error"] == "Pinned CUDA compiler failed"
    assert summary["stages"]["training"] == {"status": "SKIPPED", "reason": "environment_setup failed"}
    assert "RuntimeError: Pinned CUDA compiler failed" in read_json(
        output / "diagnostics/environment_setup.json")["traceback"]


def test_generated_notebook_valid_and_deterministic():
    nbformat = pytest.importorskip("nbformat")
    commit = "690ee05b5a7f656e71eaa2a37c95c8982be77933"
    value = notebook(commit)
    nbformat.validate(nbformat.reads(json.dumps(value), as_version=4))
    assert notebook(commit) == value
    first_cell = "".join(value["cells"][0]["source"])
    assert f'CODE_COMMIT_SHA = "{commit}"' in first_cell
    assert 'SCENE = "museum"' in first_cell and 'VARIANT = "ours_v0_full"' in first_cell
    for cell in value["cells"]:
        if cell["cell_type"] == "code":
            assert cell["execution_count"] is None and not cell["outputs"]
            compile("".join(cell["source"]), cell["id"], "exec")
    with pytest.raises(ValueError, match="complete"):
        notebook("0" * 40)
