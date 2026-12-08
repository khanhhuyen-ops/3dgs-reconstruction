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
from scripts.kaggle.pgsr_inputs import resume_source, unpack_scene
from src.common.io import read_json, sha256, write_json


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


@pytest.mark.parametrize("fail_training", [False, True])
def test_partial_checkpoint_reaches_png_scoring_even_if_training_exits_nonzero(tmp_path, monkeypatch, fail_training):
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
    status = "BLOCKED_RESOURCE" if fail_training else "PARTIAL_SESSION_BUDGET"

    def fake_subprocess(command, _deadline):
        module = command[4]
        pts = run / "point_cloud/iteration_018000"
        if module == "src.pgsr.runner" and "--stage" not in command:
            calls.append("train")
            write_json(run / "checkpoints/latest.json", pointer)
            write_json(run / "run_manifest.json", {"status": status})
            if fail_training:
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
            write_json(run / "evaluation/rendering_metrics_png.json", {
                "checkpoint_sha256": pointer["sha256"], "training_status": status,
                "count": 20, "mean": {"psnr": 15.0, "ssim": 0.5, "lpips": 0.3},
            })

    monkeypatch.setattr(workflow, "bind_scene", fake_bind_scene)
    monkeypatch.setattr(workflow, "copy_pointer", fake_copy_pointer)
    monkeypatch.setattr(workflow, "run_command", fake_subprocess)
    args = SimpleNamespace(output=output, input_root=tmp_path, scene="museum", variant="b2_baseline",
                           code_commit="a" * 40, auto_resume=False, mesh=False)
    workflow.process_run(args, time.monotonic() + 3600)
    assert calls == ["train", "export", "evaluate", "score_png"]
    summary = read_json(output / "run_summary.json")
    assert summary["status"] == ("FAILED" if fail_training else "PARTIAL_SESSION_BUDGET")
    assert summary["training_status"] == status
    assert summary["iteration"] == pointer["iteration"] and summary["training_complete"] is False
    assert summary["held_out_rgb"]["views"] == 20
    assert read_json(output / "evaluation/rendering_metrics_png.json")["training_status"] == status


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
