"""Phase 05 evidence, differentiability and zero-weight parity."""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.colmap import Image, Model, Point
from src.pgsr.anchors import add_objective, coefficient, confidence, depth_loss, extract
from src.pgsr.config import ANCHOR_DEFAULTS, load


def test_anchors_recompute_prepared_train_observations_and_drop_duplicate_tracks():
    train = [11, 22, 33]
    ids = [*train, 44, 55]
    intrinsics = np.array([[20.0, 0, 16], [0, 20.0, 16], [0, 0, 1]])
    cameras, images = {}, {}
    xyz = np.array([0.0, 0.0, 4.0])
    for offset, (iid, residual) in enumerate(zip(ids, [0.1, 0.8, -0.3, 12.0, -10.0])):
        tcw = np.eye(4)
        tcw[0, 3] = -0.5 * offset
        cameras[iid] = {"K": intrinsics, "Tcw": tcw, "width": 32, "height": 32}
        x = 16 - 2.5 * offset + residual
        observations = np.array([[x, 16], [16, 15], [16, 16], [16, 17]])
        images[iid] = Image(iid, np.array([1, 0, 0, 0]), tcw[:3, 3], iid, f"{iid}.png",
                            observations, np.array([101, 202, 202, 303]))

    points = {
        101: Point(101, xyz, np.zeros(3), 999, np.array([[iid, 0] for iid in ids])),
        202: Point(202, xyz, np.zeros(3), 0, np.array([[11, 1], [11, 2], [22, 1]])),
        303: Point(303, xyz, np.zeros(3), 0, np.array([[11, 3], [44, 3], [55, 3]])),
    }
    model = Model({}, images, points)
    arrays, summary = extract(model, cameras, train)
    assert summary == {"points": 1, "observations": 3, "images_with_anchors": 3, "duplicate_train_tracks_excluded": 1}
    assert arrays["point_id"].tolist() == [101]
    assert arrays["train_camera_count"].tolist() == [3]
    assert arrays["median_residual_px"] == pytest.approx([0.3])
    assert arrays["view_22"][0, 4:6] == pytest.approx([4.0, 0.8])
    angles = np.arctan(np.array([0.1, -1.7, -5.3]) / 20.0)
    expected_parallax = np.median([angles[0] - angles[1], angles[0] - angles[2], angles[1] - angles[2]])
    assert arrays["median_parallax_rad"] == pytest.approx([expected_parallax])
    assert "view_44" not in arrays and "view_55" not in arrays

    points[101] = replace(points[101], error=-100, track=np.array([[11, 0], [22, 0], [33, 0], [55, 9999]]))
    changed, _ = extract(model, {iid: cameras[iid] for iid in train}, train)
    assert arrays.keys() == changed.keys()
    assert all(np.array_equal(arrays[key], changed[key]) for key in arrays)


def test_confidence_monotonicity_ablation_distribution_and_schedule():
    length = np.array([2, 4, 8, 16, 32])
    residual = np.array([0.1, 0.3, 0.5, 2.0, 8.0])
    angle = np.array([0.01, 0.05, 0.3, 1.7, 2.0])
    score = lambda l, r, a, mode="full": confidence(l, r, a, 10, 2.0, mode, 42)
    assert np.all(np.diff(score(length, 1, 0.2)) >= 0)
    assert np.all(np.diff(score(6, residual, 0.2)) < 0)
    assert np.all(np.diff(score(6, 1, angle)) >= 0)
    full = score(length, residual, angle)
    assert all(0 <= value <= 1 for value in full)
    assert np.all(full <= score(length, residual, angle, "track"))
    assert np.all(score(length, residual, angle, "track") <= score(length, residual, angle, "error"))
    assert np.array_equal(score(length, residual, angle, "uniform"), np.ones(5))
    shuffled = score(length, residual, angle, "shuffled")
    assert np.array_equal(shuffled, score(length, residual, angle, "shuffled"))
    assert not np.array_equal(shuffled, full)
    assert np.array_equal(np.sort(shuffled), np.sort(full))
    assert [coefficient(ANCHOR_DEFAULTS, step) for step in (6999, 7000, 8000, 9000, 30000)] == [
        0, 0, 0.025, 0.05, 0.05
    ]


def test_guarded_bilinear_huber_log_depth_matches_finite_differences():
    torch = pytest.importorskip("torch")
    depth = torch.tensor([[1.2, 1.4, 2.0], [1.6, 1.8, 2.2]], dtype=torch.float64, requires_grad=True)
    valid = torch.ones_like(depth, dtype=torch.bool)
    anchors = torch.tensor([[0.3, 0.6, 1.5, 0.8], [1.4, 0.4, 1.2, 0.2]],
                           dtype=depth.dtype, requires_grad=True)
    assert torch.autograd.gradcheck(lambda value: depth_loss(value, valid, anchors, 0.1, 1e-6)[0], (depth,))
    loss, stats = depth_loss(depth, valid, anchors, 0.1, 1e-6, True)
    loss.backward()
    assert stats["anchor_active_observations"] == 2
    assert stats["anchor_active_pixels"] == 6
    assert stats["non_anchor_valid_pixels"] == 0
    assert torch.isfinite(depth.grad).all() and depth.grad.abs().sum() > 0
    assert anchors.grad is None


@pytest.mark.parametrize("observations", [
    [],
    [[0.5, 0.5, 2, 1], [0, 1, -1, 1], [0, 1, 2, 0], [2, 1, 2, 1], [float("nan"), 0, 1, 1]],
])
def test_empty_and_invalid_anchors_produce_a_connected_zero(observations):
    torch = pytest.importorskip("torch")
    depth = torch.tensor([[float("nan"), -0.1], [3.0, 4.0]], requires_grad=True)
    mask = torch.ones((2, 2), dtype=torch.bool)
    batch = torch.tensor(observations).reshape(-1, 4)
    loss, stats = depth_loss(depth, mask, batch, 0.1, 1e-6, True)
    assert loss.item() == 0 and stats["anchor_active_pixels"] == 0
    assert stats["anchor_mean_predicted_z"] is None and stats["non_anchor_mean_predicted_z"] == 3.5
    loss.backward()
    assert torch.equal(depth.grad, torch.zeros_like(depth))


def test_a0_preserves_baseline_options_and_the_exact_objective_graph():
    torch = pytest.importorskip("torch")
    config = ROOT / "configs/training"
    baseline = load(config / "museum/pgsr_research_quality.yaml")
    a0 = load(config / "pgsr_ours_v0_ablation_a0.yaml")
    assert "anchor" not in baseline
    assert a0["optimizer"] == baseline["optimizer"]
    assert a0["iterations"] == baseline["iterations"]
    value = torch.ones(3, requires_grad=True)
    loss = value.square().sum()
    original = loss, {"rgb": loss}, {"rgb": 1.0}, {}, {}
    hooked = add_objective(original, {}, None, None, a0["anchor"], 10_000, 1e-6, True)
    assert hooked[0] is loss and hooked[1]["rgb"] is original[1]["rgb"]
    assert hooked[1]["anchor"].item() == 0 and hooked[2]["anchor"] == 0
    expected = torch.autograd.grad(loss, value, retain_graph=True)
    actual = torch.autograd.grad(hooked[0], value)
    assert torch.equal(expected[0], actual[0])


@pytest.mark.skipif(os.environ.get("PGSR_RUN_CUDA_TESTS") != "1", reason="Requires pinned PGSR CUDA")
def test_a0_exact_graph_and_backward_with_native_cuda_pgsr(tmp_path):
    # Match the runner's dedicated process for the upstream flat CUDA namespaces.
    script = dedent("""
        from pathlib import Path
        import sys
        from src.pgsr import geometry
        from src.pgsr.anchors import add_objective
        from src.pgsr.config import ANCHOR_DEFAULTS
        from src.pgsr.validation import cuda_fixture

        original = geometry.objectives
        calls = []

        def checked(*args):
            native = original(*args)
            assert native[0].is_cuda
            settings = {**ANCHOR_DEFAULTS, "lambda_max": 0.0}
            hooked = add_objective(native, {}, None, None, settings, 10000, 1e-6, True)
            assert hooked[0] is native[0]
            assert all(hooked[1][name] is term for name, term in native[1].items())
            assert hooked[2]["anchor"] == 0
            calls.append(True)
            return hooked

        geometry.objectives = checked
        report = cuda_fixture(Path(sys.argv[1]))
        assert calls == [True]
        assert report["exposure_update_verified"] and report["full_checkpoint_restore"]["full_state"]
    """)
    subprocess.run([sys.executable, "-B", "-c", script, str(tmp_path / "parity")], cwd=ROOT, check=True)
