"""Export sampled Gaussian loss records without filling missing observations."""

from __future__ import annotations

import argparse
import csv
from itertools import groupby
import json
import math
from pathlib import Path

from src.common.io import read_json, sha256, staging_directory, write_json

PHOTOMETRIC = {"l1_selected": "Selected L1", "ssim_dissimilarity": "1 - SSIM",
               "l1_uncompensated": "Uncompensated L1", "l1_appearance": "Appearance L1"}
COVERAGE = {"geometry_valid_pixels": "Single-view valid pixels",
            "multi_valid_pixels": "Multi-view valid pixels", "ncc_valid_patches": "NCC valid patches",
            "anchor_active_observations": "Active anchor observations",
            "anchor_active_pixels": "Active anchor pixels"}


def flatten(record: dict, prefix: str = "") -> dict:
    result = {}
    for key, value in record.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            result.update(flatten(value, name))
        else:
            result[name] = value
    return result


def phase_at(iteration: int, config: dict) -> str:
    if config.get("method") != "B2_PGSR":
        return "All sampled steps"
    options = config["optimizer"]
    if iteration <= options["densify_from_iter"]:
        density = "Warm-up"
    elif iteration < options["densify_until_iter"]:
        density = "Densification"
    else:
        density = "Post-densification refinement"
    phases = [density]
    if options["exposure_compensation"] and iteration > config["exposure_from_iter"]:
        phases.append("exposure eligible")
    if iteration > options["multi_view_weight_from_iter"]:
        phases.append("single- and multi-view geometry")
    elif iteration > options["single_view_weight_from_iter"]:
        phases.append("single-view geometry")
    anchor = config.get("anchor")
    if anchor and anchor["lambda_max"] > 0 and iteration > anchor["start"]:
        phases.append("anchor ramp" if iteration < anchor["start"] + anchor["ramp"] else "full anchor weight")
    return " + ".join(phases)


def statistics(rows: list[dict], key: str) -> dict:
    values = [row[key] for row in rows if type(row.get(key)) in (float, int)]
    last = rows[-1].get(key)
    return {"observations": len(values), "mean": math.fsum(values) / len(values) if values else None,
            "last": last if type(last) in (float, int) else None}


def summarize_phases(rows: list[dict], terms: list[str], config: dict) -> list[dict]:
    phases = []
    for phase, group in groupby(rows, key=lambda row: phase_at(row["iteration"], config)):
        samples = list(group)
        activation = "losses.photometric.exposure_gate_used"
        exposure = [row[activation] for row in samples if type(row.get(activation)) is bool]
        phases.append({
            "phase": phase, "observations": len(samples),
            "first_iteration": samples[0]["iteration"], "last_iteration": samples[-1]["iteration"],
            "total": statistics(samples, "losses.total"),
            "components": {name: {kind: statistics(samples, f"losses.{kind}.{name}")
                                  for kind in ("raw", "weighted")} for name in terms},
            "photometric": {name: statistics(samples, f"losses.photometric.{name}") for name in PHOTOMETRIC},
            "coverage": {name: statistics(samples, f"losses.coverage.{name}") for name in COVERAGE},
            "exposure_gate": {"used": sum(exposure), "observations": len(exposure)},
        })
    return phases


def format_value(value: float | None) -> str:
    return "NOT RECORDED" if value is None else f"{value:.9g}"


def render(report: dict) -> str:
    lines = [
        "Training loss report",
        f"Evidence scope {report['scope']} | Training status {report['training_status']}",
        f"Recorded steps {report['first_iteration']:,}–{report['last_iteration']:,}"
        f" | {report['observations']} samples | Planned steps {format_value(report['target_iterations'])}",
        f"Verified checkpoint step {format_value(report['checkpoint_iteration'])}",
        "Means use recorded samples. 'Last' refers to the last sampled step in the phase.",
    ]
    for phase in report["phases"]:
        total = phase["total"]
        lines.extend((
            "",
            f"{phase['first_iteration']:,}–{phase['last_iteration']:,} | {phase['phase']}"
            f" | {phase['observations']} samples",
            f"Total loss mean {format_value(total['mean'])} | last {format_value(total['last'])}",
            "Component          Raw mean     Weighted mean         Raw last    Weighted last",
        ))
        for name, component in phase["components"].items():
            raw, weighted = component["raw"], component["weighted"]
            lines.append(f"{name:15} {format_value(raw['mean']):>13} {format_value(weighted['mean']):>17}"
                         f" {format_value(raw['last']):>16} {format_value(weighted['last']):>16}")
        if report["method"] == "B2_PGSR":
            for name, label in PHOTOMETRIC.items():
                stats = phase["photometric"][name]
                lines.append(f"{label} mean {format_value(stats['mean'])} | last {format_value(stats['last'])}"
                             f" | recorded {stats['observations']}/{phase['observations']}")
            gate = phase["exposure_gate"]
            used = f"{gate['used']}/{gate['observations']}" if gate["observations"] else "NOT RECORDED"
            lines.append(f"Exposure gate used {used} recorded samples")
            for name, label in COVERAGE.items():
                lines.append(f"{label} at last sample {format_value(phase['coverage'][name]['last'])}")
    return "\n".join(lines) + "\n"


def export(log: Path, destination: Path, *, config: dict | None = None, scope: str = "recorded",
           training_status: str = "NOT RECORDED", checkpoint_iteration: int | None = None) -> dict:
    rows = []
    previous = 0
    maximum_error = 0.0
    with log.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            record = json.loads(line)
            iteration = record["iteration"]
            if iteration <= previous:
                raise ValueError(f"Non-increasing loss iteration {iteration}")
            previous = iteration
            loss = record["losses"]
            terms = loss["weighted"]
            if not terms or set(terms) != set(loss["raw"]) or set(terms) != set(loss["coefficients"]):
                raise ValueError(f"Incomplete additive loss decomposition at iteration {iteration}")
            reconstructed = math.fsum(terms.values())
            if not math.isclose(loss["total"], reconstructed, rel_tol=5e-6, abs_tol=1e-8):
                raise ValueError(f"Recorded weighted terms do not sum to loss at iteration {iteration}")
            reconstruction_error = abs(loss["total"] - reconstructed)
            maximum_error = max(maximum_error, reconstruction_error)
            rows.append({**flatten(record), "reconstructed_total": reconstructed,
                         "reconstruction_abs_error": reconstruction_error})
    if not rows:
        raise ValueError("No sampled training losses recorded")
    if scope == "verified-checkpoint" and (checkpoint_iteration is None or previous > checkpoint_iteration):
        raise ValueError("Recorded losses extend beyond the verified checkpoint")
    staging = staging_directory(destination)
    fields = ["iteration", *sorted(set().union(*(row.keys() for row in rows)) - {"iteration"})]
    with (staging / "loss_history.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib

    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    figure, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True, layout="constrained")
    x = [row["iteration"] for row in rows]
    axes[0].plot(x, [row["losses.total"] for row in rows], label="Total", marker=".", markersize=3)
    for name in (field for field in fields if field.startswith("losses.weighted.")):
        axes[1].plot(x, [row.get(name, math.nan) for row in rows],
                     label=name.removeprefix("losses.weighted."), marker=".", markersize=3)
    for axis in axes:
        axis.set_ylabel("Loss")
        axis.grid(alpha=0.25)
        axis.legend()
    axes[1].set_xlabel("Training iteration (sampled)")
    figure.savefig(staging / "loss_curves.png", dpi=160)
    plt.close(figure)
    config = config or {}
    terms = [field.removeprefix("losses.raw.") for field in fields if field.startswith("losses.raw.")]
    report = {"status": "SUCCESS", "training_status": training_status, "scope": scope,
              "method": config.get("method"), "source_sha256": sha256(log),
              "target_iterations": config.get("iterations"), "checkpoint_iteration": checkpoint_iteration,
              "observations": len(rows), "first_iteration": x[0], "last_iteration": x[-1],
              "maximum_total_reconstruction_abs_error": maximum_error,
              "phases": summarize_phases(rows, terms, config)}
    write_json(staging / "loss_summary.json", report)
    (staging / "loss_report.txt").write_text(render(report), encoding="utf-8")
    staging.rename(destination)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--scope", choices=("recorded", "verified-checkpoint", "training-attempt", "kaggle-console"),
                        default="recorded")
    parser.add_argument("--training-status", default="NOT RECORDED")
    parser.add_argument("--checkpoint-iteration", type=int)
    arguments = parser.parse_args()
    value = export(arguments.log, arguments.destination,
                   config=read_json(arguments.config) if arguments.config else None, scope=arguments.scope,
                   training_status=arguments.training_status, checkpoint_iteration=arguments.checkpoint_iteration)
    print(render(value), end="")
