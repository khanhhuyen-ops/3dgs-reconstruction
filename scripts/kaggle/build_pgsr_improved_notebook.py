"""Generate the Kaggle notebook with an exact, immutable project commit."""
import argparse
import json
from pathlib import Path
import re
from textwrap import dedent

ROOT = Path(__file__).resolve().parents[2]
DESTINATION = ROOT / "notebooks/kaggle/pgsr_improved_kaggle_run_all.ipynb"
REPOSITORY = "https://github.com/khanhhuyen-ops/3dgs-reconstruction.git"


def notebook(code_commit: str) -> dict:
    if not re.fullmatch(r"[0-9a-f]{40}", code_commit) or code_commit == "0" * 40:
        raise ValueError("Provide the complete pushed code commit SHA")
    cells = []

    def cell(kind, name, contents):
        entry = {"cell_type": kind, "id": name, "metadata": {},
                 "source": dedent(contents).strip().splitlines(keepends=True)}
        if kind == "code":
            compile("".join(entry["source"]), name, "exec")
            entry.update(execution_count=None, outputs=[])
        cells.append(entry)

    cell("code", "configuration", f'''
        SCENE = "museum"
        VARIANT = "ours_v0_full"
        RUN_MESH_EXTRACTION = True
        AUTO_RESUME = True
        REPO_URL = "{REPOSITORY}"
        CODE_COMMIT_SHA = "{code_commit}"
    ''')
    cell("markdown", "usage", """
        # PGSR on Kaggle

        Attach the prepared scene for the value of `SCENE`. Museum is preselected. Use a T4 GPU,
        enable Internet, and choose **Save Version → Save & Run All**.

        - `museum` uses [vthkhnhhuyn/museum-prepared-video-v1](https://www.kaggle.com/datasets/vthkhnhhuyn/museum-prepared-video-v1).
        - `ignatius` uses [vthkhnhhuyn/ignatius-prepared-video-comparison-v1](https://www.kaggle.com/datasets/vthkhnhhuyn/ignatius-prepared-video-comparison-v1).

        Variants are `b2_baseline`, `pgsr_tuned`, and `ours_v0_ablation_a0` through
        `ours_v0_ablation_a5`. The default `ours_v0_full` uses the A4 profile.
        Attach the previous saved notebook output to continue the same scene and variant.
        It must have the same code commit and training configuration.

        Read `output/run_summary.json` for training progress, test RGB scores and mesh status.
        See `output/diagnostics/` for the status, error details and command log of each stage.
        Training prints the raw and weighted loss at each sampled step and a phase-by-phase
        breakdown in `output/losses/loss_report.txt`. The corresponding CSV retains the sampled rows.
        Comparison PNGs place the reference on the left and PGSR on the right.
    """)
    cell("code", "fetch-source", r'''
        import base64
        import json
        import os
        from pathlib import Path
        import re
        import subprocess
        import sys
        import tempfile
        import time
        import traceback

        session_started = time.monotonic()

        def fetch_commit(fetch, fetch_env):
            public = subprocess.run(fetch, env=fetch_env, capture_output=True,
                                    encoding="utf-8", errors="replace", timeout=600)
            if public.returncode == 0:
                return
            try:
                from kaggle_secrets import UserSecretsClient
                token = UserSecretsClient().get_secret("GITHUB_TOKEN")
            except Exception:
                token = None
            if not token:
                detail = public.stderr.strip().splitlines()
                reason = detail[-1] if detail else "GitHub returned no error text"
                raise RuntimeError(
                    f"GitHub fetch exited with code {public.returncode}. {reason}. "
                    "Enable Kaggle Internet and verify the pinned commit. "
                    "For a private repository, grant this notebook access to the GITHUB_TOKEN secret."
                )
            header = base64.b64encode(f"x-access-token:{token}".encode()).decode()
            private = subprocess.run(fetch, capture_output=True, timeout=600, env={
                **fetch_env,
                "GIT_CONFIG_COUNT": "1",
                "GIT_CONFIG_KEY_0": f"http.{REPO_URL}.extraHeader",
                "GIT_CONFIG_VALUE_0": f"Authorization: Basic {header}",
            })
            if private.returncode:
                raise RuntimeError(
                    f"Private GitHub fetch exited with code {private.returncode}. "
                    "Check that GITHUB_TOKEN can read this repository."
                )

        def checkout_project():
            if not re.fullmatch(r"https://github\.com/[\w.-]+/[\w.-]+\.git", REPO_URL):
                raise ValueError("Use an HTTPS GitHub clone URL without embedded credentials")
            if not re.fullmatch(r"[0-9a-f]{40}", CODE_COMMIT_SHA) or CODE_COMMIT_SHA == "0" * 40:
                raise ValueError("The notebook requires a pinned project code commit")
            destination = Path(tempfile.mkdtemp(prefix="pgsr-kaggle-")) / "project"
            subprocess.run(["git", "init", "-q", str(destination)], check=True)
            git = ["git", "-C", str(destination)]
            fetch = [*git, "-c", "credential.helper=", "fetch", "-q", "--depth=1", "--no-tags",
                     REPO_URL, CODE_COMMIT_SHA]
            fetch_env = {key: value for key, value in os.environ.items()
                         if not key.startswith(("GIT_TRACE", "GIT_CONFIG_"))
                         and key not in {"GIT_CURL_VERBOSE", "GIT_ASKPASS"}}
            fetch_env.update(GIT_TERMINAL_PROMPT="0")
            fetch_commit(fetch, fetch_env)
            subprocess.run([*git, "checkout", "-q", "--detach", CODE_COMMIT_SHA], check=True)
            actual = subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip()
            if actual != CODE_COMMIT_SHA:
                raise RuntimeError(f"Checked-out GitHub revision {actual} differs from {CODE_COMMIT_SHA}")
            print(f"[source_checkout] SUCCESS {actual}", flush=True)
            return destination

        print("[source_checkout] RUNNING", flush=True)
        try:
            project = checkout_project()
        except (Exception, KeyboardInterrupt) as exc:
            print(f"[source_checkout] FAILED — {type(exc).__name__}: {exc}", flush=True)
            working = Path("/kaggle/working")
            if working.is_dir():
                diagnostics = working / "output" / "diagnostics"
                diagnostics.mkdir(parents=True, exist_ok=True)
                report = {"stage": "source_checkout", "status": "FAILED",
                          "error_type": type(exc).__name__, "error": str(exc),
                          "traceback": traceback.format_exc()}
                (diagnostics / "source_checkout.json").write_text(json.dumps(report, indent=2) + "\n",
                                                                   encoding="utf-8")
            raise
    ''')
    cell("code", "run", """
        command = [
            sys.executable, "-u", "-m", "scripts.kaggle.pgsr_kaggle",
            "--scene", SCENE, "--variant", VARIANT, "--code-commit", CODE_COMMIT_SHA,
            "--session-start", str(session_started),
        ]
        if AUTO_RESUME:
            command.append("--auto-resume")
        if RUN_MESH_EXTRACTION:
            command.append("--mesh")
        with subprocess.Popen(command, cwd=project, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
            code = process.wait()
            if code:
                raise RuntimeError(
                    f"PGSR workflow exited with code {code}. "
                    "See output/diagnostics/ and output/run_summary.json."
                )
    """)
    return {"cells": cells, "metadata": {
        "accelerator": "GPU",
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"},
    }, "nbformat": 4, "nbformat_minor": 5}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-commit", required=True)
    args = parser.parse_args()
    DESTINATION.write_text(json.dumps(notebook(args.code_commit), indent=1, ensure_ascii=False) + "\n",
                           encoding="utf-8", newline="\n")
    print(DESTINATION)


if __name__ == "__main__":
    main()
