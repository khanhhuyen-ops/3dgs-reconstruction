"""Record Kaggle stage outcomes and stream child-process evidence."""
from collections import deque
from contextlib import contextmanager
import os
from pathlib import Path
import re
import signal
import subprocess
from threading import Thread
import time
import traceback

from src.common.io import read_json, write_json


class LoggedCommandError(RuntimeError):
    def __init__(self, returncode, log: Path, tail: list[str], *, timed_out: bool = False):
        self.returncode = returncode
        self.log = log
        self.tail = tail
        headline = "Command exceeded the stage deadline" if timed_out else f"Command exited with code {returncode}"
        if tail and not timed_out:
            error = next((line for line in reversed(tail) if re.search(
                r"\bfatal\b|\berror\b|\b\w+(?:Error|Exception):", line, re.IGNORECASE)), tail[-1])
            headline = f"{headline}. {error}"
        super().__init__(headline)


def run_logged(command: list[str], cwd: Path, timeout: float, log: Path) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    tail = deque(maxlen=20)
    separate_group = os.name == "posix"
    with log.open("a", encoding="utf-8") as output, subprocess.Popen(
        command, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        encoding="utf-8", errors="replace", start_new_session=separate_group,
    ) as child:
        def relay():
            for line in child.stdout:
                output.write(line)
                output.flush()
                print(line, end="", flush=True)
                if line.strip():
                    tail.append(line.rstrip()[-1500:])

        reader = Thread(target=relay, daemon=True)
        reader.start()
        timed_out = False
        try:
            child.wait(timeout=timeout)
        except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            try:
                if separate_group:
                    os.killpg(child.pid, signal.SIGKILL)
                else:
                    child.kill()
            except ProcessLookupError:
                pass
            child.wait()
            if not timed_out:
                raise
        finally:
            reader.join()
    if timed_out or child.returncode:
        raise LoggedCommandError(child.returncode, log, list(tail), timed_out=timed_out)


class StageDiagnostics:
    def __init__(self, output: Path):
        self.output = output
        self.directory = output / "diagnostics"

    def log(self, name: str) -> Path:
        return self.directory / f"{name}.log"

    def write(self, name: str, status: str, **details) -> None:
        write_json(self.directory / f"{name}.json", {"stage": name, "status": status, **details})
        note = details.get("error") or details.get("reason")
        print(f"[{name}] {status}" + (f" — {note}" if note else ""), flush=True)

    def failure(self, name: str, exc: BaseException, **details) -> None:
        details.update(error_type=type(exc).__name__, error=str(exc),
                       traceback="".join(traceback.format_exception(exc)))
        if isinstance(exc, LoggedCommandError):
            details.update(exit_code=exc.returncode, log=exc.log.relative_to(self.output).as_posix(),
                           output_tail=exc.tail)
        self.write(name, "FAILED", **details)

    @contextmanager
    def stage(self, name: str):
        started = time.monotonic()
        self.write(name, "RUNNING")
        details = {}
        try:
            yield details
        except (Exception, KeyboardInterrupt) as exc:
            self.failure(name, exc, elapsed_seconds=time.monotonic() - started, **details)
            raise
        else:
            if self.log(name).is_file():
                details["log"] = self.log(name).relative_to(self.output).as_posix()
            self.write(name, details.pop("status", "SUCCESS"),
                       elapsed_seconds=time.monotonic() - started, **details)

    def summary(self) -> dict:
        keys = ("status", "elapsed_seconds", "error_type", "error", "exit_code", "log", "reason", "sha256")
        reports = {}
        for path in sorted(self.directory.glob("*.json")):
            report = read_json(path)
            reports[path.stem] = {key: report[key] for key in keys if key in report}
        return reports

    def skip_missing(self, names, reason: str) -> None:
        for name in names:
            if not (self.directory / f"{name}.json").is_file():
                self.write(name, "SKIPPED", reason=reason)
