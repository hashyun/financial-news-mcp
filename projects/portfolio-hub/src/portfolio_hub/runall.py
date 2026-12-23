"""형제 프로젝트의 report CLI 를 하나씩 하위 프로세스로 돌린다. import 하지 않는다.

프로젝트 하나가 실패하거나 시간을 넘겨도 나머지는 계속 돈다.
"""
from __future__ import annotations

import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from .projects import ProjectSpec


@dataclass(frozen=True)
class RunResult:
    project: str
    exit_code: int | None      # None: 실행하지 못했거나 시간 초과
    seconds: float
    json_path: Path
    reason: str | None = None  # 실패 사유 (성공이면 None)
    stderr_tail: str = ""

    @property
    def ok(self) -> bool:
        return self.reason is None


def build_command(spec: ProjectSpec, project_dir: Path, json_path: Path, *, demo: bool,
                  report_dir: Path | None = None, python: str | None = None) -> list[str]:
    """report 명령 줄. demo 가 아니고 portfolio.local.yaml 이 있으면 그 파일을 넘긴다."""
    cmd = [python or sys.executable, "-m", spec.package, "report"]
    if demo:
        cmd.append("--demo")
    else:
        local = project_dir / spec.local_file
        if local.is_file():
            cmd += [spec.portfolio_flag, str(local)]
    if report_dir is not None:
        cmd += [spec.out_flag, str(report_dir)]
    cmd += ["--json", str(json_path)]
    return cmd


def run_project(spec: ProjectSpec, projects_root: Path, json_path: Path, *, demo: bool, timeout: float,
                report_dir: Path | None = None, python: str | None = None) -> RunResult:
    project_dir = (projects_root / spec.name).resolve()
    json_path = json_path.resolve()
    if not project_dir.is_dir():
        return RunResult(spec.name, None, 0.0, json_path, reason="프로젝트 폴더가 없다")
    env = dict(os.environ)
    env["PYTHONPATH"] = str(project_dir / "src")
    env["PYTHONIOENCODING"] = "utf-8"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    before = json_path.stat().st_mtime_ns if json_path.exists() else None
    cmd = build_command(spec, project_dir, json_path, demo=demo, report_dir=report_dir, python=python)
    started = time.monotonic()
    try:
        proc = subprocess.run(cmd, cwd=project_dir, env=env, timeout=timeout, capture_output=True,
                              text=True, encoding="utf-8", errors="replace", stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired:
        return RunResult(spec.name, None, time.monotonic() - started, json_path,
                         reason=f"실행이 {timeout:.0f}초 안에 끝나지 않아 중단했다")
    except OSError as exc:
        return RunResult(spec.name, None, time.monotonic() - started, json_path,
                         reason=f"실행하지 못했다 ({type(exc).__name__})")
    elapsed = time.monotonic() - started
    tail = "\n".join(proc.stderr.strip().splitlines()[-5:])
    if proc.returncode != 0:
        hint = " (--json 을 아직 지원하지 않는 것으로 보인다)" if "unrecognized arguments: --json" in proc.stderr else ""
        return RunResult(spec.name, proc.returncode, elapsed, json_path,
                         reason=f"실행 실패, 종료 코드 {proc.returncode}{hint}", stderr_tail=tail)
    after = json_path.stat().st_mtime_ns if json_path.exists() else None
    if after is None or after == before:
        return RunResult(spec.name, proc.returncode, elapsed, json_path,
                         reason="종료 코드는 0 인데 JSON 을 새로 쓰지 않았다", stderr_tail=tail)
    return RunResult(spec.name, 0, elapsed, json_path, stderr_tail=tail)


def run_all(specs: tuple[ProjectSpec, ...], projects_root: Path, json_paths: dict[str, Path], *, demo: bool,
            timeout: float, report_root: Path | None = None, python: str | None = None) -> list[RunResult]:
    results = []
    for spec in specs:
        report_dir = None if report_root is None else (report_root / spec.name).resolve()
        results.append(run_project(spec, projects_root, json_paths[spec.name], demo=demo, timeout=timeout,
                                   report_dir=report_dir, python=python))
    return results
