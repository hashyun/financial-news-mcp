"""다섯 분석 프로젝트의 이름표. 코드를 import 하지 않고 폴더와 CLI 약속만 적어 둔다."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ProjectSpec:
    name: str             # 폴더 이름이자 JSON 의 project 값
    package: str          # python -m <package>
    title: str            # 브리프에 쓰는 한국어 이름
    portfolio_flag: str   # 보유 내역 파일을 받는 report 옵션
    out_flag: str         # 리포트 폴더 옵션
    local_file: str = "portfolio.local.yaml"


PROJECTS: tuple[ProjectSpec, ...] = (
    ProjectSpec("macro-regime-taa", "macro_regime_taa", "거시 국면·전술배분", "--config", "--out-dir"),
    ProjectSpec("risk-attribution", "risk_attribution", "위험 분해", "--portfolio", "--out"),
    ProjectSpec("vol-target", "vol_target", "변동성 타게팅", "--portfolio", "--out"),
    ProjectSpec("rates-barbell", "rates_barbell", "금리·바벨", "--config", "--out"),
    ProjectSpec("tail-risk-allocation", "tail_risk_allocation", "꼬리위험 배분", "--portfolio", "--out"),
)
BY_NAME = {p.name: p for p in PROJECTS}


def select(names: list[str] | None) -> tuple[ProjectSpec, ...]:
    if not names:
        return PROJECTS
    unknown = [n for n in names if n not in BY_NAME]
    if unknown:
        raise ValueError(f"모르는 프로젝트: {unknown}. 가능한 이름: {sorted(BY_NAME)}")
    return tuple(p for p in PROJECTS if p.name in names)
