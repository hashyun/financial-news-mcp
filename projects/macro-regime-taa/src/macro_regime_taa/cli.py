"""명령행 인터페이스: ``python -m macro_regime_taa report [--demo] [--config 경로]``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .config import DEMO_OVERRIDES, ConfigError, deep_merge, load_config
from .data.prices import DataError
from .pipeline import build_signals, load_market_data
from .report import build_snapshot, render_terminal, write_report
from .validation import walk_forward


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="macro_regime_taa", description="매크로 국면 TAA 월간 리포트")
    sub = parser.add_subparsers(dest="command", required=True)

    report = sub.add_parser("report", help="기준일 국면, 목표 비중, 헤지 신호를 출력하고 마크다운 리포트를 쓴다")
    report.add_argument("--demo", action="store_true", help="합성 데이터로 실행 (네트워크 불필요)")
    report.add_argument("--config", help="설정 YAML 경로 (기본값 위에 덮어쓴다)")
    report.add_argument("--as-of", help="기준일 YYYY-MM-DD. 그 시점에 끝난 마지막 달의 말일로 맞춘다")
    report.add_argument("--out-dir", default="out", help="리포트를 쓸 폴더 (기본 out)")
    report.add_argument("--no-validation", action="store_true", help="워크포워드 검증 부분을 뺀다")

    items = sub.add_parser("ecos-items", help="ECOS 통계표의 항목 코드 목록을 보여준다 (설정 확인용)")
    items.add_argument("stat_code", help="통계표 코드. 예: 901Y067")
    return parser


def run_report(args: argparse.Namespace) -> int:
    overrides: dict = {}
    if args.demo:
        overrides = deep_merge(overrides, DEMO_OVERRIDES)
    if args.as_of:
        overrides = deep_merge(overrides, {"as_of": args.as_of})
    cfg = load_config(args.config, overrides)
    data = load_market_data(cfg)
    signals = build_signals(data, cfg)
    validation = None if args.no_validation else walk_forward(signals, data, cfg)
    snapshot = build_snapshot(data, signals, cfg, validation)
    path = write_report(snapshot, args.out_dir)
    print(render_terminal(snapshot, path))
    return 0


def run_ecos_items(args: argparse.Namespace) -> int:
    from .data.macro import ecos_item_list

    print(ecos_item_list(args.stat_code).to_string(index=False))
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        if args.command == "report":
            return run_report(args)
        return run_ecos_items(args)
    except (ConfigError, DataError, ImportError, FileNotFoundError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
