"""명령행 인터페이스: ``python -m macro_regime_taa report [--demo] [--config 경로]``."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from .config import DEMO_OVERRIDES, ConfigError, deep_merge, load_config
from .data.prices import DataError
from .pipeline import build_signals, load_market_data
from .portfolio import load_portfolio
from .report import build_snapshot, render_terminal, write_json, write_report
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
    report.add_argument("--json", dest="json_path", help="기계가 읽는 요약(JSON)을 쓸 경로. 예: out/latest.json")
    report.add_argument("--portfolio", help="보유 내역 YAML (examples/portfolio.example.yaml 형식). 헤지 명목을 포트폴리오 베타로 정한다")
    report.add_argument("--cash", help="현금 자산 티커. universe.cash_options 에 있는 것 중 하나 (예: BIL)")

    items = sub.add_parser("ecos-items", help="ECOS 통계표의 항목 코드 목록을 보여준다 (설정 확인용)")
    items.add_argument("stat_code", help="통계표 코드. 예: 901Y067")

    seeds = sub.add_parser("seeds", help="여러 시드의 합성 세계에서 워크포워드를 돌려 요약한다 (설계 검증용)")
    seeds.add_argument("--set", choices=("report", "tuning"), default="report",
                       help="report: 보고용 시드 101~124 | tuning: 파라미터를 고를 때 본 시드 1~12")
    seeds.add_argument("--method", choices=("risk_budget", "stacked", "both"), default="both")
    seeds.add_argument("--config", help="설정 YAML 경로")
    return parser


def run_report(args: argparse.Namespace) -> int:
    overrides: dict = {}
    if args.demo:
        overrides = deep_merge(overrides, DEMO_OVERRIDES)
    if args.as_of:
        overrides = deep_merge(overrides, {"as_of": args.as_of})
    if args.cash:
        overrides = deep_merge(overrides, {"universe": {"cash": args.cash}})
    cfg = load_config(args.config, overrides)
    portfolio_path = args.portfolio or cfg.portfolio_file
    portfolio = load_portfolio(portfolio_path) if portfolio_path else None
    data = load_market_data(cfg, portfolio=portfolio)
    signals = build_signals(data, cfg)
    validation = None if args.no_validation else walk_forward(signals, data, cfg)
    snapshot = build_snapshot(data, signals, cfg, validation)
    path = write_report(snapshot, args.out_dir)
    json_path = write_json(snapshot, args.json_path, path) if args.json_path else None
    print(render_terminal(snapshot, path, json_path))
    return 0


def run_seeds_command(args: argparse.Namespace) -> int:
    from .config import load_raw
    from .seeds import REPORT_SEEDS, TUNING_SEEDS, render, run_seeds, summarise

    seeds = REPORT_SEEDS if args.set == "report" else TUNING_SEEDS
    base = load_raw(args.config) if args.config else {}
    base = {k: v for k, v in base.items() if k in ("taa", "regime", "model", "hedge", "macro", "universe")} if args.config else {}
    methods = ("stacked", "risk_budget") if args.method == "both" else (args.method,)
    kind = "보고용" if args.set == "report" else "조정용"
    print(f"합성 세계 {len(seeds)}개 ({kind} 시드 {seeds[0]}~{seeds[-1]}). 수익률은 실제 성과와 무관하고, 층별 효과와 현금·회전율만 본다.")
    for method in methods:
        over = deep_merge(base, {"taa": {"method": method}})
        if method == "stacked":  # v1 과 같은 조건: 한 번에 리밸런싱, 모형 일치도로 틸트를 줄이지 않음
            over = deep_merge(over, {"taa": {"trade_fraction": 1.0}, "model": {"disagreement_shrink": 0.0}})
        title = "v1 방식 (stacked)" if method == "stacked" else "v2 방식 (risk_budget)"
        print(render(summarise(run_seeds(seeds, over)), title))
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
        if args.command == "seeds":
            return run_seeds_command(args)
        return run_ecos_items(args)
    except (ConfigError, DataError, ImportError, FileNotFoundError, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
