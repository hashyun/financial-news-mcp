"""CLI: python -m rates_barbell report [--demo] [--config path] [--out dir]"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .report import build_report, load_config, render_markdown, write_report

LOCAL_CONFIG = "portfolio.local.yaml"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rates_barbell", description="금리 시나리오 손익과 주식+채권 바벨 비중 계산")
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="기준일 리포트 생성")
    rp.add_argument("--demo", action="store_true", help="합성 데이터와 예시 보유 종목으로 실행")
    rp.add_argument("--config", type=str, default=None, help=f"설정 YAML (없으면 ./{LOCAL_CONFIG})")
    rp.add_argument("--out", type=str, default="out", help="리포트 저장 폴더")
    rp.add_argument("--quiet", action="store_true", help="터미널 출력 생략")
    args = p.parse_args(argv)

    cfg_path = args.config
    if cfg_path is None and not args.demo:
        if Path(LOCAL_CONFIG).exists():
            cfg_path = LOCAL_CONFIG
        else:
            print(f"설정 파일이 없다. --demo 로 예시를 돌리거나, examples/portfolio.example.yaml 을 "
                  f"{LOCAL_CONFIG} 로 복사해 고친 뒤 다시 실행할 것.", file=sys.stderr)
            return 2
    cfg = load_config(cfg_path)
    data = build_report(cfg, demo=args.demo)
    path = write_report(data, args.out)
    if not args.quiet:
        print(render_markdown(data))
    print(f"리포트 저장: {path}")
    return 0
