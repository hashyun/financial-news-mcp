"""CLI.

python -m rates_barbell report [--demo] [--config path] [--out dir] [--json path]
python -m rates_barbell check-meta [--config path] [--max-age-days N] [--strict]
python -m rates_barbell check-ecos [--config path]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .report import build_report, load_config, md_table, render_markdown, write_json, write_report

LOCAL_CONFIG = "portfolio.local.yaml"


def _config_path(args: argparse.Namespace, required: bool) -> tuple[str | None, bool]:
    """(설정 경로, 계속해도 되는지)."""
    if args.config is not None:
        return args.config, True
    if Path(LOCAL_CONFIG).exists():
        return LOCAL_CONFIG, True
    if required:
        print(f"설정 파일이 없다. --demo 로 예시를 돌리거나, examples/portfolio.example.yaml 을 "
              f"{LOCAL_CONFIG} 로 복사해 고친 뒤 다시 실행할 것.", file=sys.stderr)
        return None, False
    return None, True


def _cmd_report(args: argparse.Namespace) -> int:
    cfg_path = args.config
    if not args.demo:
        cfg_path, ok = _config_path(args, required=True)
        if not ok:
            return 2
    cfg = load_config(cfg_path)
    data = build_report(cfg, demo=args.demo)
    path = write_report(data, args.out)
    if not args.quiet:
        print(render_markdown(data))
    print(f"리포트 저장: {path}")
    if args.json:
        print(f"JSON 저장: {write_json(data, args.json, path)}")
    return 0


def _cmd_check_meta(args: argparse.Namespace) -> int:
    from .etf import check_meta, load_etf_meta

    cfg_path, _ = _config_path(args, required=False)
    cfg = load_config(cfg_path)
    meta = load_etf_meta(cfg.get("etf_meta"))
    tickers = list(meta) if args.all else list(dict.fromkeys([str(t) for t in cfg["etfs"]] + [str(v) for v in cfg["bond_barbell"].values()]))
    missing_tk = [t for t in tickers if t not in meta]
    days = args.max_age_days if args.max_age_days is not None else int(cfg.get("meta_max_age_days", 45))
    df = check_meta(meta, [t for t in tickers if t in meta], max_age_days=days)
    bad = df[df["status"].isin(["없음", "기준일 없음", "오래됨"])]
    print(f"메타데이터 파일: {cfg.get('etf_meta') or '패키지 기본 etf_meta.yaml'}  (기준: {days}일보다 오래되면 '오래됨')")
    print("상태별 개수: " + ", ".join(f"{k} {v}" for k, v in df["status"].value_counts().items()))
    if missing_tk:
        print("메타데이터에 없는 티커: " + ", ".join(missing_tk))
    if len(bad):
        print()
        rows = [[r.ticker, r.field, r.status, "-" if r.value != r.value or r.value is None else f"{r.value:g}", str(r.source),
                 r.as_of or "-", r.fallback] for r in bad.itertuples()]
        print(md_table(["ETF", "항목", "상태", "값", "출처", "기준일", "비어 있을 때 쓰는 값"], rows))
        print()
        print("채울 곳: 운용사 ETF 상품 페이지·월간 운용보고서 (README 의 '메타데이터 채우기' 참고).")
    else:
        print("비었거나 오래된 항목이 없다.")
    assumed = df[df["status"] == "가정"]
    if len(assumed):
        print(f"모형 가정으로 둔 구조 항목 {len(assumed)}개 (tenor, spread). ladder 도 가정이다.")
    return 1 if args.strict and (len(bad) or missing_tk) else 0


def _cmd_check_ecos(args: argparse.Namespace) -> int:
    from . import data

    cfg_path, _ = _config_path(args, required=False)
    ecos = load_config(cfg_path).get("ecos") or {}
    items = {float(k): str(v) for k, v in ecos["items"].items()} if ecos.get("items") else None
    try:
        lst = data.fetch_ecos_item_list(ecos.get("stat_code"))
    except Exception as e:  # noqa: BLE001
        print(f"ECOS 항목 목록을 받지 못했다: {e}", file=sys.stderr)
        return 2
    cmp_ = data.compare_ecos_items(lst, items)
    print(md_table(["만기", "설정된 코드", "목록에 있음", "ECOS 항목 이름"],
                   [[f"{r.tenor:g}Y", r.code, "예" if r.found else "아니오", r.name or "-"] for r in cmp_.itertuples()]))
    print()
    print("이름에 '국고채' 가 든 항목:")
    ktb = lst[lst["name"].str.contains("국고채", na=False)]
    print(md_table(["코드", "이름", "주기"], [[r.code, r.name, r.cycle] for r in ktb.itertuples()]))
    print()
    print("만기와 이름이 맞지 않거나 목록에 없으면 설정의 ecos.items 를 {만기: \"코드\"} 로 고칠 것.")
    return 0 if bool(cmp_["found"].all()) else 1


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="rates_barbell", description="금리 시나리오 손익과 주식+채권 바벨 비중 계산")
    sub = p.add_subparsers(dest="cmd", required=True)
    rp = sub.add_parser("report", help="기준일 리포트 생성")
    rp.add_argument("--demo", action="store_true", help="합성 데이터와 예시 보유 종목으로 실행")
    rp.add_argument("--config", type=str, default=None, help=f"설정 YAML (없으면 ./{LOCAL_CONFIG})")
    rp.add_argument("--out", type=str, default="out", help="리포트 저장 폴더")
    rp.add_argument("--json", type=str, default=None, help="기계가 읽는 요약 JSON 을 쓸 경로")
    rp.add_argument("--quiet", action="store_true", help="터미널 출력 생략")
    rp.set_defaults(func=_cmd_report)
    cm = sub.add_parser("check-meta", help="ETF 메타데이터에서 비었거나 오래된 항목 목록")
    cm.add_argument("--config", type=str, default=None)
    cm.add_argument("--max-age-days", type=int, default=None, help="기준일이 이보다 오래되면 '오래됨' (기본: 설정의 meta_max_age_days)")
    cm.add_argument("--all", action="store_true", help="설정의 etfs 가 아니라 메타데이터 파일의 모든 종목")
    cm.add_argument("--strict", action="store_true", help="문제가 있으면 종료 코드 1")
    cm.set_defaults(func=_cmd_check_meta)
    ce = sub.add_parser("check-ecos", help="ECOS 국고채 항목 코드 확인 (ECOS_API_KEY 필요)")
    ce.add_argument("--config", type=str, default=None)
    ce.set_defaults(func=_cmd_check_ecos)
    args = p.parse_args(argv)
    return int(args.func(args))
