"""portfolio_hub 명령줄."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import brief as brief_mod
from . import importers, runall
from .exporters import EXPORTERS
from .fileio import OverwriteRefused, safe_write
from .mapping import load_mapping
from .model import Holdings, HoldingsError, dump_holdings, load_holdings
from .projects import PROJECTS, select

DEFAULT_HOLDINGS = "holdings.local.json"


def _pairs(items: list[str] | None, what: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for item in items or []:
        key, sep, value = item.partition("=")
        if not sep or not key or not value:
            raise HoldingsError(f"{what} 는 이름=값 꼴로 적는다 ({item!r})")
        out[key] = value
    return out


def _save_holdings(h: Holdings, out: str, force: bool) -> None:
    backup = safe_write(out, dump_holdings(h), force=force)
    total = h.total_base()
    print(f"보유 내역 저장: {out} (기준일 {h.as_of}, 종목 {len(h.positions)}개, 출처 {h.source})")
    if total > 0:
        print(f"현금 비중 {float(h.cash_base() / total) * 100:.1f}%")
    if backup:
        print(f"이전 파일 백업: {backup}")


def _json_paths(args: argparse.Namespace, specs) -> dict[str, Path]:
    custom = _pairs(getattr(args, "json", None), "--json")
    unknown = sorted(set(custom) - {s.name for s in PROJECTS})
    if unknown:
        raise HoldingsError(f"--json 에 모르는 프로젝트: {unknown}")
    json_dir = getattr(args, "json_dir", None)
    paths = {}
    for s in specs:
        if s.name in custom:
            paths[s.name] = Path(custom[s.name])
        elif json_dir:
            paths[s.name] = Path(json_dir) / f"{s.name}.json"
        else:
            paths[s.name] = brief_mod.default_json_path(args.projects_root, s)
    return paths


def cmd_import_nhops(args: argparse.Namespace) -> int:
    _save_holdings(importers.import_nhops(args.db, env=args.env), args.out, args.force)
    return 0


def cmd_import_csv(args: argparse.Namespace) -> int:
    h = importers.import_csv(args.path, as_of=args.as_of, base_currency=args.base_currency,
                             cash=_pairs(args.cash, "--cash"), fx=_pairs(args.fx, "--fx"))
    _save_holdings(h, args.out, args.force)
    return 0


def cmd_import_yaml(args: argparse.Namespace) -> int:
    _save_holdings(importers.import_yaml(args.path, as_of=args.as_of, total=args.total), args.out, args.force)
    return 0


def cmd_export(args: argparse.Namespace) -> int:
    h = load_holdings(args.holdings)
    m = load_mapping(args.mapping)
    specs = select(args.only)
    root = Path(args.projects_root)
    failed = 0
    for spec in specs:
        target = root / spec.name / spec.local_file
        try:
            if not target.parent.is_dir():
                raise HoldingsError(f"프로젝트 폴더가 없다: {target.parent}")
            export = EXPORTERS[spec.name](h, m)
            backup = safe_write(target, export.text(h), force=args.force)
        except (HoldingsError, OverwriteRefused) as exc:
            failed += 1
            print(f"[{spec.name}] 건너뜀: {exc}", file=sys.stderr)
            continue
        print(f"[{spec.name}] {target}" + (f" (백업 {backup.name})" if backup else ""))
        for note in export.notes:
            print(f"    주의: {note}")
    return 1 if failed else 0


def cmd_brief(args: argparse.Namespace) -> int:
    specs = select(args.only)
    b, md, page = brief_mod.write_brief(specs, _json_paths(args, specs), args.out_dir)
    _print_brief(b, md, page)
    return 0


def _print_brief(b, md: Path, page: Path) -> None:
    print(f"브리프 기준일 {b.as_of}")
    for line in b.glance:
        print(f"  {line}")
    missing = [r.spec.name for r in b.results if not r.ok]
    if missing:
        print(f"결과가 없는 프로젝트: {', '.join(missing)}")
    print(f"마크다운: {md}")
    print(f"HTML: {page}")
    print(brief_mod.DISCLAIMER)


def cmd_run_all(args: argparse.Namespace) -> int:
    specs = select(args.only)
    paths = _json_paths(args, specs)
    report_root = Path(args.report_dir) if args.report_dir else None
    results = runall.run_all(specs, Path(args.projects_root), paths, demo=args.demo, timeout=args.timeout,
                             report_root=report_root)
    for r in results:
        code = "-" if r.exit_code is None else r.exit_code
        print(f"[{r.project}] {'성공' if r.ok else '실패'} (종료 코드 {code}, {r.seconds:.1f}초)"
              + ("" if r.ok else f": {r.reason}"))
        if not r.ok and r.stderr_tail:
            for line in r.stderr_tail.splitlines():
                print(f"    {line}", file=sys.stderr)
    failures = {r.project: r.reason or "" for r in results if not r.ok}
    b, md, page = brief_mod.write_brief(specs, paths, args.out_dir, run_failures=failures)
    _print_brief(b, md, page)
    return 1 if failures else 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="portfolio_hub", description="보유 내역 가져오기·내보내기와 월간 브리프")
    sub = p.add_subparsers(dest="cmd", required=True)

    def add_out(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--out", default=DEFAULT_HOLDINGS, help=f"쓸 파일 (기본 {DEFAULT_HOLDINGS})")
        sp.add_argument("--force", action="store_true", help="있는 파일을 덮어쓴다 (이전 파일은 백업)")

    def add_projects(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--projects-root", default="..", help="프로젝트 폴더들이 있는 곳 (기본 ..)")
        sp.add_argument("--only", nargs="+", metavar="PROJECT", help="일부 프로젝트만")

    def add_brief(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--json", action="append", metavar="PROJECT=PATH", help="프로젝트 JSON 경로 직접 지정")
        sp.add_argument("--json-dir", help="JSON 을 <폴더>/<project>.json 으로 읽고 쓴다 (기본 <project>/out/latest.json)")
        sp.add_argument("--out-dir", default="out", help="브리프를 쓸 폴더 (기본 out)")

    s = sub.add_parser("import-nhops", help="nhops SQLite 원장의 최근 스냅샷을 읽는다 (읽기 전용)")
    s.add_argument("--db", required=True, help="nhops SQLite 파일 경로")
    s.add_argument("--env", default="live", choices=["live", "mock"], help="어느 환경의 스냅샷인지 (기본 live)")
    add_out(s)
    s.set_defaults(func=cmd_import_nhops)

    s = sub.add_parser("import-csv", help="CSV (code,name,quantity,price,currency) 를 읽는다")
    s.add_argument("path")
    s.add_argument("--as-of", help="기준일 YYYY-MM-DD (기본 오늘)")
    s.add_argument("--base-currency", default="KRW")
    s.add_argument("--cash", action="append", metavar="CCY=AMOUNT", help="현금. 여러 번 줄 수 있다")
    s.add_argument("--fx", action="append", metavar="CCY=RATE", help="환율 (1단위당 기준 통화)")
    add_out(s)
    s.set_defaults(func=cmd_import_csv)

    s = sub.add_parser("import-yaml", help="프로젝트 형식 portfolio YAML 을 읽는다")
    s.add_argument("path")
    s.add_argument("--as-of", help="기준일 YYYY-MM-DD (기본 오늘)")
    s.add_argument("--total", help="비중만 적힌 파일일 때 총액")
    add_out(s)
    s.set_defaults(func=cmd_import_yaml)

    s = sub.add_parser("export", help="보유 내역을 프로젝트별 portfolio.local.yaml 로 내보낸다")
    s.add_argument("--holdings", default=DEFAULT_HOLDINGS)
    s.add_argument("--mapping", help="티커·메타데이터 매핑 YAML (examples/tickers.example.yaml 참고)")
    s.add_argument("--force", action="store_true", help="있는 파일을 덮어쓴다 (이전 파일은 백업)")
    add_projects(s)
    s.set_defaults(func=cmd_export)

    s = sub.add_parser("brief", help="프로젝트 JSON 을 읽어 브리프를 만든다")
    add_projects(s)
    add_brief(s)
    s.set_defaults(func=cmd_brief)

    s = sub.add_parser("run-all", help="프로젝트 report 를 차례로 돌리고 브리프를 만든다")
    s.add_argument("--demo", action="store_true", help="각 프로젝트에 --demo 를 넘긴다")
    s.add_argument("--timeout", type=float, default=900.0, help="프로젝트당 제한 시간(초, 기본 900)")
    s.add_argument("--report-dir", help="각 프로젝트 리포트를 <폴더>/<project>/ 에 쓰게 한다 (기본: 프로젝트의 out)")
    add_projects(s)
    add_brief(s)
    s.set_defaults(func=cmd_run_all)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return int(args.func(args))
    except (HoldingsError, OverwriteRefused, ValueError) as exc:
        print(f"오류: {exc}", file=sys.stderr)
        return 2
