"""Command line: ``python -m tail_risk_allocation report [--demo] [--config PATH] [--portfolio PATH]``."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .analysis import resolve_portfolio_path, run_analysis
from .config import load_config
from .report import render_summary, write_report


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="tail_risk_allocation",
                                     description="Regime-dependent EVT tail estimates and tail-risk allocation")
    sub = parser.add_subparsers(dest="command", required=True)
    rep = sub.add_parser("report", help="run the analysis and write a markdown report")
    rep.add_argument("--demo", action="store_true", help="use the seeded synthetic market (no network)")
    rep.add_argument("--config", help="YAML config (see examples/config.example.yaml)")
    rep.add_argument("--portfolio", help="holdings YAML; default portfolio.local.yaml, "
                                         "or the shipped example with --demo")
    rep.add_argument("--out", default="out", help="output directory (default: out)")
    rep.add_argument("--plots", action="store_true", help="also save threshold diagnostic plots (needs matplotlib)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    cfg = load_config(args.config, demo=args.demo)
    pf_path = resolve_portfolio_path(args.portfolio, args.demo)
    analysis = run_analysis(cfg, demo=args.demo, portfolio_path=pf_path)
    path = write_report(analysis, args.out)
    print(render_summary(analysis))
    print(f"\n리포트: {path}")
    if args.plots:
        from .plots import threshold_diagnostics

        for name, at in analysis.assets.items():
            fig = threshold_diagnostics(-analysis.returns[name].to_numpy(), Path(args.out) / f"threshold_{name}.png",
                                        title=name, chosen=at.choice.threshold)
            print(f"그림: {fig}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
