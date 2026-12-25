"""``qrf`` command line.

qrf fetch   [--source fred treasury]
qrf build                       # raw snapshots -> clean Parquet + DuckDB
qrf check                       # data-quality checks; exit 1 on any FAIL
qrf refresh                     # fetch + build + check
qrf ledger verify|log|resolve   # forecast ledger (Pillar 12)
"""

from __future__ import annotations

import argparse
import importlib.util
import subprocess
import sys
from pathlib import Path

from quant_research.data.build import build
from quant_research.data.collectors import COLLECTORS
from quant_research.data.http import FetchError
from quant_research.data.quality import health_markdown, run_checks
from quant_research.data.raw_store import RawStore
from quant_research.data.settings import load_settings

DEFAULT_SOURCES = list(COLLECTORS)


def cmd_fetch(args, settings) -> int:
    store = RawStore(settings.raw_dir)
    failures = 0
    for name in args.source:
        before = len(store.events())
        try:
            snaps = COLLECTORS[name].fetch(store, settings)
        except (FetchError, RuntimeError) as e:
            print(f"[{name}] FAILED: {e}")
            failures += 1
            continue
        new = sum(e.status == "stored" for e in store.events()[before:])
        print(
            f"[{name}] {len(snaps)} datasets fetched: {new} new/changed, "
            f"{len(snaps) - new} unchanged"
        )
    return 1 if failures else 0


def cmd_build(args, settings) -> int:
    counts = build(settings)
    print("built:", ", ".join(f"{k} {v:,} rows" for k, v in counts.items()))
    return 0


def cmd_check(args, settings) -> int:
    results = run_checks(settings)
    report = health_markdown(results, settings)
    (settings.data_dir / "health.md").write_text(report)
    shown = results[results["status"] != "PASS"]
    print(shown.to_string(index=False) if len(shown) else "all checks PASS")
    counts = results["status"].value_counts().to_dict()
    print(
        f"PASS {counts.get('PASS', 0)} | WARN {counts.get('WARN', 0)} | "
        f"FAIL {counts.get('FAIL', 0)}  (full report: {settings.data_dir / 'health.md'})"
    )
    return 1 if counts.get("FAIL", 0) else 0


def cmd_refresh(args, settings) -> int:
    code = cmd_fetch(args, settings)
    cmd_build(args, settings)
    return max(code, cmd_check(args, settings))


def cmd_monitor(args, settings) -> int:
    from quant_research.monitor import write_snapshot

    print(write_snapshot(settings))
    return 0


def cmd_study(args, settings) -> int:
    if args.name == "pillar4":
        from quant_research.studies import pillar4, pillar4_report

        if args.open_holdout:
            from quant_research.studies import pillar4_holdout

            pillar4_holdout.run_holdout(settings)
            pillar4_report.run_holdout_report(settings)
        else:
            pillar4.run_development(settings, recompute=not args.reuse)
            pillar4_report.run(settings)
    else:
        from quant_research.studies.registry import runner

        runner(args.name)(settings)
    print(f"{args.name}: results written to README.md and reports/{args.name}/")
    return 0


def cmd_ledger(args, settings) -> int:
    from quant_research.forecast import commands

    path = Path(args.ledger) if args.ledger else settings.root / commands.LEDGER_FILE
    if args.action == "verify":
        return commands.verify(settings.root, path, args.against)
    from quant_research.forecast.raw_source import RawStoreSource

    source = RawStoreSource(RawStore(settings.raw_dir))
    if args.action == "log":
        from quant_research.studies import pillar12_p11

        return commands.log(settings.root, path, list(pillar12_p11.from_settings(settings)),
                            dry_run=args.dry_run, source=source)  # fmt: skip
    return commands.resolve(path, source, args.dry_run)


def cmd_app(args, settings) -> int:
    """Start the Streamlit app (needs the optional group: uv sync --group app)."""
    if importlib.util.find_spec("streamlit") is None:
        print("The app needs Streamlit: run `uv sync --group app` first.", file=sys.stderr)
        return 1
    script = Path(__file__).parent / "app" / "main.py"
    return subprocess.call([sys.executable, "-m", "streamlit", "run", str(script)])


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="qrf", description="quant-research-framework data tools")
    sub = p.add_subparsers(dest="command", required=True)
    for name, fn in [("fetch", cmd_fetch), ("refresh", cmd_refresh)]:
        sp = sub.add_parser(name)
        sp.add_argument("--source", nargs="+", choices=list(COLLECTORS), default=DEFAULT_SOURCES)
        sp.set_defaults(func=fn)
    sub.add_parser("build").set_defaults(func=cmd_build)
    sub.add_parser("check").set_defaults(func=cmd_check)
    sub.add_parser("monitor").set_defaults(func=cmd_monitor)
    sub.add_parser("app", help="open the engine lab and study explorer").set_defaults(func=cmd_app)
    lg = sub.add_parser("ledger", help="forecast ledger: verify, log, resolve (Pillar 12)")
    lg.add_argument("action", choices=["verify", "log", "resolve"])
    lg.add_argument("--ledger", help="ledger file (default: ledger/forecasts.jsonl)")
    lg.add_argument("--against", help="verify: also check the file only grew since this git ref")
    lg.add_argument("--dry-run", action="store_true", help="log/resolve: show, do not write")
    lg.set_defaults(func=cmd_ledger)
    st = sub.add_parser("study")
    from quant_research.studies.registry import discover

    # pillar4 has its own flags; every other study declares STUDY_NAME in its module
    st.add_argument("name", choices=sorted({"pillar4", *discover()}))
    st.add_argument("--reuse", action="store_true", help="pillar4: reuse cached trial returns")
    st.add_argument(
        "--open-holdout", action="store_true", help="pillar4: open the sealed holdout (once only)"
    )
    st.set_defaults(func=cmd_study)
    args = p.parse_args(argv)
    return args.func(args, load_settings())


if __name__ == "__main__":
    sys.exit(main())
