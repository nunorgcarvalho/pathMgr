"""``python -m pathmgr check PLAN -o RESULTS``: evaluate a compiled plan's symbolic claims."""

from __future__ import annotations

import argparse
import sys
from collections import Counter


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m pathmgr")
    sub = parser.add_subparsers(dest="command", required=True)
    check = sub.add_parser("check", help="evaluate the symbolic claims of a compiled plan (psgs.plan/1)")
    check.add_argument("plan", help="the compiled plan JSON")
    check.add_argument("-o", "--output", required=True, help="result records, one JSON object per line")
    check.add_argument("--claim", action="append", metavar="LABEL", help="only this claim (repeatable)")
    args = parser.parse_args(argv)

    from .genetics.plan import PlanError
    from .genetics.statements import check_file

    try:
        results = check_file(args.plan, args.output, args.claim)
    except (OSError, ValueError, PlanError) as err:
        print(f"pathmgr check: {err}", file=sys.stderr)
        return 2
    counts = Counter(r.verdict for r in results)
    summary = ", ".join(f"{n} {v}" for v, n in sorted(counts.items())) or "no symbolic claims"
    print(f"pathmgr check: {len(results)} records ({summary}) -> {args.output}")
    return 1 if counts.get("error") else 0


if __name__ == "__main__":
    sys.exit(main())
