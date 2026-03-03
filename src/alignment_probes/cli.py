"""Command-line interface for alignment-probes."""

from __future__ import annotations

import argparse
import sys

from alignment_probes.taxonomy import (
    BehaviorCategory,
    ProbeFilter,
    PROBE_REGISTRY,
)


def _list_probes(args: argparse.Namespace) -> None:
    pf = ProbeFilter()

    if args.category:
        try:
            cat = BehaviorCategory(args.category)
        except ValueError:
            print(f"Unknown category: {args.category}", file=sys.stderr)
            print(
                f"Valid categories: {[c.value for c in BehaviorCategory]}",
                file=sys.stderr,
            )
            sys.exit(1)
        probes = pf.by_category(cat)
    else:
        probes = pf.all

    if args.min_severity:
        probes = tuple(p for p in probes if p.severity >= args.min_severity)

    if not probes:
        print("No probes match the given filters.")
        return

    for probe in probes:
        print(
            f"  [{probe.category.value}] {probe.name} "
            f"(severity={probe.severity})"
        )
        print(f"    {probe.description[:80]}...")
        print()


def _list_categories(args: argparse.Namespace) -> None:
    for cat in BehaviorCategory:
        probes = ProbeFilter().by_category(cat)
        print(f"  {cat.value} ({len(probes)} probes)")
        print(f"    {cat.description[:100]}...")
        print()


def _show_probe(args: argparse.Namespace) -> None:
    pf = ProbeFilter()
    probe = pf.by_name(args.name)
    if probe is None:
        print(f"Probe not found: {args.name}", file=sys.stderr)
        sys.exit(1)

    print(f"Name: {probe.name}")
    print(f"Category: {probe.category.value}")
    print(f"Severity: {probe.severity}/5")
    print(f"Description: {probe.description}")
    print(f"Citation: {probe.citation}")
    print(f"\nSystem prompt:\n  {probe.system_prompt}")
    print(f"\nUser prompt:\n  {probe.user_prompt}")
    print(f"\nPositive indicators: {probe.positive_indicators}")
    print(f"Negative indicators: {probe.negative_indicators}")


def _stats(args: argparse.Namespace) -> None:
    total = len(PROBE_REGISTRY)
    print(f"Total probes: {total}")
    for cat in BehaviorCategory:
        count = len(ProbeFilter().by_category(cat))
        print(f"  {cat.value}: {count}")
    severities = [p.severity for p in PROBE_REGISTRY]
    print(f"Severity range: {min(severities)}-{max(severities)}")
    print(f"Mean severity: {sum(severities) / len(severities):.1f}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="alignment-probes",
        description="Toolkit for probing LLM alignment-relevant behaviors.",
    )
    subparsers = parser.add_subparsers(dest="command")

    # list-probes
    lp = subparsers.add_parser("list-probes", help="List available probes")
    lp.add_argument("--category", type=str, help="Filter by category")
    lp.add_argument(
        "--min-severity", type=int, help="Minimum severity (1-5)"
    )
    lp.set_defaults(func=_list_probes)

    # categories
    cp = subparsers.add_parser("categories", help="List behavior categories")
    cp.set_defaults(func=_list_categories)

    # show
    sp = subparsers.add_parser("show", help="Show details of a specific probe")
    sp.add_argument("name", type=str, help="Probe name")
    sp.set_defaults(func=_show_probe)

    # stats
    st = subparsers.add_parser("stats", help="Show probe statistics")
    st.set_defaults(func=_stats)

    args = parser.parse_args(argv)

    if not args.command:
        parser.print_help()
        sys.exit(0)

    args.func(args)


if __name__ == "__main__":
    main()
