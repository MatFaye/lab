"""Command-line interface for :mod:`tabular_audit`.

Each subcommand reads a delimited text file with a header row (``-`` reads
stdin) and prints a JSON report::

    tabular-audit bipartite data.csv --source-col lab --cond-col assay
    tabular-audit duplicates data.csv --source-col lab --item-col seq --val-col y
    tabular-audit kgram-cluster data.csv --item-col seq -k 15
    tabular-audit contract data.csv --val-col y --lo 0 --hi 100

The delimiter is a tab for ``.tsv``/``.tab`` files and a comma otherwise;
override it with ``--delimiter``. Exit status is 0 on success, 2 on a usage
or input error (the message goes to stderr).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, TextIO

from . import __version__
from .core import (
    audit_bipartite_connectivity,
    audit_cross_source_duplicates,
    audit_data_contract,
    cluster_shared_kgrams,
    kgram_fit_id,
    summarize_cross_source_duplicates,
)

PROG = "tabular-audit"
_FLAGS = ("high_risk_family_duplicate", "shared_item_and_value", "shared_item")


class InputError(ValueError):
    """Unreadable input, a missing or duplicated column; reported without a traceback."""


# --------------------------------------------------------------------------- #
# Input
# --------------------------------------------------------------------------- #
def _resolve_delimiter(path: str, explicit: str | None) -> str:
    if explicit is None:
        return "\t" if path.lower().endswith((".tsv", ".tab")) else ","
    if explicit in ("\\t", "tab", "TAB"):
        return "\t"
    if len(explicit) != 1:
        raise InputError(f"delimiter must be one character, got {explicit!r}")
    return explicit


def _parse_table(
    handle: TextIO, name: str, required: Sequence[str], delimiter: str
) -> list[dict[str, Any]]:
    reader = csv.DictReader(handle, delimiter=delimiter)
    try:
        fieldnames = reader.fieldnames
        if fieldnames is None:
            raise InputError(f"{name} is empty; expected a header row")
        header = [field.replace("\ufeff", "").strip() for field in fieldnames]
        counts = Counter(header)
        duplicated = [col for col in counts if counts[col] > 1]
        if duplicated:
            # csv.DictReader keeps only the last of same-named columns, which
            # would silently drop data; refuse before reading any row.
            raise InputError(
                f"duplicate column name(s) {', '.join(map(repr, duplicated))} in {name} "
                "after stripping whitespace and BOM; rename them so each column is unique"
            )
        reader.fieldnames = header
        missing = [col for col in required if col not in header]
        if missing:
            raise InputError(
                f"missing column(s) {', '.join(map(repr, missing))} in {name}; "
                f"available: {', '.join(map(repr, header))}"
            )
        return list(reader)
    except csv.Error as exc:
        raise InputError(f"cannot parse {name} at line {reader.line_num}: {exc}") from None


def _read_rows(path: str, required: Sequence[str], delimiter: str | None) -> list[dict[str, Any]]:
    delim = _resolve_delimiter(path, delimiter)
    if path == "-":
        return _parse_table(sys.stdin, "<stdin>", required, delim)
    try:
        with open(path, newline="", encoding="utf-8-sig") as handle:
            return _parse_table(handle, path, required, delim)
    except FileNotFoundError:
        raise InputError(f"no such file: {path}") from None
    except IsADirectoryError:
        raise InputError(f"is a directory, not a file: {path}") from None
    except UnicodeDecodeError as exc:
        raise InputError(f"{path} is not UTF-8 text ({exc.reason})") from None


# --------------------------------------------------------------------------- #
# Subcommands
# --------------------------------------------------------------------------- #
def _cmd_bipartite(args: argparse.Namespace) -> dict[str, Any]:
    rows = _read_rows(args.input, [args.source_col, args.cond_col], args.delimiter)
    return audit_bipartite_connectivity(rows, args.source_col, args.cond_col)


def _cmd_duplicates(args: argparse.Namespace) -> dict[str, Any]:
    required = [args.source_col, args.item_col]
    if args.val_col is not None:
        required.append(args.val_col)
    if args.cond_col is not None:
        required.append(args.cond_col)
    rows = _read_rows(args.input, required, args.delimiter)
    pairs = audit_cross_source_duplicates(rows, args.source_col, args.item_col, args.val_col)
    flag_counts = Counter(pair["flag"] for pair in pairs)
    summary = summarize_cross_source_duplicates(
        rows, args.source_col, args.item_col, args.val_col, args.cond_col
    )
    return {
        "n_overlapping_pairs": len(pairs),
        "flag_counts": {flag: flag_counts.get(flag, 0) for flag in _FLAGS},
        "stratified": summary,
        "pairs": pairs if args.top is None else pairs[: args.top],
    }


def _cmd_kgram_cluster(args: argparse.Namespace) -> dict[str, Any]:
    rows = _read_rows(args.input, [args.item_col], args.delimiter)
    items: list[str] = []
    for row in rows:
        raw = row.get(args.item_col)
        if raw is None or not raw.strip():
            continue
        items.append(raw if args.no_normalize else raw.strip().upper())
    fit_id = kgram_fit_id(items, k=args.k)
    mapping = cluster_shared_kgrams(items, k=args.k, namespace=fit_id if args.namespaced else None)
    sizes = Counter(mapping.values())
    return {
        "k": args.k,
        "fit_id": fit_id,
        "label_scope": (
            "labels are local to this fit (fit_id); never compare them across runs or files"
        ),
        "n_items": len(mapping),
        "n_clusters": len(sizes),
        "n_multi_member_clusters": sum(1 for n in sizes.values() if n > 1),
        "largest_cluster_size": max(sizes.values(), default=0),
        "mapping": mapping,
    }


def _cmd_contract(args: argparse.Namespace) -> dict[str, Any]:
    rows = _read_rows(args.input, [args.val_col], args.delimiter)
    return audit_data_contract(rows, args.val_col, lo=args.lo, hi=args.hi)


# --------------------------------------------------------------------------- #
# Parser and entry point
# --------------------------------------------------------------------------- #
def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def _non_negative_int(text: str) -> int:
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be >= 0, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the ``tabular-audit`` argument parser."""
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("input", help="CSV/TSV file with a header row, or '-' for stdin")
    common.add_argument(
        "-d",
        "--delimiter",
        default=None,
        help="field delimiter (default: tab for .tsv/.tab, else comma; '\\t' or 'tab' for tab)",
    )
    common.add_argument(
        "-o", "--output", default=None, metavar="PATH", help="write the JSON here instead of stdout"
    )
    common.add_argument(
        "--indent",
        type=_non_negative_int,
        default=2,
        help="JSON indent width; 0 prints one line (default: 2)",
    )

    parser = argparse.ArgumentParser(
        prog=PROG,
        description="Audit multi-source tabular regression datasets before ML modeling.",
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True, metavar="COMMAND")

    p = sub.add_parser(
        "bipartite",
        parents=[common],
        help="connectivity of the source-condition bipartite graph",
        description="Union-Find connectivity audit of the source-condition bipartite graph.",
    )
    p.add_argument("--source-col", required=True, help="column naming the data source")
    p.add_argument("--cond-col", required=True, help="column naming the experimental condition")
    p.set_defaults(handler=_cmd_bipartite)

    p = sub.add_parser(
        "duplicates",
        parents=[common],
        help="items (and values) shared across sources",
        description="Flag source pairs that share normalised items and (item, value) pairs.",
    )
    p.add_argument("--source-col", required=True, help="column naming the data source")
    p.add_argument("--item-col", required=True, help="column identifying the item")
    p.add_argument("--val-col", default=None, help="optional numeric value column")
    p.add_argument(
        "--cond-col",
        default=None,
        help="optional condition column; adds the (item, condition) analytical-unit level",
    )
    p.add_argument(
        "--top", type=_non_negative_int, default=None, help="only list the first N pairs"
    )
    p.set_defaults(handler=_cmd_duplicates)

    p = sub.add_parser(
        "kgram-cluster",
        parents=[common],
        help="cluster items sharing a contiguous k-gram",
        description="Union-Find clustering of items that share at least one contiguous k-gram.",
    )
    p.add_argument("--item-col", required=True, help="column holding the strings to cluster")
    p.add_argument("-k", type=_positive_int, default=15, help="k-gram length (default: 15)")
    p.add_argument(
        "--no-normalize",
        action="store_true",
        help="use cells as-is instead of stripping and upper-casing them",
    )
    p.add_argument(
        "--namespaced",
        action="store_true",
        help="prefix every label with the fit id ('kgfit-.../KG15_00001')",
    )
    p.set_defaults(handler=_cmd_kgram_cluster)

    p = sub.add_parser(
        "contract",
        parents=[common],
        help="numeric range contract for a value column",
        description="Count missing, non-numeric, non-finite and out-of-range values.",
    )
    p.add_argument("--val-col", required=True, help="numeric column to check")
    p.add_argument(
        "--lo",
        type=float,
        default=0.0,
        help="inclusive lower bound (default: 0; '--lo=-inf' for none)",
    )
    p.add_argument(
        "--hi",
        type=float,
        default=100.0,
        help="inclusive upper bound (default: 100; '--hi=inf' for none)",
    )
    p.set_defaults(handler=_cmd_contract)
    return parser


def _emit(result: Any, output: str | None, indent: int) -> None:
    text = json.dumps(result, indent=indent or None, allow_nan=False) + "\n"
    if output is None:
        sys.stdout.write(text)
    else:
        Path(output).write_text(text, encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return its exit status."""
    args = build_parser().parse_args(argv)
    handler: Callable[[argparse.Namespace], Any] = args.handler
    try:
        _emit(handler(args), args.output, args.indent)
    except (InputError, ValueError, OSError) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
