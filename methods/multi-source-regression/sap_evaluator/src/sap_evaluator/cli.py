"""``sap-eval``: score the 450-run grid under the locked SAP in one command.

::

    sap-eval --predictions oof_predictions.parquet --splits split_assignments.csv

reads the standardized predictions (``track, fold, seed, model, row_id,
family_id, cluster_id, y_true, y_pred``; CSV/TSV or Parquet) and split
assignments (``track, fold, row_id, family_id, cluster_id, split_role`` with
roles ``train``/``val``/``test``/``purged``; see :mod:`sap_evaluator.splits`),
then writes into ``--out-dir`` (default ``.``):

* ``sap_report.json`` - every estimate, interval, verdict, bootstrap result
  and certificate, as strict JSON with undefined values as ``"NA"``;
* ``sap_report.md`` - the publication tables (see :mod:`sap_evaluator.markdown`).

Repeated, missing or unexpected prediction keys are rejected before scoring
(exit 2) unless ``--lenient`` asks for the section 11 rule of excluding the
affected cells instead. Exit status: 0 when the reports were written, 1 with
``--require-pass`` when any certificate is not PASS or any planned cell is
ineligible or missing, 2 on a usage or input error.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from . import __version__
from .certificates import certify_splits
from .ingest import InputError, read_predictions
from .leverage import leverage_report, read_family_sizes
from .markdown import render_markdown
from .pipeline import EvaluationReport, evaluate
from .protocol import DEFAULT_PROTOCOL
from .serialize import dumps
from .splits import read_splits

__all__ = ["build_parser", "main", "run"]

PROG = "sap-eval"
JSON_NAME = "sap_report.json"
MARKDOWN_NAME = "sap_report.md"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _positive_int(text: str) -> int:
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be >= 1, got {value}")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Build the ``sap-eval`` argument parser."""
    parser = argparse.ArgumentParser(
        prog=PROG,
        description=(
            "Evaluate out-of-fold predictions of the 450-run ablation under the locked "
            "pre-unblinding SAP and write sap_report.json plus Markdown tables."
        ),
        epilog=(
            "For a pre-lock family-size audit without predictions, run sap-eval leverage --help."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--predictions", required=True, metavar="PATH", help="oof_predictions.parquet or .csv"
    )
    parser.add_argument(
        "--splits", required=True, metavar="PATH", help="split_assignments.csv (or .parquet)"
    )
    parser.add_argument(
        "--out-dir", default=".", metavar="DIR", help="directory for the reports (default: .)"
    )
    parser.add_argument(
        "--bootstrap-draws",
        type=_positive_int,
        default=None,
        metavar="N",
        help=f"override the locked {DEFAULT_PROTOCOL.bootstrap_draws:,} draws (exploration only)",
    )
    parser.add_argument("--no-bootstrap", action="store_true", help="skip the bootstrap")
    parser.add_argument(
        "--lenient",
        action="store_true",
        help="exclude cells with repeated/missing/unexpected keys instead of rejecting the input",
    )
    parser.add_argument(
        "--require-pass",
        action="store_true",
        help="exit 1 unless every certificate passes and every planned cell is eligible",
    )
    parser.add_argument(
        "-d", "--delimiter", default=None, help="CSV delimiter (default: tab for .tsv, else comma)"
    )
    parser.add_argument("-q", "--quiet", action="store_true", help="print nothing on success")
    return parser


def run(args: argparse.Namespace) -> tuple[EvaluationReport, dict[str, Any], Path, Path]:
    """Load, certify, evaluate and write both reports; returns the report and paths."""
    pred_path = Path(args.predictions)
    split_path = Path(args.splits)
    for p in (pred_path, split_path):
        if not p.is_file():
            raise InputError(f"no such file: {p}")
    delimiter = args.delimiter
    if delimiter in ("\\t", "tab"):
        delimiter = "\t"
    splits = read_splits(split_path, delimiter)
    table = read_predictions(pred_path, delimiter)
    bundle = certify_splits(
        splits.attributes,
        splits.splits,
        evaluation_rows=splits.track_rows,
        protocol=DEFAULT_PROTOCOL,
    )
    report = evaluate(
        table,
        DEFAULT_PROTOCOL,
        rosters=splits.rosters,
        certificates=bundle,
        n_bootstrap=args.bootstrap_draws,
        run_bootstrap=not args.no_bootstrap,
        strict=not args.lenient,
    )
    inputs: dict[str, Any] = {
        "predictions": {
            "name": pred_path.name,
            "sha256": _sha256(pred_path),
            "n_records": table.n_records,
        },
        "splits": {
            "name": split_path.name,
            "sha256": _sha256(split_path),
            "n_records": splits.n_records,
            "has_item_ids": splits.has_items,
            "has_sequences": splits.has_sequences,
        },
        "key_policy": "lenient (section 11 exclusion)" if args.lenient else "strict (reject)",
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / JSON_NAME
    md_path = out_dir / MARKDOWN_NAME
    payload = {"generator": f"{PROG} {__version__}", "inputs": inputs, "report": report}
    json_path.write_text(dumps(payload) + "\n", encoding="utf-8")
    md_path.write_text(render_markdown(report, inputs), encoding="utf-8")
    return report, inputs, json_path, md_path


def _all_clear(report: EvaluationReport) -> bool:
    cells_ok = report.eligibility.n_ineligible == 0 and report.eligibility.n_missing == 0
    certs_ok = report.certificates is not None and report.certificates.all_pass
    return cells_ok and certs_ok


def _leverage(argv: Sequence[str]) -> int:
    parser = argparse.ArgumentParser(
        prog=f"{PROG} leverage",
        description="Report weight amplification using only a fixed design. Output: JSON.",
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--sizes", type=Path, help="family_id,n_g CSV")
    inputs.add_argument("--roster", type=Path, help="Stage 5 outer roster CSV or CSV.gz")
    parser.add_argument(
        "--tau2",
        type=float,
        default=float("inf"),
        help="fixed variance ratio, 0 for Equal-Row, inf for Equal-Family (default)",
    )
    args = parser.parse_args(argv)
    try:
        sizes = read_family_sizes(args.roster or args.sizes, roster=args.roster is not None)
        print(dumps(leverage_report(sizes, args.tau2)))
    except (ValueError, OSError, EOFError, csv.Error) as exc:
        print(f"{parser.prog}: error: {exc}", file=sys.stderr)
        return 2
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``sap-eval``; returns the exit status."""
    if argv is None:
        argv = sys.argv[1:]
    if argv and argv[0] == "leverage":
        return _leverage(argv[1:])
    args = build_parser().parse_args(argv)
    try:
        report, _, json_path, md_path = run(args)
    except (InputError, ValueError, OSError) as exc:
        print(f"{PROG}: error: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        verdict = report.confirmatory.joint.status if report.confirmatory else "NO_TRACK_1"
        certs = report.certificates
        cert_text = "none" if certs is None else ("all PASS" if certs.all_pass else "NOT all PASS")
        print(f"wrote {json_path}")
        print(f"wrote {md_path}")
        print(f"joint verdict: {verdict}; certificates: {cert_text}")
    if args.require_pass and not _all_clear(report):
        return 1
    return 0
