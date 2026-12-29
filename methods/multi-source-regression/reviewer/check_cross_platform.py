"""Cross-platform (Windows / macOS / Linux) verification summary for MatFaye/lab.

Runs without Make or TeX and checks the release PDF digest, all 879 historical
table entries + 39-file manifest + 270 fold files, Arm C outer split/purge
certificates, and (optionally) the 1,401,255-row Arm C OOF prediction replay.

Usage:
    python methods/multi-source-regression/reviewer/check_cross_platform.py
    python methods/multi-source-regression/reviewer/check_cross_platform.py --oof PATH_TO_OOF.csv.gz
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import os
from pathlib import Path
import platform
import re
import subprocess
import sys

REVIEWER_DIR = Path(__file__).resolve().parent
MSR_ROOT = REVIEWER_DIR.parent
REPO_ROOT = MSR_ROOT.parents[1]

sys.path.insert(0, str(REVIEWER_DIR))
import verify_pdf  # noqa: E402


def run_cmd(args: list[str], cwd: Path) -> tuple[int, str]:
    proc = subprocess.run(
        args,
        cwd=cwd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    return proc.returncode, proc.stdout


def git_head() -> str:
    rc, out = run_cmd(["git", "rev-parse", "--short", "HEAD"], REPO_ROOT)
    return out.strip() if rc == 0 else "unknown"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--oof",
        type=Path,
        default=Path(os.environ["ARM_C_OOF"]) if os.environ.get("ARM_C_OOF") else None,
        help="Optional path to arm_c_oof_predictions.csv.gz for full 1.4M-row replay.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print full subprocess output even when checks pass.",
    )
    args = parser.parse_args()

    py = sys.executable
    head = git_head()
    pdf_path = verify_pdf.RELEASE
    expected_pdf_sha = verify_pdf.DIGEST
    actual_pdf_sha = sha256(pdf_path.read_bytes()).hexdigest() if pdf_path.exists() else "MISSING"

    results: list[tuple[str, bool, str, str]] = [
        ("PDF SHA-256", actual_pdf_sha == expected_pdf_sha, actual_pdf_sha[:16] + "...", ""),
    ]

    rc_t, out_t = run_cmd([py, str(REVIEWER_DIR / "verify_tables.py"), "--strict"], REPO_ROOT)
    ok_t = rc_t == 0 and "879/879 numerical entries matched" in out_t
    detail_t = "879/879 matched" if ok_t else f"exit={rc_t}"
    results.append(("verify_tables", ok_t, detail_t, out_t))

    rc_s, out_s = run_cmd([py, str(REVIEWER_DIR / "verify_arm_c.py"), "--verify-splits"], REPO_ROOT)
    ok_s = (
        rc_s == 0
        and "34,685 / 124,556" in out_s
        and bool(re.search(r"Cross-fold families\s+0 \(PASS\)", out_s))
    )
    detail_s = "34,685/124,556 & 0 cross-fold" if ok_s else f"exit={rc_s}"
    results.append(("Arm C splits", ok_s, detail_s, out_s))

    if args.oof is not None:
        if not args.oof.exists():
            results.append(("Arm C OOF 1.4M", False, f"not found: {args.oof}", ""))
        else:
            rc_o, out_o = run_cmd(
                [py, str(REVIEWER_DIR / "verify_arm_c.py"), "--oof", str(args.oof)],
                REPO_ROOT,
            )
            ok_o = (
                rc_o == 0
                and "1,401,255" in out_o
                and bool(re.search(r"Table 1\s+PASS", out_o))
                and bool(re.search(r"Table S21\s+PASS", out_o))
                and bool(re.search(r"Figure 2\s+PASS", out_o))
            )
            detail_o = "1,401,255 rows & Tab 1/S21/Fig 2 PASS" if ok_o else f"exit={rc_o}"
            results.append(("Arm C OOF 1.4M", ok_o, detail_o, out_o))

    print(f"\n=== Cross-Platform Verification ({platform.system()} | Python {platform.python_version()} | HEAD {head}) ===")
    all_ok = True
    for name, ok, detail, raw_out in results:
        tag = "[PASS]" if ok else "[FAIL]"
        print(f"{tag:<8} {name:<16} -> {detail}")
        if (not ok or args.verbose) and raw_out:
            print("-" * 60)
            print(raw_out.strip())
            print("-" * 60)
        all_ok = all_ok and ok

    if args.oof is None:
        print("Note: pass --oof <path/to/arm_c_oof_predictions.csv.gz> to also replay all 1,401,255 OOF rows.")
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
