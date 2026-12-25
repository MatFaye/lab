"""Verify the archived v4 PDF, embedded RGBA figures and clean-build text.

Run python reviewer/verify_pdf.py from multi-source-regression/. An optional
--pdf FILE checks an additional copy against the archived release digest.
Needs Pillow, Poppler (pdfimages, pdftotext), pdflatex and bibtex.
Only the temporary build directory receives TeX and extracted image files.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
from shutil import copyfile
import subprocess
from tempfile import TemporaryDirectory

from PIL import Image

SOURCE = Path(__file__).resolve().parents[1] / "manuscript"
RELEASE = SOURCE / "When_Do_Benchmark_Rankings_Survive_Scrutiny_FINAL_v4_20261224.pdf"
DIGEST = "c124211262569829b6bee85760172c5427453b7bac85dffab0c7d1bd91ef1c50"


def run(work, *args):
    result = subprocess.run(args, cwd=work, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        tail = result.stdout.decode("utf-8", errors="replace")[-1500:]
        raise SystemExit(f"{args[0]} failed\n{tail}")
    return result.stdout


def verify_images(work, pdf, figures, prefix):
    """Poppler lists each soft mask immediately after the corresponding RGB image."""
    listing = run(work, "pdfimages", "-list", pdf).decode().splitlines()
    images = [s.split() for s in listing if s.split() and s.split()[0].isdigit()]
    run(work, "pdfimages", "-png", pdf, prefix)
    pos = 0
    for source in figures:
        if pos >= len(images) or images[pos][2] != "image":
            raise SystemExit(f"Missing image for {source.name} in {pdf.name}")
        page, num = images[pos][:2]
        with Image.open(work / f"{prefix}-{int(num):03d}.png") as rgb:
            actual = rgb.convert("RGBA")
        pos += 1
        if pos < len(images) and images[pos][2] == "smask":
            with Image.open(work / f"{prefix}-{int(images[pos][1]):03d}.png") as mask:
                actual.putalpha(mask.convert("L"))
            pos += 1
        with Image.open(source) as src:
            if actual.size != src.size or actual.tobytes() != src.convert("RGBA").tobytes():
                raise SystemExit(f"RGBA mismatch in {pdf.name} on page {page} for {source.name}")
        print(f"{prefix}  page {page:>2}  {source.name}  {actual.width} x {actual.height}  RGBA match")
    if pos != len(images):
        raise SystemExit(f"Unexpected additional embedded image or mask in {pdf.name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", type=Path, help="Additional copy of the released v4 PDF")
    args = parser.parse_args()
    for pdf in [RELEASE] + ([args.pdf.resolve()] if args.pdf else []):
        digest = sha256(pdf.read_bytes()).hexdigest()
        if digest != DIGEST:
            raise SystemExit(f"Release SHA-256 mismatch for {pdf.name} ({digest})")
        print(f"{pdf.name}  SHA-256 {digest}")

    figures = sorted(SOURCE.glob("fig[1-4]_*.png"))
    if [f.name[:4] for f in figures] != ["fig1", "fig2", "fig3", "fig4"]:
        raise SystemExit("Expected one source PNG for each of Figures 1–4")
    with TemporaryDirectory(prefix="verify-v4-") as directory:
        work = Path(directory)
        for path in [SOURCE / "main.tex", SOURCE / "references.bib", *figures]:
            copyfile(path, work / path.name)
        tex = ["pdflatex", "-no-shell-escape", "-halt-on-error", "-interaction=nonstopmode", "main.tex"]
        for cmd in (tex, ["bibtex", "main"], tex, tex):
            run(work, *cmd)
        build = work / "main.pdf"
        verify_images(work, RELEASE, figures, "release")
        verify_images(work, build, figures, "rebuild")
        # PDF metadata, font subsets and rendering can vary across TeX releases.
        texts = [run(work, "pdftotext", "-enc", "UTF-8", pdf, "-") for pdf in (RELEASE, build)]
        if not texts[0].strip() or texts[0].split() != texts[1].split():
            raise SystemExit("Extracted text differs between release and clean build")
        mode = "byte-for-byte" if texts[0] == texts[1] else "after whitespace normalization"
        print(f"PASS  Extracted text matches {mode}. All four RGBA figures match in both PDFs.")


if __name__ == "__main__":
    main()
