"""One-shot script to generate tests/fixtures/tiny_corpus/handbook.pdf.

Produces a single-page PDF on the made-up "Helix Origami Society" topic so the
tiny_corpus stays distinct from the shipped sample_docs/ corpus (Meridian
Coffee Cooperative). Run once, then keep the generated PDF checked in; the
script itself can be kept for reproducibility.
"""
from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas

TARGET = (
    Path(__file__).resolve().parent.parent
    / "tests"
    / "fixtures"
    / "tiny_corpus"
    / "handbook.pdf"
)

LINES = [
    "Helix Origami Society Handbook",
    "",
    "Chapter One: The Lantern Fold",
    "The Lantern Fold was perfected by Ada Sunn in 1993.",
    "It requires exactly twelve valley creases on washi paper.",
    "Use only 60 gram per square metre sheets for this fold.",
]


def main() -> None:
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    pdf = canvas.Canvas(str(TARGET), pagesize=LETTER)
    y = 720
    for line in LINES:
        pdf.drawString(72, y, line)
        y -= 18
    pdf.showPage()
    pdf.save()
    print(f"wrote {TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
