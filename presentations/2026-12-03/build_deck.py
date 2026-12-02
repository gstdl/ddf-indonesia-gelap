"""Build deck.html: one self-contained HTML deck in the fellowship theme, with no external requests.

Run from the repo root: uv run python presentations/2026-12-03/build_deck.py
Needs poppler's `pdfimages` and the fellowship deck PDF in the repo root; the slide background
(dark grid and photo mosaic) is taken from that PDF. Fonts are Hanken Grotesk (assets/fonts, SIL OFL),
the open release of the deck's HK Grotesk. Charts are the PNGs that charts.py writes.
Keys: arrows, PageUp/PageDown, Home/End; N toggles speaker notes; print to PDF gives one slide per page.
"""

import base64
import subprocess
import tempfile
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
# The fellowship deck the theme follows; page 2 carries the shared slide background.
THEME_PDF = ROOT / "Understanding Transformation of Hoaxes pre- and during AI-generated era to protect Democracy.pdf"
THEME_PAGE = 2


def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def background_uri() -> str:
    """The background JPEG embedded in THEME_PDF, as a data URI."""
    if not THEME_PDF.exists():
        raise FileNotFoundError(f"theme PDF not found: {THEME_PDF}")
    with tempfile.TemporaryDirectory() as folder:
        prefix = Path(folder) / "background"
        subprocess.run(
            ["pdfimages", "-j", "-f", str(THEME_PAGE), "-l", str(THEME_PAGE), str(THEME_PDF), str(prefix)],
            check=True,
        )
        images = sorted(Path(folder).glob("background-*.jpg"))
        if len(images) != 1:
            raise ValueError(f"expected one JPEG on page {THEME_PAGE}, found {len(images)}")
        return data_uri(images[0], "image/jpeg")


def main() -> None:
    fonts = HERE / "assets" / "fonts"
    html = Template((HERE / "deck.template.html").read_text()).substitute(
        background=background_uri(),
        font_regular=data_uri(fonts / "HankenGrotesk-latin.woff2", "font/woff2"),
        font_italic=data_uri(fonts / "HankenGrotesk-Italic-latin.woff2", "font/woff2"),
        chart_timeline=data_uri(HERE / "01_export_timeline.png", "image/png"),
        chart_keywords=data_uri(HERE / "02_keywords.png", "image/png"),
        chart_topics=data_uri(HERE / "03_topics.png", "image/png"),
        chart_actors=data_uri(HERE / "04_actors.png", "image/png"),
        chart_forms=data_uri(HERE / "05_archive_forms.png", "image/png"),
    )
    out = HERE / "deck.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
