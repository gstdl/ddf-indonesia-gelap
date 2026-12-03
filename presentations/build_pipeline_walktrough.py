"""Build pipeline-walktrough.html: the Miro board "MDDRH 2026 - Notes" as a deck in the fellowship theme.

Run from the repo root: uv run python presentations/build_pipeline_walktrough.py
The theme (slide background from the fellowship PDF, Hanken Grotesk fonts) comes from
2026-12-03/build_deck.py, so both decks look the same. Needs poppler's `pdfimages`.
Keys: arrows, PageUp/PageDown, Home/End; N toggles speaker notes; print to PDF gives one slide per page.
Jumps: click a box on a flow slide to open its step slide; M (or the page counter) opens a slide menu;
type a slide number and Enter; B returns to the slide before the last jump.
The step slides' numbers are typed into the template from pipeline_walktrough_stats.py's output; their charts
are the PNGs pipeline_walktrough_charts.py writes, embedded as $chart_<file name>.
"""

import importlib.util
from pathlib import Path
from string import Template

HERE = Path(__file__).resolve().parent
THEME_DIR = HERE / "2026-12-03"
CHARTS_DIR = HERE / "pipeline-walktrough-charts"


def load_theme():
    """The 3 December deck's build module, which owns the theme helpers."""
    spec = importlib.util.spec_from_file_location("build_deck", THEME_DIR / "build_deck.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main() -> None:
    theme = load_theme()
    fonts = THEME_DIR / "assets" / "fonts"
    charts = {f"chart_{path.stem}": theme.data_uri(path, "image/png") for path in sorted(CHARTS_DIR.glob("*.png"))}
    html = Template((HERE / "pipeline-walktrough.template.html").read_text()).substitute(
        background=theme.background_uri(),
        font_regular=theme.data_uri(fonts / "HankenGrotesk-latin.woff2", "font/woff2"),
        font_italic=theme.data_uri(fonts / "HankenGrotesk-Italic-latin.woff2", "font/woff2"),
        **charts,
    )
    out = HERE / "pipeline-walktrough.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
