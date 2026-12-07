"""Build 20261208_DDF.html: one self-contained HTML deck in the fellowship theme, with no external requests.

Run from the repo root (after charts.py): uv run python presentations/2026-12-08/build_deck.py
Needs poppler's `pdfimages` and the fellowship deck PDF in the repo root; the slide background
(dark grid and photo mosaic) is taken from that PDF, as in the 3 December deck. Fonts are the
3 December deck's Hanken Grotesk files. Charts are PNGs from charts.py and the pipeline walkthrough;
assets/ holds Komdigi's press photo (and the Canva timeline charts.py crops photos from).
Example photos come from the pipeline's downloaded media (data/raw/media, kept out of git); none shows an
account handle.
Keys: arrows, PageUp/PageDown, Home/End; N toggles speaker notes; print to PDF gives one slide per page.
"""

import base64
import subprocess
import tempfile
from io import BytesIO
from pathlib import Path
from string import Template

from PIL import Image

HERE = Path(__file__).resolve().parent
PRESENTATIONS = HERE.parent
ROOT = PRESENTATIONS.parent
THEME_PDF = ROOT / "Understanding Transformation of Hoaxes pre- and during AI-generated era to protect Democracy.pdf"
THEME_PAGE = 2
FONTS = PRESENTATIONS / "2026-12-03" / "assets" / "fonts"
WALKTHROUGH = PRESENTATIONS / "pipeline-walktrough-charts"
MEDIA = ROOT / "data" / "raw" / "media"
# Template key -> image embedded in the deck as is.
IMAGES = {
    "chart_fact_checks_yearly": HERE / "01_fact_checks_yearly.png",
    "chart_movement_volume": HERE / "02_movement_volume.png",
    "chart_topics": HERE / "03_topics_by_insight.png",
    "chart_export_timeline": HERE / "04_export_timeline.png",
    "chart_protest_fact_checks": HERE / "05_protest_fact_checks.png",
    "chart_accounts_network": HERE / "06_accounts_network.png",
    "chart_ai_top_words": HERE / "07_ai_top_words.png",
    "chart_detector_venn": HERE / "06_detector_venn.png",
    "chart_reach_units": HERE / "08_reach_units.png",
    "chart_fact_check_speed": HERE / "09_fact_check_speed.png",
    "chart_accounts_top_network": HERE / "accounts_top_network.png",
    "chart_export_platforms": HERE / "04_export_platforms.png",
    "komdigi_speech": HERE / "assets" / "komdigi_label_speech.jpg",
    **{f"event_{n}": HERE / f"04_event_{n}.png" for n in range(1, 5)},
    # Fact-check article images, fetched by fact_check_thumbs.py.
    **{f"fact_check_{path.stem}": path for path in sorted((HERE / "assets" / "fact_checks").glob("*.jpg"))},
    # Public AI-content checkers (SynthID Detector, OpenAI verification), captured from their pages.
    **{f"checker_{path.stem}": path for path in sorted((HERE / "assets" / "checkers").glob("*.jpg"))},
    **{f"flag_{path.stem.replace('-', '_')}": path for path in sorted((HERE / "assets" / "flags").glob("*.png"))},
}
# Example photos: template key -> media file.
PHOTOS = {
    "photo_hoax_salary": "1954151202419270092.jpg",
    "photo_kompas": "1961092111060881672.jpg",
    "photo_ai_poster": "1959138699037614552.jpg",
    "photo_ai_cartoon": "1963263168286687481.jpg",
    "photo_caption_flag_example": "1959787041333600304.jpg",
    "photo_image_flag_example": "1960241645540266323.jpg",
}
PHOTO_WIDTH = 480
# Lucide icons (ISC licence, assets/icons/LICENSE), inlined as SVG so the PowerPoint converter draws them as shapes.
ICONS = HERE / "assets" / "icons"
MIME = {".png": "image/png", ".jpg": "image/jpeg"}


def data_uri(path: Path, mime: str) -> str:
    return f"data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"


def photo_uri(name: str) -> str:
    """A media file shrunk to PHOTO_WIDTH, as a JPEG data URI."""
    with Image.open(MEDIA / name) as source:
        image = source.convert("RGB")
    image.thumbnail((PHOTO_WIDTH, PHOTO_WIDTH * 2))
    buffer = BytesIO()
    image.save(buffer, "JPEG", quality=82)
    return f"data:image/jpeg;base64,{base64.b64encode(buffer.getvalue()).decode()}"


def icon_svg(path: Path) -> str:
    """A Lucide icon as inline SVG without its licence comment or fixed size; CSS (.icon) sizes and colours it."""
    svg = path.read_text()
    svg = svg[svg.index("<svg"):]
    for attr in ('  width="24"\n', '  height="24"\n'):
        svg = svg.replace(attr, "")
    return svg.replace('class="lucide ', 'class="icon lucide ').replace('aria-hidden="true"', "") .strip()


def background_uri() -> str:
    """The background JPEG embedded in THEME_PDF, as a data URI."""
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
    html = Template((HERE / "deck.template.html").read_text()).substitute(
        background=background_uri(),
        font_regular=data_uri(FONTS / "HankenGrotesk-latin.woff2", "font/woff2"),
        font_italic=data_uri(FONTS / "HankenGrotesk-Italic-latin.woff2", "font/woff2"),
        **{key: data_uri(path, MIME[path.suffix]) for key, path in IMAGES.items()},
        **{key: photo_uri(name) for key, name in PHOTOS.items()},
        **{"icon_" + path.stem.replace("-", "_"): icon_svg(path) for path in sorted(ICONS.glob("*.svg"))},
    )
    out = HERE / "20261208_DDF.html"
    out.write_text(html)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
