"""Thumbnails for the example fact checks on the hoaxes slide, from each fact-check article's header image.

Komdigi pages name their image in og:image; TurnBackHoax pages show it as the first <img> whose alt text is the
article title. Images are saved once to assets/fact_checks/<key>.jpg (shrunk to THUMB_WIDTH); existing files are
kept, so reruns do not refetch.
Fetches with curl: Komdigi's site refuses Python's HTTP client.
Run from the repo root: uv run --with pillow python presentations/2026-12-08/fact_check_thumbs.py
"""

import html
import re
import subprocess
from io import BytesIO
from pathlib import Path

from PIL import Image

HERE = Path(__file__).resolve().parent
OUT = HERE / "assets" / "fact_checks"
THUMB_WIDTH = 320
# Template key suffix -> fact-check article.
ARTICLES = {
    "dissolve_dpr": "https://turnbackhoax.id/articles/28583-salah-25-agustus-2025-bakal-ada-demo-pembubaran-dpr",
    "foreign_soldiers": "https://www.komdigi.go.id/berita/berita-hoaks/detail/hoaks-tentara-jepang-dan-australia-ikut-jaga-demonstrasi-pada-25-agustus-2025",
    "brimob_killed": "https://turnbackhoax.id/articles/28840-salah-10-brimob-tewas-dalam-pengamanan-demo",
    "jakarta_ablaze": "https://turnbackhoax.id/articles/28739-salah-video-jakarta-membara-demo-25-agustus-2025",
    "sahroni_spain": "https://www.komdigi.go.id/berita/berita-hoaks/detail/hoaks-video-ahmad-sahroni-ditangkap-polisi-spanyol",
}
USER_AGENT = "Mozilla/5.0"


def fetch(url: str) -> bytes:
    return subprocess.run(["curl", "-sfL", "--max-time", "30", "-A", USER_AGENT, url], check=True, capture_output=True).stdout


def header_image(page: str) -> str:
    og = re.search(r'<meta property="og:image" content="([^"]+)"', page)
    if og:
        return html.unescape(og.group(1))
    title = html.unescape(re.search(r"<title>(.*?)</title>", page, flags=re.S).group(1)).split("|")[0].strip()
    for src, alt in re.findall(r'<img[^>]*src="([^"]+)"[^>]*alt="([^"]*)"', page):
        if html.unescape(alt).strip() and html.unescape(alt).strip() in title:
            return src
    raise ValueError("no header image found")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for key, url in ARTICLES.items():
        path = OUT / f"{key}.jpg"
        if path.exists():
            continue
        src = header_image(fetch(url).decode("utf-8", "replace"))
        picture = Image.open(BytesIO(fetch(src))).convert("RGB")
        picture.thumbnail((THUMB_WIDTH, THUMB_WIDTH))
        picture.save(path, "JPEG", quality=85)
        print(f"{key}: {src} -> {path.name} {picture.size}")


if __name__ == "__main__":
    main()
