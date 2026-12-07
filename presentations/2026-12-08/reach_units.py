"""Unit chart for the reach slide: one square per hand-coded post, filled with its reach, outlined if its reach is zero.

Groups come from scripts/findings4_hoax_reach.py (hand-coded columns in data/kanzi/rebuilt_hoax_dataset_exact.xlsx):
- Hoax, not AI: the coder's "Hoax but not AI" label.
- AI-made: "documented AI", in scope, not spam, not promotion, fact-check result other than "no match found".
No post in either group has a fact-check verdict (all are "insufficient evidence" or "not applicable"), so the slide
does not call the AI-made row hoaxes. Six sample posts show their first image (cached in tmp/media) and an excerpt,
with links and handles removed. The slide carries the title and the footnote, so the chart has neither.

Run from the repo root: uv run --with matplotlib --with openpyxl --with requests python presentations/2026-12-08/reach_units.py
Writes presentations/2026-12-08/08_reach_units.png and prints every number it draws.
"""

import re
import sys
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from PIL import Image  # noqa: E402

from findings4_hoax_reach import ACCENT, DATASET, GRAY, WHITE, groups  # noqa: E402

LABELS = ["Hoax, not AI", "AI-made"]  # row labels, in the order groups() returns them
SIZE, GAP = 0.86, 0.14  # square side and gap, in data units (one post per unit)
ROW_Y = {0: 0.0, 1: -1.9}  # bottom of each group's row
MEDIA = ROOT / "tmp" / "media"
# Sample posts by dataset row: (callout left x, callout top y, excerpt wrap width). Callouts above the first row and
# below the second, so connectors do not cross: in each row the most-reached posts and posts with zero reach.
SAMPLES = {27: (0.0, 4.2, 18), 497: (4.5, 4.2, 18), 35: (9.0, 4.2, 18), 487: (13.4, 4.2, 18), 13: (0.0, -2.5, 20), 7: (4.4, -2.5, 20), 25: (8.8, -2.5, 20), 0: (13.2, -2.5, 20)}
IMAGE_HEIGHT = 2.1  # callout image height (data units)


def image(url: str) -> Image.Image:
    path = MEDIA / url.rsplit("/", 1)[1]
    if not path.exists():
        MEDIA.mkdir(parents=True, exist_ok=True)
        response = requests.get(f"{url}?name=small", timeout=30)
        response.raise_for_status()
        path.write_bytes(response.content)
    return Image.open(path)


def excerpt(text: str, width: int) -> str:
    """Post text without links or account handles, shortened to about 90 characters, in straight quotes, wrapped."""
    text = " ".join(re.sub(r"https?://\S+|@\w+", "", text).split())
    text = re.sub(r"\s+([,.!?])", r"\1", text)
    text = re.sub(r"\s*\.{3,}\s*", "... ", text).strip()
    short = textwrap.shorten(text, width=90, placeholder=" ...").replace("... ...", "...")
    return "\n".join(textwrap.wrap(f'"{short}"', width))


def callout(ax, post: pd.Series, square_x: float, square_y: float, left: float, top: float, width: int, color: str) -> None:
    """Image and excerpt of one post, joined to its square by a line."""
    picture = image(post["Media URLs"].split(",")[0].strip())
    image_width = IMAGE_HEIGHT * picture.width / picture.height
    bottom = top - IMAGE_HEIGHT
    ax.imshow(picture, extent=(left, left + image_width, bottom, top), zorder=3)
    ax.add_patch(FancyBboxPatch((left, bottom), image_width, IMAGE_HEIGHT, boxstyle="square,pad=0", facecolor="none",
                                edgecolor=color, linewidth=1.5, zorder=4))
    reach = post["Reach (new)"]
    ax.text(left + image_width + 0.15, top, f"{reach:,} reached" if reach else "Zero reach", va="top", fontsize=11.5,
            fontweight="bold", color=color)
    ax.text(left + image_width + 0.15, top - 0.42, excerpt(post["Full Text"], width), va="top", fontsize=10.5, color=WHITE,
            linespacing=1.35)
    from_top = top > square_y  # callout above the row: join the square's top edge to the image's bottom
    ax.plot([square_x + SIZE / 2, left + image_width / 2], [square_y + SIZE, bottom] if from_top else [square_y, top],
            color=color, linewidth=1.2, zorder=2)


def main() -> None:
    by_group = groups(pd.read_excel(DATASET))
    fig, ax = plt.subplots(figsize=(15.0, 6.6))
    fig.subplots_adjust(left=0.17, right=0.99, top=0.99, bottom=0.01)
    for row, ((name, group), label, color) in enumerate(zip(by_group.items(), LABELS, (GRAY, ACCENT))):
        ordered = group.assign(order=-group["Reach (new)"]).sort_values(["order"], kind="stable")
        spread = int((ordered["Reach (new)"] > 0).sum())
        print(f"{name} -> {label}: {spread} of {len(ordered)} with any reach; reach {ordered['Reach (new)'].tolist()}; "
              f"fact-check results {ordered['fact_check_result'].value_counts().to_dict()}")
        y = ROW_Y[row]
        for i, (index, post) in enumerate(ordered.iterrows()):
            value = post["Reach (new)"]
            ax.add_patch(FancyBboxPatch((i + GAP / 2, y), SIZE, SIZE, boxstyle="round,pad=0,rounding_size=0.06",
                                        facecolor=color if value else "none", edgecolor=color, linewidth=1.5))
            if value:
                ax.text(i + 0.5, y + SIZE / 2, f"{value:,}", ha="center", va="center", fontsize=11.5,
                        fontweight="bold", color="#000000")
            if index in SAMPLES:
                left, top, width = SAMPLES[index]
                print(f"sample: row {index}, square {i + 1}, reach {value}")
                callout(ax, post, i + GAP / 2, y, left, top, width, color)
        ax.text(-0.4, y + SIZE / 2, f"{label} (n={len(ordered)})\n{spread} of {len(ordered)} with any reach", ha="right",
                va="center", fontsize=15, color=WHITE, linespacing=1.4)
    ax.set_xlim(0, 17.6)
    ax.set_ylim(-5.0, 4.4)
    ax.set_aspect("equal")
    ax.axis("off")
    out = HERE / "08_reach_units.png"
    fig.savefig(out, dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05, metadata={"Software": None})
    plt.close(fig)
    print(f"wrote {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
