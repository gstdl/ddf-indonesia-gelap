"""Measure PowerPoint's own text layout and check the built deck against the browser's.

    baselines  Build one line per font signature (fonts and sizes in a line) used by the deck, export it through
               PowerPoint as PDF, and write pptx/baseline_offsets.json: box top to baseline, in CSS pixels.
    wraps      Build and export the deck, and list in pptx/wrap_overrides.json the text blocks PowerPoint wraps
               differently from the browser; the build gives those explicit line breaks.
    verify     Export 20261208_DDF.pptx through PowerPoint as PDF and compare every character's origin with the
               browser's (tmp/ddf/layout.json), then compare each page, rasterised at 1280x720, with a reference screenshot
               of the HTML slide in REF (slide_01.png ...). Writes side-by-side diffs to REF/../pptx_diff/.

Needs Microsoft PowerPoint for Mac (driven by AppleScript; files go through its sandbox container) and the fonts from
pptx/make_fonts.py installed. Usage, from the repository root:
    uv run --with python-pptx --with fonttools --with pymupdf --with pillow --with numpy --with shapely \
        python presentations/2026-12-08/pptx/calibrate.py baselines|verify
"""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pymupdf
from PIL import Image
from pptx import Presentation
from pptx.util import Emu

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_pptx as build  # noqa: E402

CONTAINER = Path.home() / "Library" / "Containers" / "com.microsoft.Powerpoint" / "Data"
ROOT = build.HERE.parents[2]
REF = ROOT / "tmp" / "ddf" / "ref"
DIFF = ROOT / "tmp" / "ddf" / "pptx_diff"
SCRATCH = ROOT / "tmp" / "ddf" / "cal"


def export_pdf(pptx: Path) -> Path:
    """Open the deck in PowerPoint, save it as PDF, return the PDF's path (copied to SCRATCH).

    PowerPoint leaves hidden slides out of the PDF, so a copy with every slide shown is exported."""
    deck = Presentation(pptx)
    for slide in deck.slides:
        slide._element.attrib.pop("show", None)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    shown = SCRATCH / f"shown_{pptx.name}"
    deck.save(shown)
    # A fresh name per export: re-opening a just-closed file of the same name can stall PowerPoint.
    inbox = CONTAINER / f"{pptx.stem}_{time.time_ns()}.pptx"
    outbox = inbox.with_suffix(".pdf")
    shutil.copy(shown, inbox)
    outbox.unlink(missing_ok=True)
    script = f'''
    with timeout of 600 seconds
      tell application "Microsoft PowerPoint"
        open POSIX file "{inbox}"
        delay 2
        set p to active presentation
        save p in POSIX file "{outbox}" as save as PDF
        close p saving no
      end tell
    end timeout'''
    subprocess.run(["osascript", "-e", script], check=True)
    SCRATCH.mkdir(parents=True, exist_ok=True)
    result = SCRATCH / f"{pptx.stem}.pdf"
    shutil.copy(outbox, result)
    inbox.unlink()
    outbox.unlink()
    return result


def pdf_chars(page) -> list[tuple[str, float, float]]:
    scale = build.SLIDE_W / page.rect.width
    chars = []
    for block in page.get_text("rawdict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                for ch in span["chars"]:
                    chars.append((ch["c"], ch["origin"][0] * scale, ch["origin"][1] * scale))
    return chars


def all_lines(layout: dict) -> list[list[dict]]:
    return [[item for item in build.merge_lines(slide["items"]) if item["k"] == "text"] for slide in layout["slides"]]


def text_samples(layout: dict) -> dict[str, dict]:
    """One example per baseline key the build needs: single lines by font signature, wrapping blocks by font
    signature and line pitch."""
    samples = {}
    for slide in layout["slides"]:
        for item in build.group_blocks(build.merge_lines(slide["items"]), slide["blocks"]):
            if item["k"] == "text":
                samples.setdefault(build.line_runs(item["chars"])[1], item)
            elif item["k"] == "textblock":
                plan = build.block_layout(item)
                if plan is None:
                    for line in item["lines"]:
                        samples.setdefault(build.line_runs(line["chars"])[1], line)
                else:
                    samples.setdefault(plan["key"], item)
    return samples


def shifted(sample: dict, dx: float, dy: float) -> dict:
    """A copy of a line or text block moved by (dx, dy)."""
    move = lambda line: {**line, "baseline": line["baseline"] + dy, "chars": [{**c, "x": c["x"] + dx, "x2": c["x2"] + dx} for c in line["chars"]]}  # noqa: E731
    if sample["k"] == "text":
        return move(sample)
    geometry = {**sample["geometry"], "x": sample["geometry"]["x"] + dx, "y": sample["geometry"]["y"] + dy}
    breaks = {b + round(dy * 2) for b in sample["breaks"]}
    return {**sample, "geometry": geometry, "lines": [move(line) for line in sample["lines"]], "breaks": breaks}


def baselines() -> None:
    """Place every sample at a known top with offset 0, export through PowerPoint, and read where its first baseline
    lands; for blocks, also check that PowerPoint keeps the browser's line pitch."""
    layout = json.loads(build.LAYOUT.read_text(encoding="utf-8"))
    deck = Presentation()
    deck.slide_width, deck.slide_height = Emu(build.SLIDE_W * build.EMU), Emu(build.SLIDE_H * build.EMU)
    placed = []  # (slide index, key, left, top, height, line count, pitch)
    slide, top = None, 720.0
    for key, sample in text_samples(layout).items():
        lines = [sample] if sample["k"] == "text" else sample["lines"]
        size = max(c["font"]["size"] for line in lines for c in line["chars"])
        pitch = (lines[1]["baseline"] - lines[0]["baseline"]) if len(lines) > 1 else 0.0
        height = size * 2 + pitch * (len(lines) - 1)
        if top + height > 700:
            slide, top = deck.slides.add_slide(deck.slide_layouts[6]), 10.0
        left = sample["geometry"]["x"] if sample["k"] == "textblock" else lines[0]["chars"][0]["x"]
        moved = shifted(sample, 20.0 - left, top - lines[0]["baseline"])
        if sample["k"] == "text":
            build.add_line(slide, moved, {key: 0.0})
        else:
            assert build.add_block(slide, moved, {key: 0.0}, hard=True)
        placed.append((len(deck.slides) - 1, key, top, height, len(lines), pitch))
        top += height + 6
    SCRATCH.mkdir(parents=True, exist_ok=True)
    path = SCRATCH / "baselines.pptx"
    deck.save(path)
    pdf = pymupdf.open(export_pdf(path))
    offsets, worst_pitch = {}, 0.0
    for index, key, top, height, count, pitch in placed:
        # Lines can start with a space, which PowerPoint's PDF does not draw, so take every character of the row.
        ys = sorted({round(c[2], 2) for c in pdf_chars(pdf[index]) if 10 <= c[1] and top <= c[2] <= top + height and c[0].strip()})
        rows = [y for i, y in enumerate(ys) if i == 0 or y - ys[i - 1] > 1.0]
        if len(rows) != count:
            raise RuntimeError(f"{key}: expected {count} lines, PowerPoint drew {len(rows)} at {rows}")
        if count > 1:
            worst_pitch = max(worst_pitch, max(abs((b - a) - pitch) for a, b in zip(rows, rows[1:])))
        offsets[key] = round(rows[0] - top, 3)
    build.OFFSETS.write_text(json.dumps(dict(sorted(offsets.items())), indent=1) + "\n", encoding="utf-8")
    print(f"wrote {build.OFFSETS} ({len(offsets)} keys); worst line-pitch error {worst_pitch:.3f} px")


def wraps() -> None:
    """Find blocks PowerPoint wraps differently from the browser and list them in wrap_overrides.json, which gives
    them explicit line breaks. Builds, exports and checks until no new block is found (at most three rounds)."""
    layout = json.loads(build.LAYOUT.read_text(encoding="utf-8"))
    overrides = set(map(tuple, json.loads(build.WRAPS.read_text(encoding="utf-8")))) if build.WRAPS.exists() else set()
    for round_number in range(1, 4):
        build.WRAPS.write_text(json.dumps(sorted(overrides), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        build.main()
        pdf = pymupdf.open(export_pdf(build.OUT))
        found = set()
        for number, (page, slide) in enumerate(zip(pdf, layout["slides"]), start=1):
            chars = pdf_chars(page)
            positions = np.array([(c[1], c[2]) for c in chars]) if chars else np.zeros((0, 2))
            for item in build.group_blocks(build.merge_lines(slide["items"]), slide["blocks"]):
                if item["k"] != "textblock" or len(item["lines"]) < 2 or build.block_layout(item) is None:
                    continue
                key = (number, build.block_key(item))
                if key in overrides:
                    continue
                for line in item["lines"]:
                    for ch in build.ligate(line["chars"]):
                        if ch["c"] != " " and (not len(positions) or np.hypot(positions[:, 0] - ch["x"], positions[:, 1] - line["baseline"]).min() > 2):
                            found.add(key)
        print(f"round {round_number}: {len(found)} blocks wrap differently: {sorted(found)}")
        if not found:
            break
        overrides |= found
    build.WRAPS.write_text(json.dumps(sorted(overrides), indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {build.WRAPS} ({len(overrides)} blocks with explicit breaks)")


def verify() -> None:
    layout = json.loads(build.LAYOUT.read_text(encoding="utf-8"))
    pdf = pymupdf.open(export_pdf(build.OUT))
    if len(pdf) != len(layout["slides"]):
        raise RuntimeError(f"PDF has {len(pdf)} pages, layout {len(layout['slides'])}")
    DIFF.mkdir(parents=True, exist_ok=True)
    errors, missing, report = [], 0, []
    for index, (page, lines) in enumerate(zip(pdf, all_lines(layout))):
        found = pdf_chars(page)
        positions = np.array([(c[1], c[2]) for c in found]) if found else np.zeros((0, 2))
        slide_errors, slide_missing = [], 0
        for line in lines:
            for ch in build.ligate(line["chars"]):
                if ch["c"] == " ":
                    continue
                distance = np.hypot(positions[:, 0] - ch["x"], positions[:, 1] - line["baseline"]) if len(positions) else np.array([])
                if not len(distance) or distance.min() > 4:
                    slide_missing += 1
                    continue
                k = int(distance.argmin())
                slide_errors.append((positions[k, 0] - ch["x"], positions[k, 1] - line["baseline"]))
        errors += slide_errors
        missing += slide_missing
        rendered = page.get_pixmap(matrix=pymupdf.Matrix(build.SLIDE_W / page.rect.width, build.SLIDE_H / page.rect.height))
        ours = np.frombuffer(rendered.samples, np.uint8).reshape(rendered.height, rendered.width, rendered.n)[:, :, :3].astype(int)
        ref = np.asarray(Image.open(REF / f"slide_{index + 1:02d}.png").convert("RGB")).astype(int)
        delta = np.abs(ours - ref).max(axis=2)
        e = np.abs(np.array(slide_errors)) if slide_errors else np.zeros((1, 2))
        report.append((index + 1, len(slide_errors), slide_missing, e[:, 0].max(), e[:, 1].max(), delta.mean(), (delta > 64).mean() * 100))
        side = np.concatenate([ref, ours, np.repeat(np.clip(delta * 3, 0, 255)[:, :, None], 3, axis=2)], axis=1).astype(np.uint8)
        Image.fromarray(side).save(DIFF / f"slide_{index + 1:02d}.png")
    print("slide  chars  missing  max|dx|px  max|dy|px  mean|diff|  %px>64")
    for row in report:
        print(f"{row[0]:>5}  {row[1]:>5}  {row[2]:>7}  {row[3]:>9.3f}  {row[4]:>9.3f}  {row[5]:>10.2f}  {row[6]:>6.2f}")
    e = np.abs(np.array(errors))
    print(f"all: {len(errors)} characters, {missing} missing, |dx| max {e[:, 0].max():.3f} p99 {np.percentile(e[:, 0], 99):.3f}, "
          f"|dy| max {e[:, 1].max():.3f} p99 {np.percentile(e[:, 1], 99):.3f} px")


if __name__ == "__main__":
    {"baselines": baselines, "wraps": wraps, "verify": verify}[sys.argv[1]]()
