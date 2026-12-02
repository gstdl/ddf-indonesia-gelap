"""Box: Image: pHash, OCR, caption. Takes the "Image" arrow of "Media type?".

Output: image posts (media_type == "image") plus
    phash              perceptual hash of the image
    media_ocr          Florence-2 <OCR> text, NaN when empty
    media_caption      Florence-2 <CAPTION> text, NaN when empty
    media_transcript   NaN (images have no audio)
    media_text         non-empty OCR and caption joined with "\n", NaN when both are empty
    keyframe_paths     NaN
    audio_path         NaN

Images are processed one at a time and closed afterwards, so memory does not grow with the number of images.
Results are saved to CHECKPOINT every CHECKPOINT_EVERY images; a stopped run resumes from there instead of
starting over. Checkpoint rows are keyed by image file and Florence revision, so a model change starts afresh.
"""

import os
from functools import cache

import imagehash
import pandas as pd
import torch
from PIL import Image
from transformers import AutoProcessor, Florence2ForConditionalGeneration

from pipeline.hf import DEVICE
from pipeline.step import DATA, progress

# Florence-2 in native transformers format (no trust_remote_code), shared with the video box.
FLORENCE_MODEL = "florence-community/Florence-2-large"
FLORENCE_REVISION = "4271c66b88cdbc05735372ec13b2360108de5317"
# Generation budget for one OCR or caption answer.
FLORENCE_MAX_NEW_TOKENS = 1024
# Beam search width (deterministic decoding).
FLORENCE_NUM_BEAMS = 3
# Results so far, saved while the box runs so that a stopped run can resume.
CHECKPOINT = DATA / "layer1_prepare" / "image.checkpoint.parquet"
# Images processed between checkpoint saves.
CHECKPOINT_EVERY = 100
CHECKPOINT_COLUMNS = ["media_path", "florence_revision", "phash", "media_ocr", "media_caption"]


@cache
def florence() -> tuple[AutoProcessor, Florence2ForConditionalGeneration]:
    processor = AutoProcessor.from_pretrained(FLORENCE_MODEL, revision=FLORENCE_REVISION)
    model = Florence2ForConditionalGeneration.from_pretrained(FLORENCE_MODEL, revision=FLORENCE_REVISION)
    return processor, model.to(DEVICE).eval()


def describe(image: Image.Image, task: str) -> str:
    """Run one Florence-2 task ("<OCR>" or "<CAPTION>") on an image and return its text answer."""
    processor, model = florence()
    inputs = processor(text=task, images=image.convert("RGB"), return_tensors="pt").to(DEVICE)
    with torch.inference_mode():
        ids = model.generate(**inputs, max_new_tokens=FLORENCE_MAX_NEW_TOKENS, num_beams=FLORENCE_NUM_BEAMS, do_sample=False)
    answer = processor.batch_decode(ids, skip_special_tokens=False)[0]
    return processor.post_process_generation(answer, task=task, image_size=image.size)[task].strip()


def join_texts(*texts: str) -> str | None:
    """Non-empty texts joined with newlines; None when every text is empty or missing."""
    present = [text for text in texts if pd.notna(text) and text != ""]
    return "\n".join(present) if present else None


def describe_file(path: str) -> dict:
    """Checkpoint row for one image file under data/: pHash, OCR and caption. The file is closed afterwards."""
    with Image.open(DATA / path) as image:
        return {
            "media_path": path,
            "florence_revision": FLORENCE_REVISION,
            "phash": str(imagehash.phash(image)),
            "media_ocr": describe(image, "<OCR>") or None,
            "media_caption": describe(image, "<CAPTION>") or None,
        }


def save_checkpoint(rows: list[dict]) -> None:
    """Write the rows so far atomically: a stop during the write never leaves a partial checkpoint."""
    tmp_path = CHECKPOINT.with_name(CHECKPOINT.name + ".tmp")
    pd.DataFrame(rows, columns=CHECKPOINT_COLUMNS).to_parquet(tmp_path, index=False)
    os.replace(tmp_path, CHECKPOINT)


def run(posts: pd.DataFrame) -> pd.DataFrame:
    images = posts[posts["media_type"] == "image"]
    rows = []
    if CHECKPOINT.exists():
        saved = pd.read_parquet(CHECKPOINT)
        rows = saved[saved["florence_revision"] == FLORENCE_REVISION].to_dict("records")
    done = {row["media_path"] for row in rows}
    todo = [path for path in dict.fromkeys(images["media_path"]) if path not in done]
    for count, path in enumerate(progress(todo, "image OCR and caption"), start=1):
        rows.append(describe_file(path))
        if count % CHECKPOINT_EVERY == 0 or count == len(todo):
            save_checkpoint(rows)
    found = pd.DataFrame(rows, columns=CHECKPOINT_COLUMNS).drop_duplicates("media_path").set_index("media_path")
    found = found.reindex(images["media_path"])
    return images.assign(
        phash=found["phash"].to_numpy(),
        media_ocr=found["media_ocr"].to_numpy(),
        media_caption=found["media_caption"].to_numpy(),
        media_transcript=None,
        media_text=[join_texts(ocr, caption) for ocr, caption in zip(found["media_ocr"], found["media_caption"])],
        keyframe_paths=None,
        audio_path=None,
    )
