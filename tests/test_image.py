from pathlib import Path

import pandas as pd
from PIL import Image

from pipeline.layer1_prepare import image


def test_run_resumes_from_checkpoint_and_keeps_post_order(tmp_path, monkeypatch):
    checkpoint = tmp_path / "image.checkpoint.parquet"
    monkeypatch.setattr(image, "DATA", tmp_path)
    monkeypatch.setattr(image, "CHECKPOINT", checkpoint)
    for name in ["a", "b", "c"]:
        Image.new("RGB", (32, 32), "white").save(tmp_path / f"{name}.png")
    described = []

    def fake_describe(picture, task):
        described.append(Path(picture.filename).name)
        return f"{Path(picture.filename).stem} {task}"

    monkeypatch.setattr(image, "describe", fake_describe)
    # b.png was done by an earlier, stopped run; a.png was done with another model revision.
    pd.DataFrame(
        [
            {"media_path": "b.png", "florence_revision": image.FLORENCE_REVISION, "phash": "0" * 16,
             "media_ocr": "saved ocr", "media_caption": None},
            {"media_path": "a.png", "florence_revision": "old", "phash": "0" * 16,
             "media_ocr": "stale", "media_caption": "stale"},
        ]
    ).to_parquet(checkpoint)
    posts = pd.DataFrame(
        {
            "post_id": ["3", "1", "2", "4"],
            "media_type": ["image", "image", "image", "text"],
            "media_path": ["c.png", "a.png", "b.png", None],
        }
    )

    result = image.run(posts)

    assert sorted(set(described)) == ["a.png", "c.png"]
    assert result["post_id"].tolist() == ["3", "1", "2"]
    assert result["media_ocr"].tolist() == ["c <OCR>", "a <OCR>", "saved ocr"]
    assert result["media_text"].tolist() == ["c <OCR>\nc <CAPTION>", "a <OCR>\na <CAPTION>", "saved ocr"]
    assert set(pd.read_parquet(checkpoint)["media_path"]) == {"a.png", "b.png", "c.png"}
