import pandas as pd

from pipeline.layer1_prepare.short_post_image_text import select


def test_select_short_photo_posts():
    posts = pd.DataFrame({
        "post_id": ["three", "four", "video", "noise"],
        "brandwatch_media_type": ["photo", "photo", "video", "photo"],
        "full_text": ["satu dua tiga", "satu dua tiga empat", "satu", "@a #b https://t.co/x satu dua tiga"],
    })
    assert select(posts)["post_id"].tolist() == ["three", "noise"]
