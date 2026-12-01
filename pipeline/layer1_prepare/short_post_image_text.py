"""Box: Short photo posts' image text. Reads the text inside photos attached to near-empty X posts.

Why: candidate retrieval in the RQ1b notebook reads post text only, so a photo post whose own text is
a few words (the claim sits in the image) is otherwise unsearchable. This box OCRs those photos.

Selection: brandwatch_media_type == "photo" and at most MAX_WORDS words in full_text after removing
links, @mentions and #hashtags (split on whitespace).

Output: one row per selected post
    post_id          str
    image_text       Florence-2 <OCR> text of the first media file, "" when nothing recognized or unavailable
    media_available  False when the export lists no media URL or the URL answers 403/404/410
"""

import re

import pandas as pd
from PIL import Image

from pipeline.layer1_prepare.download_media import download, first_media_url
from pipeline.layer1_prepare.image import describe
from pipeline.step import DATA, progress

# Posts with at most this many words (after removing links, mentions, hashtags) count as short.
MAX_WORDS = 3
# Links, @mentions and #hashtags, which do not count as words.
NON_WORDS = re.compile(r"https?://\S+|@\w+|#\w+")


def select(posts: pd.DataFrame) -> pd.DataFrame:
    """Photo posts whose text has at most MAX_WORDS words."""
    words = posts["full_text"].fillna("").map(lambda text: len(NON_WORDS.sub(" ", text).split()))
    return posts[(posts["brandwatch_media_type"] == "photo") & (words <= MAX_WORDS)]


def image_text(media_urls: str, post_id: str) -> tuple[str, bool]:
    """OCR text of the post's first media file and whether that file is available."""
    url = first_media_url(media_urls)
    path = download(url, post_id) if url is not None else None
    if path is None:
        return "", False
    return describe(Image.open(DATA / path), "<OCR>"), True


def run(posts: pd.DataFrame) -> pd.DataFrame:
    short = select(posts)
    rows = [image_text(urls, post_id) for urls, post_id in
            progress(list(zip(short["media_urls"], short["post_id"].astype(str))), "short post OCR")]
    return pd.DataFrame({
        "post_id": short["post_id"].astype(str).tolist(),
        "image_text": [text for text, _ in rows],
        "media_available": [available for _, available in rows],
    })
