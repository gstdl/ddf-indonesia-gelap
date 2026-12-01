"""Box: TurnBackHoax.

Every article of Mafindo's TurnBackHoax (turnbackhoax.id), read from the JSON API behind its article list:
GET https://turnbackhoax.id/api/articles?category=all&page=<p>
The API serves a fixed 10 articles per page (perPage is ignored), so the ~16k-article archive takes
~1.6k requests; they run on FETCH_WORKERS threads. (www.turnbackhoax.id does not answer from this machine.)

Output, one row per article, newest first, then by source_url:
    title           title as published, e.g. "[SALAH] Gibran Rakabuming Raka Ditangkap KPK"
    claim_text      title without its "[SALAH]"-style label: the text the hoax checks match posts against
    textual_rating  the title label in upper case without brackets, e.g. "SALAH", "PENIPUAN", "PARODI";
                    missing (None) for the ~2% of titles with no label, mostly 2015-2019 articles
    source_url      the article's page on turnbackhoax.id
    published_at    publication day (the API gives a date only), midnight Asia/Jakarta
    explanation     the article's conclusion (API "conclusion", "Faktanya, ..."), as plain text
The API's own "status" field is not used: it says "Salah" even for parody and unproven articles,
while the title label tells them apart.
"""

import html
import re
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from pipeline.layer2_label.track1_hoax.google_fact_check import http_session

API = "https://turnbackhoax.id/api/articles"
# Headers the site's own article list sends.
HEADERS = {"Accept": "application/json", "X-Requested-With": "XMLHttpRequest"}
# Parallel page requests; the API pages only 10 articles at a time.
FETCH_WORKERS = 8
# Public page of an article: id followed by its slug (slugs start with "-").
ARTICLE_URL = "https://turnbackhoax.id/articles/{id}{slug}"

# Title label: "[SALAH] claim", "(HOAX + HASUT): claim", "(Hoax) claim", and the typos the archive holds:
# "SALAH] claim", "[SALAH) claim", "[SALAH} claim", "[SALAH claim", "HOAX: claim", stray leading characters.
LABEL = re.compile(
    r"^\W*?(?:"
    r"[\[({]\s*(?P<bracketed>[A-Za-z][A-Za-z +/]*?)\s*[\])}]"
    r"|(?P<unopened>[A-Z]+)\s*[\])}]"
    r"|[\[({](?P<unclosed>[A-Z]+)(?=\s)"
    r"|(?P<colon>[A-Z]+)(?=\s*:)"
    r")\s*:?\s*(?P<claim>.*)$",
    re.DOTALL,
)
TAG = re.compile(r"<[^>]+>")


def split_title(title: str) -> tuple[str | None, str]:
    """(label, claim) of a title such as "[SALAH] claim"; label is None when the title has none."""
    match = LABEL.match(title)
    if match is None:
        return None, title.strip()
    label = match["bracketed"] or match["unopened"] or match["unclosed"] or match["colon"]
    return " ".join(label.upper().split()), match["claim"].strip()


def plain_text(text: str) -> str:
    return " ".join(html.unescape(TAG.sub(" ", text)).split())


def fetch_page(session, page: int) -> dict:
    response = session.get(API, params={"category": "all", "page": page}, headers=HEADERS, timeout=60)
    response.raise_for_status()
    return response.json()


def to_row(item: dict) -> dict:
    rating, claim = split_title(item["title"])
    return {
        "title": item["title"],
        "claim_text": claim,
        "textual_rating": rating,
        "source_url": ARTICLE_URL.format(id=item["id"], slug=item["slug"]),
        "published_at": item["published_at"],
        "explanation": plain_text(item["conclusion"]),
        "turnbackhoax_id": item["id"],
    }


def run() -> pd.DataFrame:
    session = http_session()
    first = fetch_page(session, 1)
    items = first["data"]
    with ThreadPoolExecutor(FETCH_WORKERS) as pool:
        pages = pool.map(lambda page: fetch_page(session, page), range(2, first["meta"]["total_pages"] + 1))
        for page in pages:
            items.extend(page["data"])
    # Articles published mid-fetch shift later pages, so an article can appear on two pages.
    claims = pd.DataFrame([to_row(item) for item in items]).drop_duplicates("turnbackhoax_id")
    claims["published_at"] = pd.to_datetime(claims["published_at"], format="%Y-%m-%d").dt.tz_localize("Asia/Jakarta")
    claims = claims.sort_values(["published_at", "source_url"], ascending=[False, True], kind="stable")
    return claims.drop(columns="turnbackhoax_id").reset_index(drop=True)
