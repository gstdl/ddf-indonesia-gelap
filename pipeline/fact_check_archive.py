"""Shared helper: the fact-check archive and its keyword measures (RQ1: hoaxes before vs during AI).

Every item a fact-checker recorded counts as a hoax, whatever its verdict label.

The archive measures what fact-checkers covered, not hoax prevalence. The keyword measures give candidates
for human validation, not findings.

`text` is what the measures read: title + "\n" + the source's longest body text.
- Komdigi: title + content (the full article). Its explanation column is empty for all but 2 of the 2019-2023
  rows and for 90% of 2024 rows, so title + explanation finds no AI item in 2022-2024, although the articles
  name AI in content (e.g. the 2023-10-27 Jokowi Mandarin-speech deepfake says "artificial intelligence (AI)
  'deepfake'" only in content).
- TurnBackHoax: title + explanation (a conclusion excerpt of about 150 characters; empty for 2,633 rows, all but
  two before 2022). The archive has no full article.
- AFP Periksa Fakta: review title + claim text(s), from the Google Fact Check listing of AFP's site. Like
  TurnBackHoax it has no article body here.
Komdigi text is about seven times longer, so a keyword finds more of its items: compare each source's rate
across years, not one source's rate with another's. We accept that because the only alternative leaves
Komdigi with no readable explanation before 2024.
"""

from pathlib import Path

import pandas as pd


# Regexes, case-insensitive, for "the fact-check says the content was made or altered with AI". "AI" is
# case-sensitive because "Ai" is also a Sundanese given name (e.g. "Ai Saadiyah"). Phrases such as
# "buatan AI", "rekayasa AI" and misspellings such as "artificial inteligence (AI)" are caught by \bAI\b.
# "Hive Moderation" is the AI-content detector fact-checkers cite. Rejected as mostly not AI-made content:
# rekayasa / suntingan / manipulasi (digital) (thumbnail and photo edits), sintetis (synthetic rice),
# kloning (cloned accounts), generated (CGI), generatif (degeneratif).
AI_TERMS = [
    r"(?-i:\bAI\b)",
    r"\bkecerdasan buatan\b",
    r"\bkecerdasan artifisial\b",
    r"\bartificial intelligence\b",
    r"\bdeep[- ]?fake\b",
    r"\bhive\s*moderation\b",
]
# Regexes, case-insensitive, for the media form a title names; the first form in this order that matches wins.
# Screenshot precedes photo because screenshot titles often read "Gambar Tangkapan Layar". Bare "Suara" is not
# audio: in titles it mostly means votes ("perolehan suara") or a sound.
FORM_TERMS = {
    "video": [r"\bvideo\b"],
    "screenshot": [r"\btangkapan layar\b", r"\bscreenshot\b"],
    "photo": [r"\bfoto\b", r"\bgambar\b"],
    "audio": [r"\baudio\b", r"\brekaman suara\b"],
}
# Archive tables under the data directory.
KOMDIGI_PATH = Path("layer2_label") / "track1_hoax" / "komdigi.parquet"
TURNBACKHOAX_PATH = Path("layer2_label") / "track1_hoax" / "turnbackhoax.parquet"
GOOGLE_FACT_CHECK_PATH = Path("layer2_label") / "track1_hoax" / "google_fact_check.parquet"
# publisher_site of AFP Periksa Fakta reviews in the Google Fact Check table.
AFP_SITE = "periksafakta.afp.com"
# Columns of the archive, in order.
ARCHIVE_COLUMNS = ["source", "published_at", "year", "title", "claim_text", "text", "source_url"]


def _part(table: pd.DataFrame, source: str, body: str) -> pd.DataFrame:
    """Archive columns of one source; `text` is title + "\n" + `body`."""
    needed = ["title", "claim_text", body, "source_url", "published_at"]
    missing = [column for column in needed if column not in table.columns]
    if missing:
        raise ValueError(f"{source} table lacks columns {missing}.")
    if table[needed].isna().any().any():
        raise ValueError(f"{source} table has missing values in {needed}.")
    if str(table["published_at"].dt.tz) != "Asia/Jakarta":
        raise ValueError(f"{source} published_at must be in Asia/Jakarta time.")
    return pd.DataFrame(
        {
            "source": source,
            "published_at": table["published_at"],
            "year": table["published_at"].dt.year.astype(int),
            "title": table["title"],
            "claim_text": table["claim_text"],
            "text": table["title"] + "\n" + table[body],
            "source_url": table["source_url"],
        }
    )


def _afp_reviews(google: pd.DataFrame) -> pd.DataFrame:
    """One row per AFP review URL: title, claim_text, source_url, published_at (Asia/Jakarta).

    Google lists one row per claim, so a review that checks several claims has several rows. Its claim_text
    is its distinct claim texts, sorted and joined with "\n"; title and review date must agree.
    """
    afp = google[google["publisher_site"].eq(AFP_SITE)]
    if afp[["review_title", "claim_text", "published_at"]].isna().any().any():
        raise ValueError("AFP rows lack a review title, claim text or review date (published_at).")
    reviews = afp.groupby("source_url", sort=True).agg(
        title=("review_title", "first"),
        titles=("review_title", "nunique"),
        claim_text=("claim_text", lambda texts: "\n".join(sorted(set(texts)))),
        published_at=("published_at", "first"),
        review_dates=("published_at", "nunique"),
    )
    conflicting = reviews.index[(reviews["titles"] > 1) | (reviews["review_dates"] > 1)]
    if len(conflicting):
        raise ValueError(f"AFP review URLs with several titles or review dates: {conflicting.tolist()}")
    return pd.DataFrame(
        {
            "title": reviews["title"],
            "claim_text": reviews["claim_text"],
            "source_url": reviews.index,
            "published_at": reviews["published_at"].dt.tz_convert("Asia/Jakarta"),
        }
    ).reset_index(drop=True)


def load_archive(data: Path) -> pd.DataFrame:
    """One row per fact-check: every Komdigi and TurnBackHoax row, and every AFP Periksa Fakta review URL
    (from the Google Fact Check table).

    Columns: ARCHIVE_COLUMNS. Sorted by published_at, source, source_url.
    """
    komdigi = pd.read_parquet(data / KOMDIGI_PATH)
    turnbackhoax = pd.read_parquet(data / TURNBACKHOAX_PATH)
    afp = _afp_reviews(pd.read_parquet(data / GOOGLE_FACT_CHECK_PATH))
    archive = pd.concat(
        [
            _part(komdigi, "Komdigi", "content"),
            _part(turnbackhoax, "TurnBackHoax", "explanation"),
            _part(afp, "AFP Periksa Fakta", "claim_text"),
        ],
        ignore_index=True,
    )
    return archive.sort_values(["published_at", "source", "source_url"], kind="stable").reset_index(drop=True)


def mentions_ai(text: pd.Series) -> pd.Series:
    """Bool per text: it matches any AI_TERMS regex."""
    return text.str.contains("|".join(AI_TERMS), case=False, regex=True)


def media_form(title: pd.Series) -> pd.Series:
    """Form per title: the first FORM_TERMS form whose regexes match, else "unspecified"."""
    form = pd.Series("unspecified", index=title.index, dtype="str")
    for name in reversed(FORM_TERMS):
        form = form.mask(title.str.contains("|".join(FORM_TERMS[name]), case=False, regex=True), name)
    return form
