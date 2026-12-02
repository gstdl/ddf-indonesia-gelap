"""Box: Google Fact Check.

Input: the X posts (x_only). Output: one row per Indonesian claim review from the Google Fact Check
Tools API (claims:search). Columns: claim_text, claimant, claim_date, publisher_name, publisher_site,
source_url (review URL), review_title, textual_rating, published_at (review date), query.

Two retrieval paths, in this order:

1. Derived queries. The search queries come from the posts, not a hand-written list: the QUERY_COUNT
   word pairs that posts from WAVE_MONTH use most distinctively compared with posts from other months,
   ranked by the log-odds ratio with an informative Dirichlet prior (Monroe, Colaresi & Quinn 2008,
   "Fightin' Words"). Each distinct text counts once, so copied posts do not dominate. These find
   reviews about what the posts talk about, from any publisher.
2. Publisher listing. Every review of each PUBLISHER_SITES site, listed with reviewPublisherSiteFilter
   and no query (claims:search allows that). This gives those fact-checkers' full indexed archives,
   independent of the posts' wording, so their coverage can be compared across years.

The `query` column records the path that found each review: the query text, or "site:<site>" for a
publisher listing. A review found by several paths keeps its first path: queries (most distinctive
first), then sites in PUBLISHER_SITES order.

claims:search accepts only an API key, so Application Default Credentials are used against the
API Keys API to reuse or mint a key restricted to factchecktools.googleapis.com (named
KEY_DISPLAY_NAME in PROJECT_ID, both from .env). The key travels in the X-Goog-Api-Key header,
never in a URL, so it cannot leak into errors, logs or output.
"""

import os
import re
import time
from pathlib import Path

import google.auth
import google.auth.transport.requests
import numpy as np
import pandas as pd
import requests
import urllib3
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[3]

CLAIMS_SEARCH_API = "https://factchecktools.googleapis.com/v1alpha1/claims:search"
API_KEYS_API = "https://apikeys.googleapis.com/v2"
SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]
COLUMNS = [
    "claim_text",
    "claimant",
    "claim_date",
    "publisher_name",
    "publisher_site",
    "source_url",
    "review_title",
    "textual_rating",
    "published_at",
    "query",
]

# Language of the claim reviews to keep (Indonesian fact-checkers).
LANGUAGE_CODE = "id"
# Claims per request (API maximum).
PAGE_SIZE = 100
# Safety cap on token-paginated pages per query (100 claims each); reaching it with pages left raises.
MAX_PAGES = 20
# Fact-checkers whose whole Google-indexed archive is listed by site. Other Indonesian fact-checkers
# (Tempo, Kompas, Liputan6, cekfakta.com, Detik, Antara) return nothing for a site listing, and
# TurnBackHoax and Komdigi are fetched directly by their own boxes.
PUBLISHER_SITES = ["periksafakta.afp.com", "tirto.id"]
# Page cap per site listing; AFP needed 13 pages (1,301 reviews) in December 2026. Reaching it raises.
MAX_SITE_PAGES = 40
# Month of the protest wave, Jakarta time: the August 2025 DPR protests.
WAVE_MONTH = "2025-08"
# Number of word pairs used as queries.
QUERY_COUNT = 50
# A pair must appear in at least this many distinct wave-month texts, so rare pairs cannot rank high.
MIN_WAVE_TEXTS = 20
# Removed before splitting words: links, @mentions and #hashtags.
NOT_WORDS = re.compile(r"https?://\S+|www\.\S+|[@#]\w+")
# A word is a run of letters (digits and punctuation split words).
WORD = re.compile(r"[^\W\d_]+")


def word_text(text: str) -> str:
    """Lowercased words of a post, separated by single spaces."""
    return " ".join(WORD.findall(NOT_WORDS.sub(" ", text).casefold()))


def word_pairs(text: str) -> list[str]:
    """Distinct adjacent word pairs of a word_text, sorted."""
    words = text.split()
    return sorted({f"{first} {second}" for first, second in zip(words, words[1:])})


def derive_queries(posts: pd.DataFrame) -> list[str]:
    """The QUERY_COUNT word pairs most distinctive of WAVE_MONTH posts, most distinctive first."""
    texts = pd.DataFrame({
        "wave": posts["created_at"].dt.tz_convert("Asia/Jakarta").dt.strftime("%Y-%m").eq(WAVE_MONTH),
        "text": posts["full_text"].fillna("").map(word_text),
    }).drop_duplicates()
    if not texts["wave"].any():
        raise ValueError(f"no posts from {WAVE_MONTH} to derive queries from")
    pairs = texts.assign(pair=texts["text"].map(word_pairs)).explode("pair").dropna(subset=["pair"])
    counts = pairs.groupby(["pair", "wave"]).size().unstack(fill_value=0).reindex(columns=[True, False], fill_value=0)
    wave, rest = counts[True], counts[False]
    # Informative Dirichlet prior: each pair's count in both periods together.
    prior = wave + rest
    prior_total = prior.sum()
    wave_odds = (wave + prior) / (wave.sum() + prior_total - wave - prior)
    rest_odds = (rest + prior) / (rest.sum() + prior_total - rest - prior)
    z_score = (np.log(wave_odds) - np.log(rest_odds)) / np.sqrt(1 / (wave + prior) + 1 / (rest + prior))
    ranked = pd.DataFrame({"pair": counts.index, "z_score": z_score.to_numpy()})[(wave >= MIN_WAVE_TEXTS).to_numpy()]
    ranked = ranked.sort_values(["z_score", "pair"], ascending=[False, True], kind="stable")
    return ranked["pair"].head(QUERY_COUNT).tolist()


def http_session() -> requests.Session:
    """Pooled session that retries GETs on rate limits and server errors."""
    session = requests.Session()
    retry = urllib3.util.Retry(
        total=4, backoff_factor=0.5, status_forcelist=[429, 500, 502, 503, 504], allowed_methods=["GET"]
    )
    session.mount("https://", requests.adapters.HTTPAdapter(max_retries=retry))
    return session


def read_json(response: requests.Response) -> dict:
    """JSON body; on failure raise with the server message (the key is in a header, never in the URL)."""
    if not response.ok:
        raise RuntimeError(f"{response.request.method} {response.status_code}: {response.text}")
    return response.json()


def api_keys_session(project_id: str) -> requests.Session:
    """Session carrying an Application Default Credentials bearer token for the API Keys API."""
    credentials, _ = google.auth.default(scopes=SCOPES)
    credentials.refresh(google.auth.transport.requests.Request())
    session = http_session()
    session.headers.update({"Authorization": f"Bearer {credentials.token}", "x-goog-user-project": project_id})
    return session


def wait_for_operation(session: requests.Session, operation: dict) -> dict:
    """Poll a long-running API Keys operation until it finishes."""
    for _ in range(60):
        if operation.get("done"):
            break
        time.sleep(1)
        operation = read_json(session.get(f"{API_KEYS_API}/{operation['name']}", timeout=30))
    if not operation.get("done"):
        raise TimeoutError(f"operation {operation['name']} did not finish within 60 s")
    if "error" in operation:
        raise RuntimeError(f"operation failed: {operation['error']}")
    return operation["response"]


def ensure_api_key(project_id: str, key_display_name: str) -> str:
    """Key string of the Fact Check Tools API key; reuses the key named key_display_name if present."""
    session = api_keys_session(project_id)
    parent = f"{API_KEYS_API}/projects/{project_id}/locations/global"
    existing = read_json(session.get(f"{parent}/keys", params={"pageSize": 300}, timeout=30))
    names = [key["name"] for key in existing.get("keys", []) if key.get("displayName") == key_display_name]
    if names:
        name = names[0]
    else:
        body = {
            "displayName": key_display_name,
            "restrictions": {"apiTargets": [{"service": "factchecktools.googleapis.com"}]},
        }
        name = wait_for_operation(session, read_json(session.post(f"{parent}/keys", json=body, timeout=30)))["name"]
    return read_json(session.get(f"{API_KEYS_API}/{name}/keyString", timeout=30))["keyString"]


def paged_claims(session: requests.Session, params: dict, max_pages: int) -> list[dict]:
    """Every claim for one claims:search request, following nextPageToken; raises past max_pages."""
    claims = []
    params = {**params, "languageCode": LANGUAGE_CODE, "pageSize": PAGE_SIZE}
    for _ in range(max_pages):
        payload = read_json(session.get(CLAIMS_SEARCH_API, params=params, timeout=30))
        claims.extend(payload.get("claims", []))
        if "nextPageToken" not in payload:
            return claims
        params["pageToken"] = payload["nextPageToken"]
    raise RuntimeError(f"claims:search still has pages after {max_pages} pages: {params | {'pageToken': '…'}}")


def search_claims(session: requests.Session, query: str) -> list[dict]:
    """Every claim for one query."""
    return paged_claims(session, {"query": query}, MAX_PAGES)


def list_site_claims(session: requests.Session, site: str) -> list[dict]:
    """Every claim reviewed by one publisher site (no query)."""
    return paged_claims(session, {"reviewPublisherSiteFilter": site}, MAX_SITE_PAGES)


def claim_rows(claim: dict, query: str) -> list[dict]:
    """One row per Indonesian review of the claim."""
    return [
        {
            "claim_text": claim.get("text"),
            "claimant": claim.get("claimant"),
            "claim_date": claim.get("claimDate"),
            "publisher_name": review.get("publisher", {}).get("name"),
            "publisher_site": review.get("publisher", {}).get("site"),
            "source_url": review.get("url"),
            "review_title": review.get("title"),
            "textual_rating": review.get("textualRating"),
            "published_at": review.get("reviewDate"),
            "query": query,
        }
        for review in claim.get("claimReview", [])
        if review.get("languageCode") == LANGUAGE_CODE
    ]


def first_retrieval(claims: pd.DataFrame, paths: list[str]) -> pd.DataFrame:
    """One row per (source_url, claim_text), keeping the row whose query comes first in paths."""
    order = claims["query"].map({path: rank for rank, path in enumerate(paths)})
    if order.isna().any():
        raise ValueError(f"queries not in paths: {sorted(set(claims['query'][order.isna()]))}")
    claims = claims.assign(query_order=order).sort_values(["source_url", "claim_text", "query_order"], kind="stable")
    return claims.drop_duplicates(["source_url", "claim_text"]).drop(columns="query_order").reset_index(drop=True)


def run(posts: pd.DataFrame) -> pd.DataFrame:
    queries = derive_queries(posts)
    load_dotenv(ROOT / ".env")
    session = http_session()
    session.headers["X-Goog-Api-Key"] = ensure_api_key(os.environ["PROJECT_ID"], os.environ["KEY_DISPLAY_NAME"])
    rows = [row for query in queries for claim in search_claims(session, query) for row in claim_rows(claim, query)]
    site_paths = [f"site:{site}" for site in PUBLISHER_SITES]
    for site, path in zip(PUBLISHER_SITES, site_paths):
        rows += [row for claim in list_site_claims(session, site) for row in claim_rows(claim, path)]
    claims = pd.DataFrame(rows, columns=COLUMNS)
    claims["claim_date"] = pd.to_datetime(claims["claim_date"], utc=True, format="ISO8601")
    claims["published_at"] = pd.to_datetime(claims["published_at"], utc=True, format="ISO8601")
    return first_retrieval(claims, queries + site_paths)
