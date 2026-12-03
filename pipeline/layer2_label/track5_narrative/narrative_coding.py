"""Box: Narrative coding: IndoBERT clusters, classifier on coded sample.

Output: one row per post. Columns: post_id, narrative_cluster (int), narrative_theme (top TFIDF_TERMS
TF-IDF terms of the cluster, joined by ", ").
Each post's narrative text is its normalized `text` plus the OCR and speech transcript of its media, without the
Florence-2 caption: captions are English descriptions ("A man and a woman standing next to each other in a room."),
not what the post says, and with them
image posts clustered by caption language instead of narrative. Narrative texts are embedded with IndoBERT
(mean-pooled last hidden state) and clustered with KMeans.
Stopwords are removed only when naming clusters (TF-IDF), not before embedding: IndoBERT reads whole sentences,
so function words carry context there. Names skip Indonesian stopwords (stopwords-iso, the Tala list), English
stopwords (posts and image text mix in English) and the HTTPURL / @USER placeholders from normalize.
Not built: the board's "classifier on coded sample" needs a manually coded sample of posts, which does not exist yet.
Open question: an LLM could group narratives instead.
"""

import os
from functools import cache

import numpy as np
import pandas as pd
import requests
import torch
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from transformers import AutoModel, AutoTokenizer

from pipeline.hf import DEVICE
from pipeline.step import DATA

INDOBERT_MODEL = "indobenchmark/indobert-base-p1"
INDOBERT_REVISION = "c2cd0b51ddce6580eb35263b39b0a1e5fb0a39e2"
NARRATIVE_CLUSTERS = 8  # KMeans clusters, capped at the number of unique narrative texts
TFIDF_TERMS = 3  # terms per narrative_theme
MAX_TOKENS = 512  # IndoBERT input limit
SEED = 42
# Indonesian stopword list (stopwords-iso, 757 words), pinned to a commit of github.com/stopwords-iso/stopwords-id.
STOPWORDS_URL = (
    "https://raw.githubusercontent.com/stopwords-iso/stopwords-id/"
    "6109494eb4cfebd75c59bd832848374d02f4e907/stopwords-id.txt"
)
STOPWORDS_PATH = DATA / "raw" / "lexicon" / "stopwords-id.txt"
# normalize's link and mention placeholders, lowercased as TF-IDF reads them.
PLACEHOLDERS = {"httpurl", "user"}


@cache
def name_stopwords() -> list[str]:
    """Words never used in a narrative_theme. The Indonesian list is saved once; a re-run reuses the saved file."""
    if not STOPWORDS_PATH.exists():
        response = requests.get(STOPWORDS_URL, timeout=60)
        response.raise_for_status()
        STOPWORDS_PATH.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = STOPWORDS_PATH.with_name(STOPWORDS_PATH.name + ".tmp")
        tmp_path.write_bytes(response.content)
        os.replace(tmp_path, STOPWORDS_PATH)
    # Hyphenated entries ("berkali-kali") can never match: TF-IDF splits words at hyphens.
    indonesian = {word for word in STOPWORDS_PATH.read_text().split() if "-" not in word}
    return sorted(indonesian | ENGLISH_STOP_WORDS | PLACEHOLDERS)


def narrative_text(text: str, ocr: str | None, transcript: str | None) -> str:
    """The post's text, media OCR and transcript joined with newlines, as `document` joins them, minus the caption."""
    return "\n".join(part for part in (text, ocr, transcript) if pd.notna(part) and part != "")


@cache
def indobert() -> tuple[AutoTokenizer, AutoModel]:
    tokenizer = AutoTokenizer.from_pretrained(INDOBERT_MODEL, revision=INDOBERT_REVISION)
    model = AutoModel.from_pretrained(INDOBERT_MODEL, revision=INDOBERT_REVISION).to(DEVICE).eval()
    return tokenizer, model


def embed_indobert(documents: list[str]) -> np.ndarray:
    tokenizer, model = indobert()
    vectors = []
    for document in documents:
        inputs = tokenizer(document, truncation=True, max_length=MAX_TOKENS, return_tensors="pt").to(DEVICE)
        with torch.no_grad():
            hidden = model(**inputs).last_hidden_state[0]
        vectors.append(hidden.mean(dim=0).cpu().numpy())
    return np.stack(vectors)


def themes(documents: list[str], clusters: np.ndarray) -> dict[int, str]:
    tfidf = TfidfVectorizer(stop_words=name_stopwords())
    weights = tfidf.fit_transform(documents).toarray()
    terms = tfidf.get_feature_names_out()
    result = {}
    for cluster in sorted(set(clusters)):
        mean = weights[clusters == cluster].mean(axis=0)
        top = sorted(range(len(terms)), key=lambda i: (-mean[i], terms[i]))[:TFIDF_TERMS]
        result[int(cluster)] = ", ".join(terms[i] for i in top)
    return result


def run(posts: pd.DataFrame) -> pd.DataFrame:
    texts = pd.Series(
        [narrative_text(*row) for row in posts[["text", "media_ocr", "media_transcript"]].itertuples(index=False)],
        index=posts.index,
    )
    documents = sorted(texts.unique())
    kmeans = KMeans(n_clusters=min(NARRATIVE_CLUSTERS, len(documents)), random_state=SEED, n_init=10)
    clusters = kmeans.fit_predict(embed_indobert(documents))
    cluster_of = dict(zip(documents, clusters.tolist()))
    theme_of = themes(documents, clusters)
    labels = posts[["post_id"]].copy()
    labels["narrative_cluster"] = texts.map(cluster_of).astype(int)
    labels["narrative_theme"] = labels["narrative_cluster"].map(theme_of)
    return labels.sort_values("post_id", ignore_index=True)
