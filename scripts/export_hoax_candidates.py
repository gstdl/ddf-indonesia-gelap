"""Write the posts labelled hoax to one review CSV per AI label: AI-generated, authentic and uncertain.

Run: PYTHONPATH=. uv run python scripts/export_hoax_candidates.py
Reads data/full_export; writes data/review/hoax_<ai label>.csv (hoax_ai_generated.csv, hoax_authentic.csv,
hoax_uncertain.csv), one row per post, closest fact-check first. The pipeline stores the matched fact-check only for
the strict 0.85 matches, so every post's closest known hoax is recomputed here (about two minutes).
The CSVs hold post text and account handles: keep them inside the project (data/ is not committed).
"""

from pathlib import Path

import pandas as pd

from pipeline.hf import embed
from pipeline.layer2_label.track1_hoax.claimed_false import known_hoaxes
from pipeline.spreadsheet import spreadsheet_csv

RUN = Path("data/full_export")
OUT_DIR = Path("data/review")
AI_LABELS = ["ai_generated", "authentic", "uncertain"]
POST_COLUMNS = ["post_id", "url", "created_at", "author", "account_label", "post_type", "parent_post_id", "media_type",
                "media_url", "full_text", "media_ocr", "media_caption", "document", "mentioned_authors"]
# Brandwatch counts per post, and engagement = likes + reposts + replies (track 6).
METRIC_COLUMNS = ["likes", "reposts", "replies", "engagement", "impressions", "reach"]
LABEL_COLUMNS = ["claimed_false", "similar_to_known_hoax", "media_signal", "reply_signal", "reply_source"]
FACT_CHECK_SOURCES = ["komdigi", "google_fact_check", "turnbackhoax"]


def main() -> None:
    merged = pd.read_parquet(RUN / "layer3_analyze" / "merge.parquet")
    hoaxes = merged[merged["hoax_label"] == "hoax"]
    unknown = set(hoaxes["ai_label"]) - set(AI_LABELS)
    if unknown:
        raise ValueError(f"hoax posts with an AI label this script does not export: {sorted(unknown)}")
    track1 = RUN / "layer2_label" / "track1_hoax"
    claims = known_hoaxes(tuple(pd.read_parquet(track1 / f"{name}.parquet") for name in FACT_CHECK_SOURCES))
    claim_vectors = embed(claims["claim_text"].tolist())
    similarity = embed(hoaxes["document"].tolist()) @ claim_vectors.T
    best = similarity.argmax(axis=1)
    rows = hoaxes[POST_COLUMNS + METRIC_COLUMNS + ["ai_label"] + LABEL_COLUMNS].assign(
        closest_fact_check_similarity=similarity.max(axis=1).round(3),
        closest_fact_check_claim=claims["claim_text"].to_numpy()[best],
        closest_fact_check_url=claims["source_url"].to_numpy()[best],
    )
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for label in AI_LABELS:
        part = rows[rows["ai_label"] == label].sort_values(["closest_fact_check_similarity", "post_id"], ascending=[False, True])
        path = OUT_DIR / f"hoax_{label}.csv"
        path.write_bytes(spreadsheet_csv(part.drop(columns="ai_label")))
        print(f"wrote {path}: {len(part)} rows, {part['media_type'].value_counts().to_dict()}")


if __name__ == "__main__":
    main()
