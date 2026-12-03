"""Print the per-step results shown in pipeline-walktrough.html, from the full-export pipeline run.

Run from the repo root: PYTHONPATH=. uv run python presentations/pipeline_walktrough_stats.py
Reads data/full_export (the run over all 47,275 X posts) and the run log data/pipeline.log; writes nothing.
The deck's numbers are copied from this output by hand, so rerun it after the pipeline reruns and update the slides.
"""

import re
from pathlib import Path

import pandas as pd

from pipeline.layer2_label.track1_hoax.claimed_false import false_claims, is_false_rating

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "data" / "full_export"
LOG = ROOT / "data" / "pipeline.log"


def table(path: str, columns: list[str] | None = None) -> pd.DataFrame:
    return pd.read_parquet(RUN / f"{path}.parquet", columns=columns)


def share(part: int, whole: int) -> str:
    return f"{part:,} of {whole:,} ({part / whole:.1%})"


def counts(values: pd.Series) -> str:
    return ", ".join(f"{key}: {value:,}" for key, value in values.value_counts(dropna=False).items())


def runtimes() -> dict[str, float]:
    """Seconds per box: the last "done" line per box in the run log, i.e. the full run until another run is logged."""
    seconds = {}
    for line in LOG.read_text().splitlines():
        match = re.search(r"done  (\S+): (\d+) rows .* in ([\d.]+)s", line)
        if match:
            seconds[match[1]] = float(match[3])
    return seconds


def section(title: str) -> None:
    print(f"\n## {title}")


def main() -> None:
    took = runtimes()
    for box in ("layer1_prepare/download_media", "layer1_prepare/image", "layer1_prepare/video",
                "layer1_prepare/cluster", "layer2_label/track2_ai_generated/text_detector",
                "layer2_label/track2_ai_generated/image_detector", "layer2_label/track2_ai_generated/classify_replies",
                "layer2_label/track5_narrative/narrative_coding"):
        print(f"runtime {box}: {took[box] / 3600:.2f} h")
    print(f"runtime all boxes: {sum(took.values()) / 3600:.1f} h")

    section("export")
    export = table("layer1_prepare/export", ["Content Source Name", "created_at"])
    print("rows:", len(export), "| sources:", counts(export["Content Source Name"]))
    print("dates:", export["created_at"].min(), "to", export["created_at"].max())

    section("x_only / download_media")
    media = table("layer1_prepare/download_media", ["brandwatch_media_type", "media_type", "media_url", "media_urls", "created_at"])
    print("X posts:", len(media))
    print("listed subtype:", counts(media["brandwatch_media_type"].fillna("(none)")))
    listed = media["brandwatch_media_type"].isin(["photo", "video"])
    print("listed with media:", listed.sum(), "| no media URL:", (listed & media["media_url"].isna()).sum(),
          "| analysable media_type:", counts(media["media_type"]))
    for kind, label in (("photo", "image"), ("video", "video")):
        has = media["brandwatch_media_type"] == kind
        print(f"  {kind}: listed {has.sum():,}, still downloadable {share(int((has & (media['media_type'] == label)).sum()), int(has.sum()))}")
        no_link = has & media["media_url"].isna()
        print(f"    no media link: {no_link.sum():,}, of which the Media URLs field is empty: {(no_link & media['media_urls'].isna()).sum():,}")

    section("normalize")
    normalized = table("layer1_prepare/normalize", ["full_text", "text"])
    print("posts with a URL:", share(int(normalized["text"].str.contains("HTTPURL").sum()), len(normalized)))
    print("posts with a mention:", share(int(normalized["text"].str.contains("@USER").sum()), len(normalized)))
    raw_words = normalized["full_text"].str.replace(r"https?://\S+|@\w+", " ", regex=True).str.split()
    new_words = normalized["text"].str.replace(r"HTTPURL|@USER", " ", regex=True).str.split()
    changed = [sum(a != b for a, b in zip(old, new)) if len(old) == len(new) else None for old, new in zip(raw_words, new_words)]
    changed = pd.Series(changed, dtype="float64")
    print("posts with >=1 slang word replaced:", share(int((changed > 0).sum()), len(normalized)),
          "| words replaced:", int(changed.sum()))

    section("image")
    image = table("layer1_prepare/image", ["media_ocr", "media_caption"])
    ocr_words = image["media_ocr"].fillna("").str.split().str.len()
    print("images:", len(image), "| OCR >=5 words:", share(int((ocr_words >= 5).sum()), len(image)),
          "| OCR >=20 words:", share(int((ocr_words >= 20).sum()), len(image)),
          "| caption:", share(int(image["media_caption"].notna().sum()), len(image)))
    print("caption examples:", image["media_caption"].dropna().head(3).tolist())

    section("image pHash")
    phash = table("layer1_prepare/image", ["phash"])["phash"]
    reuse = phash.value_counts()
    print("image posts:", len(phash), "| distinct pHashes:", len(reuse), "| example:", phash.iloc[0],
          "| posts whose exact pHash recurs:", share(int(reuse[reuse > 1].sum()), len(phash)),
          "| most common:", reuse.head(3).to_dict())

    section("short_post_image_text")
    short = table("layer1_prepare/short_post_image_text")
    available = short["media_available"]
    print("short photo posts:", len(short), "| media available:", share(int(available.sum()), len(short)),
          "| text found:", share(int((short["image_text"].str.split().str.len() >= 5).sum()), int(available.sum())), "(>=5 words)")

    section("video")
    video = table("layer1_prepare/video", ["media_path", "keyframe_paths", "audio_path", "media_transcript", "media_ocr", "media_caption"])
    thumbnail = video["audio_path"].isna()
    print("videos:", len(video), "| real video files:", int((~thumbnail).sum()), "| thumbnails only:", int(thumbnail.sum()))
    print("transcript:", int(video["media_transcript"].notna().sum()),
          "| OCR:", share(int(video["media_ocr"].notna().sum()), len(video)),
          "| caption:", share(int(video["media_caption"].notna().sum()), len(video)))

    section("document / cluster")
    # link carries cluster's columns plus post_type.
    cluster = table("layer1_prepare/link", ["post_id", "text", "media_ocr", "document", "media_text", "cluster_id", "media_type", "phash", "post_type", "author", "created_at"])
    print("documents:", len(cluster), "| with media text:", share(int(cluster["media_text"].notna().sum()), len(cluster)))
    print("document words (median):", cluster["document"].str.split().str.len().median())
    sizes = cluster["cluster_id"].value_counts()
    print("clusters:", len(sizes), "| clusters with >1 post:", int((sizes > 1).sum()),
          "| posts in those:", share(int(sizes[sizes > 1].sum()), len(cluster)), "| largest:", int(sizes.max()))
    print("top cluster sizes:", sizes.head(5).tolist())
    print("largest cluster media types:", counts(cluster.loc[cluster["cluster_id"] == sizes.index[0], "media_type"]))
    same_image = cluster[cluster["phash"] == cluster["phash"].value_counts().index[0]]
    print("most shared image:", len(same_image), "posts |", counts(same_image["post_type"]), "|",
          same_image["author"].nunique(), "authors |", same_image["created_at"].min(), "to", same_image["created_at"].max())

    section("link")
    link = table("layer1_prepare/link", ["post_id", "post_type", "parent_post_id", "author"])
    print("post types:", counts(link["post_type"]))
    has_parent = link["parent_post_id"].notna()
    in_data = link["parent_post_id"].isin(set(link["post_id"]))
    print("posts with a parent id:", share(int(has_parent.sum()), int((link["post_type"] != "original").sum())),
          "| parent in the dataset:", share(int(in_data.sum()), int(has_parent.sum())))
    print("authors:", link["author"].nunique())

    section("fact-check sources")
    komdigi = table("layer2_label/track1_hoax/komdigi", ["published_at"])
    print("Komdigi:", len(komdigi), komdigi["published_at"].min(), "to", komdigi["published_at"].max())
    turnbackhoax = table("layer2_label/track1_hoax/turnbackhoax", ["textual_rating", "published_at"])
    print("TurnBackHoax:", len(turnbackhoax), "| false-rated:", int(turnbackhoax["textual_rating"].map(is_false_rating).sum()),
          turnbackhoax["published_at"].min(), "to", turnbackhoax["published_at"].max())
    google = table("layer2_label/track1_hoax/google_fact_check")
    by_site = google["query"].str.startswith("site:")
    print("Google:", len(google), "| from derived queries:", int((~by_site).sum()), "| from site listings:", int(by_site.sum()),
          "| false-rated:", int(google["textual_rating"].map(is_false_rating).sum()))
    print("Google top publishers:", google["publisher_name"].value_counts().head(5).to_dict())
    print("query examples:", google.loc[~by_site, "query"].drop_duplicates().head(8).tolist())
    claims = false_claims((table("layer2_label/track1_hoax/komdigi"), table("layer2_label/track1_hoax/turnbackhoax"), google))
    print("false-rated claims matched against:", len(claims))

    section("claimed_false / similar_to_known_hoax")
    hoax = table("layer2_label/track1_hoax/similar_to_known_hoax")
    print("claimed false (>=0.85):", share(int(hoax["claimed_false"].sum()), len(hoax)))
    print("similar to known hoax (>=0.70):", share(int(hoax["similar_to_known_hoax"].sum()), len(hoax)))
    print("hoax_label:", counts(hoax["hoax_label"]))
    matched = hoax["matched_fact_check_url"].dropna()
    print("distinct fact-checks matched at 0.85:", matched.nunique(), "| top:", matched.value_counts().head(3).to_dict())

    section("text / image / video detectors")
    for name in ("text_detector", "image_detector", "video_detector"):
        detector = table(f"layer2_label/track2_ai_generated/{name}")
        print(name, len(detector), "|", counts(detector["media_signal"]))
        probabilities = detector.filter(like="_probability_")
        print("  share >= 0.5 per model:", (probabilities >= 0.5).mean().round(3).to_dict())
    video_detector = table("layer2_label/track2_ai_generated/video_detector")
    print("  video with audio scored:", int(video_detector.filter(like="audio_ai_probability").notna().all(axis=1).sum()),
          "| frame:", counts(video_detector["frame_signal"]), "| audio:", counts(video_detector["audio_signal"]))

    section("collect / classify replies")
    replies = table("layer2_label/track2_ai_generated/collect_replies", ["author", "parent_post_id"])
    grok = replies["author"].str.lower() == "grok"
    print("replies:", len(replies), "| by Grok:", share(int(grok.sum()), len(replies)),
          "| parent posts replied to:", replies["parent_post_id"].nunique())
    classified = table("layer2_label/track2_ai_generated/classify_replies")
    print("parent posts with a reply signal:", len(classified), "|", counts(classified["reply_source"] + " " + classified["reply_signal"]))

    section("signals_agree")
    agree = table("layer2_label/track2_ai_generated/signals_agree")
    print("ai_label:", counts(agree["ai_label"]))
    both = agree["media_signal"].notna() & agree["reply_signal"].notna()
    print("posts with both a media and a reply signal:", int(both.sum()),
          "| no signal at all:", int((agree["media_signal"].isna() & agree["reply_signal"].isna()).sum()))
    no_signal = agree[agree["media_signal"].isna() & agree["reply_signal"].isna()].merge(link, on="post_id")
    print("no-signal post types:", counts(no_signal["post_type"]))

    section("check_verified")
    print(counts(table("layer2_label/track3_account/check_verified")["account_label"].fillna("(missing)")))
    verified = link.merge(table("layer2_label/track3_account/check_verified"), on="post_id")
    print("verified authors:", verified.loc[verified["account_label"] == "verified", "author"].nunique(), "of", verified["author"].nunique())

    section("interaction_network")
    edges = table("layer2_label/track4_buzzer/interaction_network")
    print("edges:", len(edges), "| by type:", edges.groupby("interaction")["weight"].sum().to_dict(),
          "| handles:", len(set(edges["source_author"]) | set(edges["target_author"])))
    parent_urls = table("layer1_prepare/link", ["reply_to_url"])["reply_to_url"].dropna()
    print("reply URLs matching the box's x.com pattern:", int(parent_urls.str.contains("x.com/").sum()), "of", len(parent_urls),
          "| example:", parent_urls.iloc[0])

    section("score_accounts")
    scores = table("layer2_label/track4_buzzer/score_accounts")
    accounts = scores.merge(link[["post_id", "author"]], on="post_id").drop_duplicates("author")
    print("authors:", counts(accounts["buzzer_label"]), "| posts:", counts(scores["buzzer_label"]))
    print("author flags: burst>=5", int((accounts["burst"] >= 5).sum()), "| shared>=2", int((accounts["shared_content"] >= 2).sum()),
          "| ratio<0.1", int((accounts["follower_ratio"] < 0.1).sum()))

    section("narrative_coding")
    narratives = table("layer2_label/track5_narrative/narrative_coding")
    print(narratives.groupby(["narrative_cluster", "narrative_theme"]).size().sort_values(ascending=False).to_string())
    media_share = narratives.merge(cluster[["post_id", "media_type"]], on="post_id").groupby("narrative_cluster")["media_type"]
    print("share of image or video posts per cluster:", media_share.apply(lambda kinds: round((kinds != "text").mean(), 2)).to_dict())
    form = narratives.merge(cluster[["post_id", "text", "media_ocr", "phash", "post_type"]], on="post_id")
    by_cluster = form.groupby("narrative_cluster")
    print("share with a link per cluster:", by_cluster["text"].apply(lambda texts: round(texts.str.contains("HTTPURL").mean(), 2)).to_dict())
    print("share of quotes per cluster:", by_cluster["post_type"].apply(lambda kinds: round((kinds == "quote").mean(), 2)).to_dict())
    print("median text characters per cluster:", by_cluster["text"].apply(lambda texts: texts.str.len().median()).to_dict())
    print("share of the most common image per cluster:",
          by_cluster["phash"].apply(lambda hashes: round(hashes.value_counts().iloc[0] / len(hashes), 2) if hashes.notna().any() else 0).to_dict())
    first_terms = form.groupby("narrative_cluster")["narrative_theme"].first().str.split(", ").str[0]
    print("posts whose OCR holds the cluster's first name term:", {
        number: int(form.loc[form["narrative_cluster"] == number, "media_ocr"].fillna("").str.lower().str.contains(term, regex=False).sum())
        for number, term in first_terms.items()})

    section("traction_signals")
    traction = table("layer2_label/track6_traction/traction_signals")
    print("engagement median:", traction["engagement"].median(), "| zero engagement:", share(int((traction["engagement"] == 0).sum()), len(traction)),
          "| top 1% posts' share of engagement:",
          f"{traction['engagement'].nlargest(len(traction) // 100).sum() / traction['engagement'].sum():.1%}")
    print("traction_score median:", traction["traction_score"].median(), "| monetization flags:", int(traction["monetization_flag"].sum()),
          "| follower_growth > 0 authors' posts:", int((traction["follower_growth"] > 0).sum()))

    section("merge / network_analysis")
    merged = table("layer3_analyze/merge", ["post_id"])
    print("merged rows:", len(merged))
    network = table("layer3_analyze/network_analysis")
    community_sizes = network.merge(link[["post_id", "author"]], on="post_id").drop_duplicates("author")["community_id"].value_counts()
    print("communities:", len(community_sizes), "| single-author:", int((community_sizes == 1).sum()),
          "| largest (authors):", community_sizes.head(5).tolist())
    cascades = network.drop_duplicates("cascade_id")["cascade_size"]
    print("cascades:", len(cascades), "| with >1 post:", int((cascades > 1).sum()), "| largest:", cascades.nlargest(5).tolist(),
          "| posts in cascades >1:", share(int(network["cascade_size"].gt(1).sum()), len(network)))

    section("rq1a_prevalence")
    rq1a = table("layer3_analyze/analysis/rq1a_prevalence")
    print(rq1a.pivot_table(index="hoax_label", columns="ai_label", values="posts", aggfunc="sum", fill_value=0).to_string())
    ai_hoax = rq1a[(rq1a["hoax_label"] == "hoax") & (rq1a["ai_label"] == "ai_generated")]
    print("AI hoax candidates by media_type:", ai_hoax.groupby("media_type")["posts"].sum().to_dict())

    section("rq1b_spreaders")
    rq1b = table("layer3_analyze/analysis/rq1b_spreaders")
    print("communities:", len(rq1b), "| with AI hoax posts:", int((rq1b["ai_hoax_posts"] > 0).sum()),
          "| with buzzer authors:", int((rq1b["buzzer_authors"] > 0).sum()))
    print("mean cascade size, AI hoax vs other hoax posts:",
          rq1b["ai_hoax_cascade_size"].mean(), rq1b["other_hoax_cascade_size"].mean())
    print(rq1b.sort_values("authors", ascending=False).head(5)[["authors", "buzzer_authors", "verified_authors", "ai_hoax_posts", "other_hoax_posts"]].to_string())

    section("rq1c_narratives")
    print(table("layer3_analyze/analysis/rq1c_narratives").to_string())

    section("anonymize")
    for name in ("rq1a_prevalence", "rq1b_spreaders", "rq1c_narratives"):
        published = table(f"layer4_publish/{name}")
        print(name, published.shape, list(published.columns))


if __name__ == "__main__":
    main()
