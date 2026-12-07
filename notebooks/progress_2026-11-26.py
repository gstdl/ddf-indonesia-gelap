# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "marimo",
#     "altair",
#     "pandas",
#     "pyarrow",
# ]
# ///

import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium", layout_file="layouts/progress_2026-11-26.slides.json")


@app.cell(hide_code=True)
def _():
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import pandas as pd

    from pipeline.spreadsheet import read_coding_xlsx, spreadsheet_xlsx

    data = Path(__file__).resolve().parent.parent / "data"
    return alt, data, mo, pd, read_coding_xlsx, spreadsheet_xlsx


@app.cell(hide_code=True)
def _(data, pd):
    export = pd.read_csv(
        data / "raw" / "brandwatch_export_indonesia_gelap.csv",
        header=5,
        usecols=[
            "Content Source Name", "Date", "Engagement Type", "Url",
            "X Reply to", "Expanded URLs", "X Repost of", "Full Text",
            "Subtype", "Media URLs", "X Likes", "X Reposts", "X Replies", "Impressions",
        ],
        dtype=str,
    )
    x_rows = export.loc[export["Content Source Name"].eq("X")]
    dates = pd.to_datetime(x_rows["Date"], utc=True, format="mixed").dt.tz_convert("Asia/Jakarta")
    days = dates.dt.tz_localize(None).dt.normalize()
    calendar = pd.date_range(days.min(), days.max(), freq="D")
    post_types = x_rows["Engagement Type"].map({"REPLY": "Replies", "QUOTE": "Quotes"}).fillna("Other")
    daily_counts = pd.crosstab(days, post_types).reindex(
        index=calendar, columns=["Replies", "Quotes", "Other"], fill_value=0
    )
    months = days.dt.to_period("M")
    monthly_counts = daily_counts.groupby(daily_counts.index.to_period("M")).sum()
    repost_rows = int(
        (x_rows["Engagement Type"].eq("RETWEET") | x_rows["X Repost of"].notna()).sum()
    )
    x_rows = x_rows.assign(local_date=days, month=months, week=days.dt.to_period("W-SUN").dt.start_time)
    return daily_counts, monthly_counts, repost_rows, x_rows


@app.cell(hide_code=True)
def _(data, pd):
    # The 2,000-post pilot run's tables, copied to data/pilot_2000/ before the full-export run replaced them.
    pilot = pd.read_parquet(
        data / "pilot_2000" / "layer3_analyze" / "merge.parquet",
        columns=[
            "post_id", "claimed_false", "similar_to_known_hoax",
            "brandwatch_media_type", "media_type", "audio_path",
        ],
    )
    return (pilot,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # What circulated on X around the August 2025 DPR protests?

    Which claims recurred? How did people share or contest them in replies and quotes?
    Where can we verify whether AI was involved?

    The August DPR protests are the focus. The study includes every X post
    in the Brandwatch export, including posts from September and October.
    We do not exclude posts by date. Reviewers code whether each post is about
    the protests, but that code does not remove posts from the study.

    **What we can report now:** export coverage and examples of measurement errors.
    We cannot yet report how common false claims or AI-generated content were.
    """)
    return


@app.cell(hide_code=True)
def _(alt, daily_counts, mo):
    quote_peak = daily_counts["Quotes"].idxmax()
    reply_peak = daily_counts["Replies"].idxmax()
    daily_series = daily_counts.rename_axis("date").reset_index().melt(
        id_vars="date", var_name="post_type", value_name="rows"
    )
    daily_series["date_utc"] = daily_series["date"].dt.strftime("%Y-%m-%dT00:00:00Z")
    chart = (
        alt.Chart(daily_series)
        .mark_bar()
        .encode(
            x=alt.X("date_utc:T", title="Post date in Jakarta time", scale=alt.Scale(type="utc"),
                    axis=alt.Axis(format="%d %b", tickCount=7, labelAngle=0)),
            y=alt.Y("rows:Q", title="X rows in the export", axis=alt.Axis(format=",d"), stack="zero"),
            color=alt.Color("post_type:N", title="Post type", sort=["Replies", "Quotes", "Other"]),
            tooltip=[
                alt.Tooltip("date_utc:T", title="Post date", format="%d %b %Y", timeUnit="utcyearmonthdate"),
                alt.Tooltip("post_type:N", title="Post type"),
                alt.Tooltip("rows:Q", title="Rows", format=",d"),
            ],
        )
        .properties(width="container", height=200)
    )
    mo.vstack([
        mo.md(f"## Quotes peaked on {quote_peak:%d %B} and replies on {reply_peak:%d %B}"),
        chart,
        mo.md(f"""
        The study includes all **{daily_counts.to_numpy().sum():,} X rows** from the
        Brandwatch export. The chart covers {daily_counts.index.min():%d %B}
        through {daily_counts.index.max():%d %B %Y}, using Jakarta dates.
        These counts describe what the query captured, not how many posts were
        about the protests or how much activity occurred across X.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo, monthly_counts):
    month_rows = "\n    ".join(
        f"| {month.strftime('%B %Y')} | {replies:,} | {quotes:,} | {other:,} | {replies + quotes + other:,} |"
        for month, replies, quotes, other in monthly_counts.itertuples()
    )
    mo.md(f"""
    ## August accounts for most captured replies and quotes

    | Month, Jakarta time | Replies | Quotes | Other | All X rows |
    | --- | ---: | ---: | ---: | ---: |
    {month_rows}

    The table uses Brandwatch's engagement type. **Other** includes rows without
    a reply or quote label. These are counts of captured rows, not unique authors
    or verified claims. All months are part of the same study corpus.
    """)
    return


@app.cell(hide_code=True)
def _(mo, pd, repost_rows, x_rows):
    status_link = r"(?i)\bhttps?://(?:(?:www|mobile)\.)?(?:x\.com|twitter\.com)/[\w/]+?/status(?:es)?/([0-9]+)(?!\w)"
    post_ids = x_rows["Url"].str.extract(status_link, expand=False).dropna()
    reply_rows = x_rows.loc[x_rows["Engagement Type"].eq("REPLY")]
    quote_rows = x_rows.loc[x_rows["Engagement Type"].eq("QUOTE")]
    reply_parents = reply_rows["X Reply to"].str.extract(status_link, expand=False).dropna()
    quote_links = quote_rows["Expanded URLs"].str.extractall(status_link)[0]
    quote_own_ids = quote_links.index.get_level_values(0).map(post_ids)
    quote_parents = quote_links.loc[quote_links.ne(quote_own_ids)].groupby(level=0, sort=False).first()
    reply_rows_in_export = reply_parents.isin(post_ids)
    quote_rows_in_export = quote_parents.isin(post_ids)
    monthly_parent_coverage = pd.concat([
        pd.DataFrame({
            "month": rows["month"],
            "post_type": post_type,
            "has_parent_id": rows.index.isin(parents.index),
            "parent_in_export": in_export.reindex(rows.index, fill_value=False),
        })
        for post_type, rows, parents, in_export in [
            ("Replies", reply_rows, reply_parents, reply_rows_in_export),
            ("Quotes", quote_rows, quote_parents, quote_rows_in_export),
        ]
    ]).groupby(["month", "post_type"], as_index=False).agg(
        rows=("post_type", "size"),
        linked=("has_parent_id", "sum"),
        matched=("parent_in_export", "sum"),
    )
    mo.md(f"""
    ## Most linked parents are missing from the export

    | Interaction | Rows | With a parent ID | Parent also in export |
    | --- | ---: | ---: | ---: |
    | Reply | {len(reply_rows):,} | {len(reply_parents):,} | {reply_rows_in_export.sum():,} |
    | Quote | {len(quote_rows):,} | {len(quote_parents):,} | {quote_rows_in_export.sum():,} |

    For replies we use Brandwatch's reply-to field. For quotes we use the first X
    post link in Expanded URLs that does not point to the quote itself. That link
    is a candidate for the quoted post, not a verified link.

    The export has **{repost_rows:,} X rows marked as reposts or carrying a repost
    link**. That is a gap in the data, not evidence that nobody reposted.
    """)
    return (monthly_parent_coverage,)


@app.cell(hide_code=True)
def _(alt, mo, monthly_parent_coverage):
    monthly_coverage = monthly_parent_coverage.assign(
        month_label=monthly_parent_coverage["month"].dt.strftime("%b %Y"),
        share=monthly_parent_coverage["matched"] / monthly_parent_coverage["rows"],
    )
    coverage_chart = (
        alt.Chart(monthly_coverage.drop(columns="month"))
        .mark_bar()
        .encode(
            x=alt.X("month_label:N", title="Month, Jakarta time", sort=None, axis=alt.Axis(labelAngle=0)),
            xOffset=alt.XOffset("post_type:N", sort=["Replies", "Quotes"]),
            y=alt.Y("share:Q", title="Share with parent in export", axis=alt.Axis(format="%"),
                    scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("post_type:N", title="Post type", sort=["Replies", "Quotes"]),
            tooltip=[
                alt.Tooltip("month_label:N", title="Month"),
                alt.Tooltip("post_type:N", title="Post type"),
                alt.Tooltip("rows:Q", title="All rows of this type", format=",d"),
                alt.Tooltip("linked:Q", title="Rows with parent ID", format=",d"),
                alt.Tooltip("matched:Q", title="Rows with parent in export", format=",d"),
                alt.Tooltip("share:Q", title="Share with parent in export", format=".1%"),
            ],
        )
        .properties(width="container", height=210)
    )
    mo.vstack([
        mo.md("## Quotes point to posts in the export more often than replies do"),
        coverage_chart,
        mo.md("""
        Each bar divides rows whose parent is in the export by **all captured
        rows of that type and month**, including rows with no parent ID. Quote
        parents are inferred from links. These rates measure what we can trace
        in this export, not how often people reply or quote on X.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(alt, mo, pd, x_rows):
    tags_by_post = (
        x_rows["Full Text"]
        .str.replace(r"(?i)https?://\S+|www\.\S+", " ", regex=True)
        .str.findall(r"#\w+")
        .explode()
        .dropna()
        .str.casefold()
        .rename_axis("row").reset_index(name="hashtag")
        .drop_duplicates()
    )
    top_hashtags = (
        tags_by_post["hashtag"].value_counts()
        .rename_axis("hashtag")
        .reset_index(name="posts")
        .sort_values(["posts", "hashtag"], ascending=[False, True])
        .head(5)["hashtag"].tolist()
    )
    weekly_posts = x_rows["week"].value_counts().sort_index().rename("all_posts")
    top_tag_posts = tags_by_post.loc[tags_by_post["hashtag"].isin(top_hashtags)]
    tag_counts = pd.crosstab(top_tag_posts["row"].map(x_rows["week"]), top_tag_posts["hashtag"]).reindex(
        index=weekly_posts.index, columns=top_hashtags, fill_value=0
    )
    hashtag_trends = (
        tag_counts.rename_axis("week").reset_index()
        .melt(id_vars="week", var_name="hashtag", value_name="tagged_posts")
        .join(weekly_posts, on="week")
    )
    hashtag_trends["share"] = hashtag_trends["tagged_posts"] / hashtag_trends["all_posts"]
    hashtag_trends["week_utc"] = hashtag_trends["week"].dt.strftime("%Y-%m-%dT00:00:00Z")
    weekly_volume = weekly_posts.rename_axis("week").reset_index()
    weekly_volume["week_utc"] = weekly_volume["week"].dt.strftime("%Y-%m-%dT00:00:00Z")

    week_axis = alt.X("week_utc:T", scale=alt.Scale(type="utc"))
    week_ticks = [
        alt.DateTime(year=week.year, month=week.month, date=week.day, utc=True)
        for week in weekly_volume["week"].iloc[::2]
    ]
    week_tooltip = alt.Tooltip("week_utc:T", title="Week of", format="%d %b %Y", timeUnit="utcyearmonthdate")
    hashtag_plot = (
        alt.Chart(hashtag_trends)
        .mark_line(point=True)
        .encode(
            x=week_axis.axis(None),
            y=alt.Y("share:Q", title="Share of weekly X posts", axis=alt.Axis(format="%")),
            color=alt.Color("hashtag:N", title=None, sort=top_hashtags, legend=alt.Legend(orient="top", columns=3)),
            tooltip=[
                week_tooltip,
                alt.Tooltip("hashtag:N", title="Hashtag"),
                alt.Tooltip("tagged_posts:Q", title="Posts with hashtag", format=",d"),
                alt.Tooltip("all_posts:Q", title="All X posts this week", format=",d"),
                alt.Tooltip("share:Q", title="Weekly share", format=".1%"),
            ],
        )
        .properties(height=140)
    )
    volume_plot = (
        alt.Chart(weekly_volume)
        .mark_bar(color="#718096")
        .encode(
            x=week_axis.title("Week starting Monday, Jakarta time").axis(format="%d %b", values=week_ticks, labelAngle=0),
            y=alt.Y("all_posts:Q", title="All X posts", axis=alt.Axis(format="~s", tickCount=3)),
            tooltip=[week_tooltip, alt.Tooltip("all_posts:Q", title="All X posts this week", format=",d")],
        )
        .properties(height=55)
    )
    mo.vstack([
        mo.md(f"## `{top_hashtags[0]}` was the most-used hashtag in the export"),
        alt.vconcat(hashtag_plot, volume_plot, spacing=6).resolve_scale(x="shared")
        .configure_view(continuousWidth=1100),
        mo.md("""
        The five hashtags are ranked by how many posts used them across the export.
        We count each hashtag once per post, ignoring case, and divide by all X
        posts that week, including posts without hashtags. The first and last
        weeks are partial. Hover over a point for its raw count and denominator.
        Hashtags do not tell us what people believed or whether they coordinated.
        """),
    ])
    return hashtag_trends, top_hashtags, weekly_posts


@app.cell(hide_code=True)
def _(mo, pilot):
    mo.md(f"""
    ## A high similarity score can link two different claims

    The {len(pilot):,}-post pilot tested the method. It is not a labeled
    sample for estimating prevalence.

    | Retrieval signal | Pilot posts |
    | --- | ---: |
    | Cosine similarity of at least 0.70 | {pilot["similar_to_known_hoax"].sum():,} |
    | Cosine similarity of at least 0.85 | {pilot["claimed_false"].sum():,} |

    One high-scoring post mourned Affan Kurniawan. Its candidate fact-check
    addressed an unrelated claim about missing Qur'an verses. A related word
    or topic does not make it the same claim.

    Use the score to find candidates. Check whether the post asserts the same
    proposition that the fact-check addresses. Code corrections, questions, and
    cases with too little evidence separately. Review unflagged posts too if the
    study needs a prevalence estimate.
    """)
    return


@app.cell(hide_code=True)
def _(data, mo, pd, pilot):
    text_votes = pd.read_parquet(
        data / "pilot_2000" / "layer2_label" / "track2_ai_generated" / "text_detector.parquet",
        columns=["post_id", "media_signal"],
    )
    scored_posts = text_votes.loc[text_votes["post_id"].isin(pilot["post_id"])]
    flagged = scored_posts["media_signal"].eq("synthetic").sum()
    listed_videos = pilot.loc[pilot["brandwatch_media_type"].eq("video")]
    videos_processed = listed_videos["media_type"].eq("video").sum()
    audio_available = listed_videos["audio_path"].notna().sum()
    mo.md(f"""
    ## Detector votes do not establish who wrote a post

    The text models voted synthetic on **{flagged:,} of {len(scored_posts):,}**
    pilot text posts they scored. They did not score replies. The vote does
    not establish authorship. One model was trained to distinguish AI from human
    writing in German academic text, not short Indonesian posts.

    The export listed {len(listed_videos):,} pilot posts as videos.
    The pipeline processed {videos_processed:,} as video and had an audio path for
    {audio_available:,}. We cannot judge speech authenticity when the audio is missing.

    Record AI involvement as unknown unless there is independent evidence. If the
    research needs detector scores, test them on known-origin Indonesian social
    posts first, with topics and generators held out.
    """)
    return

@app.cell(hide_code=True)
def _(data, mo, pd, pilot):
    replies = pd.read_parquet(
        data / "pilot_2000" / "layer2_label" / "track2_ai_generated" / "collect_replies.parquet",
        columns=["post_id", "author"],
    )
    pilot_replies = replies.loc[replies["post_id"].isin(pilot["post_id"])]
    grok_replies = pilot_replies["author"].str.casefold().eq("grok").sum()
    mo.md(f"""
    ## Keep spam and Grok replies separate from claim verdicts

    **Spam:** Label unrelated promotions that use protest hashtags for reach.
    Keep spam available for studying promotion and circulation, but report it
    separately from posts making claims about the protests. A protest hashtag
    or an ad for promotion services does not establish coordination.

    **Grok:** The pilot contains {grok_replies:,} Grok replies among
    {len(pilot_replies):,} stored replies. That is a reply count, not a verdict
    count. Use the parent post, prompt, and reply to code Grok's role as described
    in [Mei and colleagues' study](https://arxiv.org/html/2602.11286v2#S4.SS2). Record explicit
    judgments about a specific claim or image as Grok's judgments, not
    independent fact-checks.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## One reviewed sample can support all three research questions

    | Question | What to measure after review |
    | --- | --- |
    | RQ1a · Prevalence | Weight the coded sample to estimate the share of posts that assert a debunked claim, across the export and among posts coded as about the protests. Report unresolved claims and unknown AI provenance separately. Do not treat unknowns as negatives. |
    | RQ1b · Spread | Start with confirmed claims and trace replies and quotes found in the export. Compare cases with documented AI and non-AI origins only if both groups have enough cases. Missing parents and repost records rule out comparisons of full cascades. |
    | RQ1c · Narratives and traction | Group posts by the claim they make, not just by the hashtags they use. Compare recorded engagement and explicit promotion signals. An ad or solicitation does not establish revenue. |

    Keep all X posts in the study, including spam and off-topic posts. The
    following slides define the codes and draw the sample. Human review is
    deferred, so these are analysis plans, not findings.
    """)
    return


@app.cell(hide_code=True)
def _(mo):
    coding_guide = [
        ("in_scope", ["yes", "no", "unclear"],
         "**yes** if the post refers to the August 2025 DPR protests: the allowance dispute that triggered them, "
         "the demonstrations, policing and casualties, or the demands and responses that followed. "
         "**unclear** if the post's context cannot be resolved. Out-of-scope posts stay in the sample."),
        ("spam", ["yes", "no", "unclear"],
         "**yes** if the post promotes something unrelated to the protests, such as an ad that uses a protest "
         "hashtag for reach. A protest hashtag alone is not spam."),
        ("claim", None,
         "The proposition the post makes. If it makes several, record the one a fact-check debunks if there is one, "
         "otherwise the main one, and list the others in `notes`. Leave blank if it makes none."),
        ("claim_stance", ["asserts", "repeats without endorsing", "questions", "corrects", "no claim", "unclear"],
         "How the post treats the claim."),
        ("fact_check_result", ["debunked same claim", "no match found", "insufficient evidence", "not applicable"],
         "**debunked same claim** if a published fact-check debunks the proposition in `claim`. A post counts as "
         "a hoax only if its stance is also **asserts**. **no match found** is not proof that a claim is true. "
         "**insufficient evidence** if the claim cannot be compared with a fact-check. **not applicable** if the "
         "stance is **no claim**."),
        ("fact_check_url", None, "The fact-check link for **debunked same claim**."),
        ("ai_provenance", ["documented AI", "documented non-AI", "unknown"],
         "**documented AI** only with evidence: a fact-check says so, the poster says so, the media shows a "
         "visible generator watermark or platform AI label, or the SynthID Detector reports a watermark (see below). "
         "**documented non-AI** needs equivalent evidence, such as a fact-check that found the original footage. "
         "Detector scores, Grok replies and a SynthID result of no watermark do not establish provenance."),
        ("ai_evidence", None,
         "The evidence for a documented code, and whether it applies to text, image, or video. For a SynthID "
         "check, write `SynthID Detector: detected` or `SynthID Detector: not detected`, with the check date."),
        ("ai_disclosure", ["yes", "no", "not applicable"],
         "Only when `ai_provenance` is **documented AI**: **yes** if the post itself tells viewers the content is "
         "AI-made (caption, hashtag, platform AI label, or visible generator watermark), otherwise **no**. "
         "An invisible watermark found only by the SynthID Detector is not a disclosure. "
         "**not applicable** for every other provenance code. This measures how much AI content a labelling rule "
         "would reach (RQ2)."),
        ("narrative", None, "The theme of the post's claim."),
        ("promotion_monetization", ["yes", "no", "unclear"],
         "**yes** if the post advertises, solicits payment, or shows another explicit promotion or monetization "
         "signal. Name the type in `notes`. An ad or solicitation does not establish revenue."),
        ("notes", None, "Anything a second reviewer needs, including missing evidence."),
    ]
    coding_values = {column: values for column, values, _ in coding_guide if values}
    coding_fields = [column for column, _, _ in coding_guide]
    guide_rows = "\n    ".join(
        f"| `{column}` | {' / '.join(f'`{value}`' for value in values) if values else 'free text'} | {rule} |"
        for column, values, rule in coding_guide
    )
    mo.md(f"""
    ## Coding guide: separate claims, evidence, and unknowns

    | Column | Codes | Rule |
    | --- | --- | --- |
    {guide_rows}

    Review the available post, media, and thread context together. Mark missing
    evidence rather than guessing. If the post or its media is no longer
    available, code from the export text, write "media unavailable" in `notes`,
    and prefer **unclear** or **insufficient evidence**. Type codes exactly as
    listed; the agreement check rejects anything else.

    **SynthID check (manual).** When you suspect a still-available photo, video
    or audio clip is AI-made, upload the file from the post to the SynthID
    Detector at [synthid.com](https://synthid.com/) and record the result in
    `ai_evidence`. It detects watermarks from Google's generators, including the
    Gemini image model released on 26 August 2025. It does not cover Grok or
    Midjourney, nor OpenAI images made before May 2026, so **not detected** is no
    evidence either way. Each check uploads the file to Google, and the daily
    quota is about 10 checks per user, so check only suspected media from sampled
    posts, never in bulk. OpenAI's verifier is not used: posts from 2025 predate
    its watermark, and none of the downloaded media carries C2PA metadata.
    """)
    kappa_target = 0.7  # Cohen's κ every fixed-code column must reach before the guide is frozen
    coding_instructions = [
        ("Before you start", [
            "Each reviewer codes their own copy alone, saved for example as …-reviewer-a.xlsx and …-reviewer-b.xlsx. "
            "Do not discuss any post until both copies are finished: the agreement check needs independent codes.",
            "Read the Guide sheet first. It holds each coding column's codes and rule.",
            "On the Coding sheet, fill in only the coding columns, in_scope to notes. Do not change sample_id or the "
            "post columns, delete rows, or rename the Coding sheet.",
            "Save as .xlsx. In Google Sheets, use File > Download > Microsoft Excel (.xlsx).",
        ]),
        ("For each post", [
            "Open the link in Url to see the post's photo or video and its thread. If the post is gone, code from "
            "Full Text, write \"media unavailable\" in notes, and prefer unclear or insufficient evidence.",
            "Work left to right, following the Guide. Read the text inside photos too: the claim is often there.",
            "For fact_check_result, search cekfakta.com, turnbackhoax.id and Komdigi's hoax reports "
            "(komdigi.go.id, Berita Hoaks) for the claim.",
            "Without documented evidence, ai_provenance is unknown; expect most posts to be unknown. Run the SynthID "
            "Detector (synthid.com) only on media you already suspect: each check uploads the file to Google, and "
            "the quota is about 10 checks a day.",
            "Fill every drop-down column in every row, using not applicable where the Guide says so: the agreement "
            "check rejects blank codes. Free-text columns may stay blank where the Guide allows.",
        ]),
        ("When both copies are finished", [
            "Upload both files in notebooks/progress_2026-11-26.py, under Reviewer A's and Reviewer B's coded batch. "
            "It reports agreement and Cohen's κ for each drop-down column and lists every cell where you differ.",
            "Resolve each disagreement together. Where a rule was unclear, rewrite it in the guide.",
            f"If every column reaches κ ≥ {kappa_target}, freeze the guide and code the remaining posts. Otherwise "
            "revise the weak rules and code a new calibration batch.",
        ]),
    ]
    return coding_fields, coding_guide, coding_instructions, coding_values, kappa_target


@app.cell(hide_code=True)
def _(coding_fields, coding_guide, coding_instructions, mo, pd, spreadsheet_xlsx, x_rows):
    from random import Random

    sampling_seed = 20250825
    rng = Random(sampling_seed)
    august_per_stratum = 50
    other_per_stratum = 12
    frame = x_rows.assign(
        export_format=x_rows["Subtype"].replace({"photo": "Photo", "video": "Video"}).fillna("Not specified")
    )
    metadata = [
        "month", "export_format", "local_date", "Url", "Full Text", "Media URLs",
        "Engagement Type", "X Reply to", "Expanded URLs", "X Repost of",
        "X Likes", "X Reposts", "X Replies", "Impressions",
    ]
    sampled_groups = []
    for (_month, _), group in frame.groupby(["month", "export_format"], sort=True):
        ordered = group.sort_values("Url", kind="stable")
        population = len(ordered)
        target = august_per_stratum if _month == pd.Period("2025-08", "M") else other_per_stratum
        drawn = min(target, population)
        selected = ordered.iloc[sorted(rng.sample(range(population), drawn))]
        sampled_groups.append(selected[metadata].assign(
            stratum_posts=population,
            stratum_sampled=drawn,
            inclusion_probability=drawn / population,
            sample_weight=population / drawn,
        ))

    review_sample = pd.concat(sampled_groups, ignore_index=True)
    review_sample.insert(0, "sample_id", range(1, len(review_sample) + 1))
    review_sample[coding_fields] = ""
    strata = review_sample[["month", "export_format", "stratum_sampled", "stratum_posts"]].drop_duplicates()
    allocation_table = strata.assign(
        allocation=[
            f"{drawn:,} / {population:,}"
            for drawn, population in zip(strata["stratum_sampled"], strata["stratum_posts"], strict=True)
        ],
    ).pivot(index="month", columns="export_format", values="allocation").fillna("0 / 0")
    allocation_rows = "\n    ".join(
        f"| {month:%b %Y} | " + " | ".join(allocations) + " |"
        for month, *allocations in allocation_table.itertuples(name=None)
    )
    allocation_header = " | ".join(allocation_table.columns)
    allocation_alignment = " | ".join(["---:"] * len(allocation_table.columns))

    mo.vstack([
        mo.md(f"""
        ## The review sample concentrates on August and still covers every month and format

        We drew **{len(review_sample):,} posts** from all **{len(frame):,} X posts**
        without using detector flags. Within each month and Brandwatch media
        subtype, we sorted by post URL, then drew without replacement with seed
        `{sampling_seed}`: up to {august_per_stratum} posts per August stratum and
        {other_per_stratum} per stratum in other months. A blank subtype means
        Brandwatch did not specify a format. It does not mean text only.
        """),
        mo.md(f"""
        | Month | {allocation_header} |
        | --- | {allocation_alignment} |
        {allocation_rows}

        Cells show posts drawn / posts in the export.

        For estimates about the export, each reviewed post represents its stratum's
        export count divided by its sample count. Set a precision target before
        expanding the sample or reporting prevalence.
        """),
        mo.download(lambda: spreadsheet_xlsx(review_sample, coding_guide, coding_instructions),
                    filename="dpr-review-sample.xlsx",
                    label="Download private review sample"),
    ])
    return review_sample, strata


@app.cell(hide_code=True)
def _(coding_guide, coding_instructions, coding_values, kappa_target, mo, review_sample, spreadsheet_xlsx):
    calibration_seed = 20250828
    calibration_per_stratum = 4
    overlap_seed = 20250831
    overlap_share = 0.2
    calibration_batch = (
        review_sample.groupby(["month", "export_format"], sort=True)
        .sample(n=calibration_per_stratum, random_state=calibration_seed)
        .sort_values("sample_id")
    )
    overlap_batch = (
        review_sample.drop(calibration_batch.index)
        .sample(frac=overlap_share, random_state=overlap_seed)
        .sort_values("sample_id")
    )
    mo.vstack([
        mo.md(f"""
        ## Two reviewers code the same {len(calibration_batch)} posts before anyone codes the rest

        We drew {calibration_per_stratum} posts from each month and format in the
        review sample with seed `{calibration_seed}`. Each reviewer codes their own
        copy without discussing it. Cohen's kappa then compares the two reviewers on
        each of the {len(coding_values)} columns with fixed codes, correcting for
        agreement expected by chance.

        Freeze the guide when no column falls below κ = {kappa_target}, then resolve
        the disagreements and code the remaining posts. A column where both
        reviewers used a single code agrees fully but has no κ, so it does not
        block freezing. If a column falls short, revise its rule and run a new
        calibration round on different posts. Calibration posts stay in the review
        sample; recode them under the frozen guide.

        Rare codes may not appear in so few posts. During full coding, both
        reviewers independently code an overlap batch of **{len(overlap_batch)}
        posts**, {overlap_share:.0%} of the rest, drawn with seed `{overlap_seed}`.
        Run the same check on it. If a column falls below the target there, revise
        its rule and recode that column for every post coded so far.
        """),
        mo.download(lambda: spreadsheet_xlsx(calibration_batch, coding_guide, coding_instructions),
                    filename="dpr-calibration-batch.xlsx", label="Download private calibration batch"),
        mo.download(lambda: spreadsheet_xlsx(overlap_batch, coding_guide, coding_instructions),
                    filename="dpr-overlap-batch.xlsx", label="Download private overlap batch"),
    ])
    return calibration_batch, overlap_batch


@app.cell(hide_code=True)
def _(mo):
    coded_a = mo.ui.file(filetypes=[".xlsx"], label="Reviewer A's coded batch")
    coded_b = mo.ui.file(filetypes=[".xlsx"], label="Reviewer B's coded batch")
    mo.vstack([coded_a, coded_b])
    return coded_a, coded_b


@app.cell(hide_code=True)
def _(calibration_batch, coded_a, coded_b, coding_values, kappa_target, mo, overlap_batch, read_coding_xlsx):
    from pipeline.agreement import cohen_kappa

    mo.stop(not (coded_a.value and coded_b.value), mo.md("Upload both reviewers' coded workbooks to compute agreement."))
    batch_ids = {
        "calibration": set(calibration_batch["sample_id"].astype(str)),
        "overlap": set(overlap_batch["sample_id"].astype(str)),
    }
    accepted_codes = {column: {value.casefold() for value in values} for column, values in coding_values.items()}

    def read_codes(upload):
        name = upload.name()
        rows = read_coding_xlsx(upload.contents())
        missing = sorted({"sample_id", *coding_values} - set(rows.columns))
        mo.stop(bool(missing), mo.md(f"`{name}` is missing columns: {', '.join(missing)}"))
        rows = rows.set_index("sample_id")
        batch = next((label for label, ids in batch_ids.items() if set(rows.index) == ids), None)
        mo.stop(
            rows.index.duplicated().any() or batch is None,
            mo.md(f"`{name}` does not contain exactly the sample IDs of the calibration or overlap batch."),
        )
        codes = rows[list(coding_values)].apply(lambda column: column.str.strip().str.casefold())
        invalid = [
            f"- sample {sample_id}, `{column}`: `{value or '(blank)'}`"
            for column, accepted in accepted_codes.items()
            for sample_id, value in codes.loc[~codes[column].isin(accepted), column].items()
        ]
        mo.stop(bool(invalid), mo.md(f"`{name}` has codes outside the guide:\n\n" + "\n".join(invalid)))
        codes.index = codes.index.astype(int)
        return codes.sort_index(), batch

    def column_agreement(a, b):
        observed = a.eq(b).mean()
        kappa = cohen_kappa(a, b)
        if kappa is None:
            return observed, None, "one shared code: does not block"
        return observed, kappa, "meets target" if kappa >= kappa_target else "below target"

    codes_a, batch_a = read_codes(coded_a)
    codes_b, batch_b = read_codes(coded_b)
    mo.stop(batch_a != batch_b, mo.md("The two files come from different batches."))
    agreement = {column: column_agreement(codes_a[column], codes_b[column]) for column in coding_values}
    below = sum(status == "below target" for _, _, status in agreement.values())
    agreement_table = "\n        ".join(
        f"| `{column}` | {observed:.0%} | {'n/a' if kappa is None else f'{kappa:.2f}'} | {status} |"
        for column, (observed, kappa, status) in agreement.items()
    )
    disagreements = (
        codes_a.compare(codes_b, result_names=("reviewer_a", "reviewer_b"))
        .stack(level=0, future_stack=True).dropna(how="all")
        .rename_axis(["sample_id", "column"]).reset_index()
    )
    headline = (
        f"No column falls below κ = {kappa_target} on the {batch_a} batch" if below == 0
        else f"{below} of {len(coding_values)} columns fall below κ = {kappa_target} on the {batch_a} batch"
    )
    mo.vstack([
        mo.md(f"""
        ## {headline}

        | Column | Raw agreement | Cohen's κ | Status |
        | --- | ---: | ---: | --- |
        {agreement_table}

        {len(disagreements):,} coded cells disagree. Resolve each one, and revise
        the rule of any column below the target, as the batch slide describes.
        """),
        mo.ui.table(disagreements, selection=None),
    ])
    return


if __name__ == "__main__":
    app.run()
