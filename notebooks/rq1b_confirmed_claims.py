import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    from io import BytesIO
    from pathlib import Path

    import marimo as mo
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer

    from pipeline.hf import embed
    from pipeline.layer1_prepare import export, x_only
    from pipeline.layer2_label.track1_hoax.claimed_false import is_false_rating
    from pipeline.spreadsheet import spreadsheet_csv

    data = Path(__file__).resolve().parent.parent / "data"
    return BytesIO, TfidfVectorizer, data, embed, export, is_false_rating, mo, pd, spreadsheet_csv, x_only


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # RQ1b starts from fact-checks, not from a random sample

    Spread analysis needs posts that make a claim a published fact-check debunked.
    A random sample holds too few of them, so this notebook works from the
    fact-checks instead. It builds lists for people to code. It does not decide
    whether any post matches a fact-check.

    1. People code which fact-checks are about the August 2025 DPR protests.
    2. For each in-scope fact-check, people screen the posts that keyword and
       semantic search rank highest.
    3. Posts screened as making the same claim form the confirmed set that RQ1b
       traces through replies and quotes.
    """)
    return


@app.cell(hide_code=True)
def _(data, is_false_rating, mo, pd, spreadsheet_csv):
    window_start = pd.Timestamp("2025-08-01", tz="Asia/Jakarta")
    window_end = pd.Timestamp("2025-11-01", tz="Asia/Jakarta")
    fact_check_tables = data / "layer2_label" / "track1_hoax"
    komdigi = pd.read_parquet(fact_check_tables / "komdigi.parquet")
    google = pd.read_parquet(fact_check_tables / "google_fact_check.parquet")
    google = google.loc[google["textual_rating"].map(is_false_rating)]

    def jakarta_day(dates):
        return dates.dt.tz_convert("Asia/Jakarta").dt.strftime("%Y-%m-%d").fillna("")

    def in_window(dates):
        jakarta = dates.dt.tz_convert("Asia/Jakarta")
        return jakarta.ge(window_start) & jakarta.lt(window_end)

    komdigi = komdigi.loc[in_window(komdigi["published_at"])]
    google = google.loc[in_window(google["published_at"]) | in_window(google["claim_date"])]
    seeds = pd.concat([
        pd.DataFrame({
            "source": "Komdigi",
            "review_date": jakarta_day(komdigi["published_at"]),
            "claim_date": "",
            "claim_text": komdigi["claim_text"],
            "title": komdigi["title"],
            "rating": "hoax category",
            "source_url": komdigi["source_url"],
            "explanation": komdigi["explanation"].fillna(""),
        }),
        pd.DataFrame({
            "source": google["publisher_name"],
            "review_date": jakarta_day(google["published_at"]),
            "claim_date": jakarta_day(google["claim_date"]),
            "claim_text": google["claim_text"],
            "title": google["review_title"].fillna(""),
            "rating": google["textual_rating"],
            "source_url": google["source_url"],
            "explanation": "",
        }),
    ]).sort_values(["review_date", "claim_date", "source_url", "claim_text"], kind="stable", ignore_index=True)
    seeds.insert(0, "seed_id", range(1, len(seeds) + 1))
    source_rows = "\n    ".join(
        f"| {source} | {count:,} |" for source, count in seeds["source"].value_counts().items()
    )
    mo.vstack([
        mo.md(f"""
        ## {len(seeds):,} fact-checks from August–October 2025 need a scope code

        | Source | Fact-checks |
        | --- | ---: |
        {source_rows}

        Komdigi rows are every item in its hoax category published from
        1 August through 31 October 2025, Jakarta time. Google rows are reviews
        rated false whose review date or claim date falls in that window. Google
        found them with queries derived from the posts (see
        `pipeline/layer2_label/track1_hoax/google_fact_check.py`). CekFakta is not
        included because it does not respond from this machine.

        Code `in_scope` as **yes**, **no**, or **unclear**, using the coding
        guide's rule for posts: the fact-check must be about the August 2025 DPR
        protests, their triggers, or what followed.
        """),
        mo.download(lambda: spreadsheet_csv(seeds.assign(in_scope="")), filename="rq1b-seed-fact-checks.csv",
                    label="Download the seed list"),
    ])
    return (seeds,)


@app.cell(hide_code=True)
def _(mo):
    scope_file = mo.ui.file(filetypes=[".csv"], label="Coded seed list")
    scope_file
    return (scope_file,)


@app.cell(hide_code=True)
def _(BytesIO, mo, pd, scope_file, seeds):
    mo.stop(not scope_file.value, mo.md("Upload the coded seed list to build the screening sheet."))
    coded_seeds = pd.read_csv(BytesIO(scope_file.contents()), dtype=str, keep_default_na=False)
    missing_columns = sorted({"seed_id", "source_url", "in_scope"} - set(coded_seeds.columns))
    mo.stop(bool(missing_columns), mo.md(f"The seed list is missing columns: {', '.join(missing_columns)}"))
    expected_seeds = set(zip(seeds["seed_id"].astype(str), seeds["source_url"], strict=True))
    received_seeds = list(zip(coded_seeds["seed_id"], coded_seeds["source_url"], strict=True))
    mo.stop(
        len(received_seeds) != len(set(received_seeds)) or set(received_seeds) != expected_seeds,
        mo.md("The uploaded file does not hold exactly the seed list's fact-checks."),
    )
    scope_codes = coded_seeds.set_index("seed_id")["in_scope"].str.strip().str.casefold()
    invalid_scope = scope_codes.loc[~scope_codes.isin(["yes", "no", "unclear"])]
    mo.stop(
        not invalid_scope.empty,
        mo.md("Codes outside yes / no / unclear:\n\n" + "\n".join(
            f"- seed {seed_id}: `{code or '(blank)'}`" for seed_id, code in invalid_scope.items()
        )),
    )
    scope_counts = scope_codes.value_counts()
    in_scope_seeds = seeds.loc[seeds["seed_id"].astype(str).map(scope_codes).eq("yes")]
    mo.stop(in_scope_seeds.empty, mo.md("No fact-check is coded **yes**, so there is nothing to screen."))
    mo.md(f"""
    ## {len(in_scope_seeds):,} of {len(seeds):,} fact-checks are about the protests

    {scope_counts.get("no", 0):,} were coded **no** and {scope_counts.get("unclear", 0):,}
    **unclear**. Unclear fact-checks are left out of screening; resolve them and
    upload the file again to include them.
    """)
    return (in_scope_seeds,)


@app.cell(hide_code=True)
def _(TfidfVectorizer, data, embed, export, mo, x_only):
    posts = x_only.run(export.run(data / "raw" / "brandwatch_export_indonesia_gelap.csv"))
    posts = posts[["post_id", "created_at", "url", "full_text", "media_urls"]]
    # Links and @mentions carry no claim; identical remaining texts are screened once.
    clean_text = (
        posts["full_text"].fillna("")
        .str.replace(r"https?://\S+|www\.\S+|@\w+", " ", regex=True)
        .str.split().str.join(" ")
    )
    posts = posts.assign(clean_text=clean_text, text_key=clean_text.str.casefold()).loc[clean_text.ne("")]
    texts = (
        posts.sort_values(["created_at", "post_id"], kind="stable")
        .groupby("text_key", sort=True)
        .agg(
            post_text=("full_text", "first"),
            clean_text=("clean_text", "first"),
            example_url=("url", "first"),
            media_urls=("media_urls", "first"),
            posts_with_text=("post_id", "size"),
        )
        .reset_index()
    )
    texts.insert(0, "text_id", range(1, len(texts) + 1))
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    text_terms = tfidf.fit_transform(texts["clean_text"])
    with mo.persistent_cache(name="rq1b_text_embeddings"):
        text_vectors = embed(texts["clean_text"].tolist())
    return text_terms, text_vectors, texts, tfidf


@app.cell(hide_code=True)
def _(embed, in_scope_seeds, mo, pd, spreadsheet_csv, text_terms, text_vectors, texts, tfidf):
    candidates_per_fact_check = 50
    # Reciprocal rank fusion constant (Cormack, Clarke & Buettcher 2009).
    fusion_k = 60
    screening_seed = 20250901
    claims = in_scope_seeds["claim_text"].tolist()
    keyword_scores = (text_terms @ tfidf.transform(claims).T).toarray()
    semantic_scores = text_vectors @ embed(claims).T

    def ranks(scores):
        """Rank of each text for each claim, 1 = highest score."""
        return (-scores).argsort(axis=0, kind="stable").argsort(axis=0, kind="stable") + 1

    fused = 1 / (fusion_k + ranks(keyword_scores)) + 1 / (fusion_k + ranks(semantic_scores))
    top_texts = (-fused).argsort(axis=0, kind="stable")[:candidates_per_fact_check]
    pairs = pd.concat([
        texts.iloc[top_texts[:, position]].assign(seed_id=seed_id, fact_check_claim=claim, fact_check_url=url)
        for position, (seed_id, claim, url) in enumerate(
            in_scope_seeds[["seed_id", "claim_text", "source_url"]].itertuples(index=False)
        )
    ])
    # Shuffled within each fact-check so the sheet does not reveal search rank.
    screening = (
        pairs.sample(frac=1, random_state=screening_seed)
        .sort_values("seed_id", kind="stable")
        [["seed_id", "fact_check_claim", "fact_check_url", "text_id", "post_text", "example_url",
          "posts_with_text", "media_urls"]]
        .reset_index(drop=True)
    )
    screening.insert(0, "pair_id", range(1, len(screening) + 1))
    screening[["same_claim", "claim_stance", "notes"]] = ""
    mo.vstack([
        mo.md(f"""
        ## {len(screening):,} post–fact-check pairs to screen

        For each of the {len(in_scope_seeds):,} in-scope fact-checks, we ranked
        {len(texts):,} distinct post texts by keyword (TF-IDF over words and word
        pairs) and by meaning (the pipeline's multilingual sentence embeddings),
        fused the two rankings, and kept the top {candidates_per_fact_check}.
        Identical texts appear once; `posts_with_text` counts the copies. Within
        each fact-check the pairs are shuffled with seed `{screening_seed}`, and
        the sheet shows no scores or ranks.

        | Column | Codes | Rule |
        | --- | --- | --- |
        | `same_claim` | `yes` / `no` / `unclear` | **yes** if the post makes the claim the fact-check addresses, whatever its stance. A related topic is **no**. |
        | `claim_stance` | `asserts` / `repeats without endorsing` / `questions` / `corrects` / `unclear` | Only when `same_claim` is **yes**; the coding guide's stance codes. |
        | `notes` | free text | What the decision rests on, including media you opened. |

        Search reads post text only. A claim carried only by an image or video,
        with no matching text, will not be found.
        """),
        mo.download(lambda: spreadsheet_csv(screening), filename="rq1b-screening-pairs.csv",
                    label="Download the screening sheet"),
    ])
    return (screening,)


if __name__ == "__main__":
    app.run()
