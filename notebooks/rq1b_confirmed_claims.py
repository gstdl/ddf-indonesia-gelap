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

    from pipeline.agreement import cohen_kappa
    from pipeline.hf import embed
    from pipeline.layer1_prepare import export, x_only
    from pipeline.layer2_label.track1_hoax.claimed_false import is_false_rating
    from pipeline.spreadsheet import spreadsheet_csv

    data = Path(__file__).resolve().parent.parent / "data"
    return (
        BytesIO, TfidfVectorizer, cohen_kappa, data, embed, export, is_false_rating, mo, pd, spreadsheet_csv, x_only,
    )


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
    turnbackhoax = pd.read_parquet(fact_check_tables / "turnbackhoax.parquet")
    turnbackhoax = turnbackhoax.loc[turnbackhoax["textual_rating"].map(is_false_rating)]

    def jakarta_day(dates):
        return dates.dt.tz_convert("Asia/Jakarta").dt.strftime("%Y-%m-%d").fillna("")

    def in_window(dates):
        jakarta = dates.dt.tz_convert("Asia/Jakarta")
        return jakarta.ge(window_start) & jakarta.lt(window_end)

    komdigi = komdigi.loc[in_window(komdigi["published_at"])]
    google = google.loc[in_window(google["published_at"]) | in_window(google["claim_date"])]
    turnbackhoax = turnbackhoax.loc[in_window(turnbackhoax["published_at"])]
    # Google also lists some Komdigi and TurnBackHoax articles; keep those once, from the publisher's own table.
    google = google.loc[~google["source_url"].isin(set(komdigi["source_url"]) | set(turnbackhoax["source_url"]))]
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
        pd.DataFrame({
            "source": "TurnBackHoax (Mafindo)",
            "review_date": jakarta_day(turnbackhoax["published_at"]),
            "claim_date": "",
            "claim_text": turnbackhoax["claim_text"],
            "title": turnbackhoax["title"],
            "rating": turnbackhoax["textual_rating"],
            "source_url": turnbackhoax["source_url"],
            "explanation": turnbackhoax["explanation"],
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
        1 August through 31 October 2025, Jakarta time. TurnBackHoax rows are
        Mafindo articles published in that window whose title label means false
        (for example **SALAH** or **PENIPUAN**, not **PARODI** or **BELUM
        TERBUKTI**). Google rows are reviews rated false whose review date or
        claim date falls in the window. They come from Google's full listings of
        AFP Periksa Fakta and Tirto, plus queries derived from the posts (see
        `pipeline/layer2_label/track1_hoax/google_fact_check.py`).
        CekFakta is not included because it does not respond from this machine.
        The same claim can appear from more than one fact-checker; code each row.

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
def _(TfidfVectorizer, data, embed, export, mo, pd, x_only):
    x_posts = x_only.run(export.run(data / "raw" / "brandwatch_export_indonesia_gelap.csv"))
    image_texts = pd.read_parquet(data / "layer1_prepare" / "short_post_image_text.parquet")
    posts = x_posts[["post_id", "created_at", "url", "full_text", "media_urls"]].merge(
        image_texts[["post_id", "image_text"]], on="post_id", how="left", validate="one_to_one"
    )
    posts["image_text"] = posts["image_text"].fillna("")
    # Links and @mentions carry no claim. Short photo posts are searched with their image's OCR text too.
    # Identical searched texts are screened once.
    clean_text = (
        (posts["full_text"].fillna("") + " " + posts["image_text"])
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
            image_text=("image_text", "first"),
            example_url=("url", "first"),
            media_urls=("media_urls", "first"),
            posts_with_text=("post_id", "size"),
        )
        .reset_index()
    )
    texts.insert(0, "text_id", range(1, len(texts) + 1))
    post_texts = posts[["post_id", "text_key"]].merge(texts[["text_key", "text_id"]], on="text_key")[["post_id", "text_id"]]
    tfidf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    text_terms = tfidf.fit_transform(texts["clean_text"])
    with mo.persistent_cache(name="rq1b_text_embeddings"):
        text_vectors = embed(texts["clean_text"].tolist())
    return post_texts, text_terms, text_vectors, texts, tfidf, x_posts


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
        [["seed_id", "fact_check_claim", "fact_check_url", "text_id", "post_text", "image_text", "example_url",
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

        Search reads post text. For photo posts with at most three words of
        text, it also reads the photo's OCR text, shown in `image_text`. Any other
        claim carried only by an image or video will not be found.
        """),
        mo.download(lambda: spreadsheet_csv(screening), filename="rq1b-screening-pairs.csv",
                    label="Download the screening sheet"),
    ])
    return (screening,)


@app.cell(hide_code=True)
def _(mo, screening, spreadsheet_csv):
    overlap_seed = 20250903
    overlap_share = 0.2
    kappa_target = 0.7
    overlap_pairs = (
        screening.sample(frac=overlap_share, random_state=overlap_seed)
        .sort_values("pair_id", kind="stable", ignore_index=True)
    )
    mo.vstack([
        mo.md(f"""
        ## Two reviewers screen the same {len(overlap_pairs):,} pairs before anyone screens the rest

        We drew {overlap_share:.0%} of the screening pairs with seed `{overlap_seed}`.
        Each reviewer codes their own copy of this overlap batch without discussing
        it. Cohen's kappa then compares the two reviewers, correcting for agreement
        expected by chance: on `same_claim` over every overlap pair, and on
        `claim_stance` over the pairs both reviewers coded **yes**.

        Screen the rest of the sheet when no column falls below κ = {kappa_target},
        after resolving the disagreements and copying the agreed codes into the
        full sheet. A column where both reviewers used a single code agrees fully
        but has no κ, so it does not block. If a column falls short, revise its
        rule and recode that column for every pair coded so far.
        """),
        mo.download(lambda: spreadsheet_csv(overlap_pairs), filename="rq1b-overlap-pairs.csv",
                    label="Download the overlap batch"),
    ])
    return kappa_target, overlap_pairs


@app.cell(hide_code=True)
def _(BytesIO, mo, pd):
    screening_codes = {
        "same_claim": ["yes", "no", "unclear"],
        "claim_stance": ["asserts", "repeats without endorsing", "questions", "corrects", "unclear"],
    }

    def read_screening(upload, sheet, sheet_name):
        """Codes of an uploaded copy of `sheet`, indexed by pair_id; stops the cell on any invalid row."""
        name = upload.name()
        rows = pd.read_csv(BytesIO(upload.contents()), dtype=str, keep_default_na=False)
        missing = sorted({"pair_id", "seed_id", "text_id", *screening_codes} - set(rows.columns))
        mo.stop(bool(missing), mo.md(f"`{name}` is missing columns: {', '.join(missing)}"))
        mo.stop(
            rows["pair_id"].duplicated().any() or set(rows["pair_id"]) != set(sheet["pair_id"].astype(str)),
            mo.md(f"`{name}` does not contain exactly the pair IDs of the {sheet_name}."),
        )
        compared = sheet[["pair_id", "seed_id", "text_id"]].astype(str).merge(
            rows[["pair_id", "seed_id", "text_id"]], on="pair_id", suffixes=("", "_uploaded")
        )
        changed = compared.loc[
            compared["seed_id"].ne(compared["seed_id_uploaded"]) | compared["text_id"].ne(compared["text_id_uploaded"]),
            "pair_id",
        ]
        mo.stop(
            not changed.empty,
            mo.md(f"`{name}` changes the `seed_id` or `text_id` of these pair IDs: {', '.join(changed)}"),
        )
        codes = rows.set_index("pair_id")[list(screening_codes)].apply(lambda column: column.str.strip().str.casefold())
        same_claim = codes["same_claim"].eq("yes")
        stance = codes["claim_stance"]
        invalid = [
            *(f"- pair {pair_id}, `same_claim`: `{code or '(blank)'}`"
              for pair_id, code in codes.loc[~codes["same_claim"].isin(screening_codes["same_claim"]),
                                             "same_claim"].items()),
            *(f"- pair {pair_id}, `claim_stance`: `{code or '(blank)'}` (needs a stance code when `same_claim` is yes)"
              for pair_id, code in stance.loc[same_claim & ~stance.isin(screening_codes["claim_stance"])].items()),
            *(f"- pair {pair_id}, `claim_stance`: `{code}` (leave blank unless `same_claim` is yes)"
              for pair_id, code in stance.loc[~same_claim & stance.ne("")].items()),
        ]
        mo.stop(bool(invalid), mo.md(f"`{name}` has codes outside the screening rules:\n\n" + "\n".join(invalid)))
        codes.index = codes.index.astype(int)
        return codes.sort_index()

    return read_screening, screening_codes


@app.cell(hide_code=True)
def _(mo):
    overlap_a = mo.ui.file(filetypes=[".csv"], label="Reviewer A's coded overlap batch")
    overlap_b = mo.ui.file(filetypes=[".csv"], label="Reviewer B's coded overlap batch")
    mo.vstack([overlap_a, overlap_b])
    return overlap_a, overlap_b


@app.cell(hide_code=True)
def _(cohen_kappa, kappa_target, mo, overlap_a, overlap_b, overlap_pairs, pd, read_screening):
    mo.stop(
        not (overlap_a.value and overlap_b.value),
        mo.md("Upload both reviewers' coded overlap batches to compute agreement."),
    )
    codes_a = read_screening(overlap_a, overlap_pairs, "overlap batch")
    codes_b = read_screening(overlap_b, overlap_pairs, "overlap batch")
    both_yes = codes_a["same_claim"].eq("yes") & codes_b["same_claim"].eq("yes")
    compared_codes = {
        "same_claim": (codes_a["same_claim"], codes_b["same_claim"]),
        "claim_stance": (codes_a.loc[both_yes, "claim_stance"], codes_b.loc[both_yes, "claim_stance"]),
    }

    def column_agreement(a, b):
        if a.empty:
            return None, None, "no pair both coded yes: not measured"
        observed = a.eq(b).mean()
        kappa = cohen_kappa(a, b)
        if kappa is None:
            return observed, None, "one shared code: does not block"
        return observed, kappa, "meets target" if kappa >= kappa_target else "below target"

    agreement = {column: (len(a), *column_agreement(a, b)) for column, (a, b) in compared_codes.items()}
    below = sum(status == "below target" for *_, status in agreement.values())
    agreement_table = "\n        ".join(
        f"| `{column}` | {pairs:,} | {'n/a' if observed is None else f'{observed:.0%}'} | "
        f"{'n/a' if kappa is None else f'{kappa:.2f}'} | {status} |"
        for column, (pairs, observed, kappa, status) in agreement.items()
    )
    disagreements = pd.concat([
        pd.DataFrame({"pair_id": a.index, "column": column, "reviewer_a": a.to_numpy(), "reviewer_b": b.to_numpy()})
        .loc[a.ne(b).to_numpy()]
        for column, (a, b) in compared_codes.items()
    ]).merge(overlap_pairs[["pair_id", "seed_id", "fact_check_claim", "example_url"]], on="pair_id").sort_values(
        ["pair_id", "column"], kind="stable", ignore_index=True
    )
    headline = (
        f"No screening column falls below κ = {kappa_target} on the overlap batch" if below == 0
        else f"{below} of {len(agreement)} screening columns fall below κ = {kappa_target} on the overlap batch"
    )
    mo.vstack([
        mo.md(f"""
        ## {headline}

        | Column | Pairs compared | Raw agreement | Cohen's κ | Status |
        | --- | ---: | ---: | ---: | --- |
        {agreement_table}

        {len(disagreements):,} coded cells disagree. `claim_stance` is compared only
        on the {both_yes.sum():,} pairs both reviewers coded **yes**. Resolve each
        disagreement, and revise the rule of any column below the target, as the
        overlap batch section describes.
        """),
        mo.ui.table(disagreements, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    screened_file = mo.ui.file(filetypes=[".csv"], label="Screened sheet")
    screened_file
    return (screened_file,)


@app.cell(hide_code=True)
def _(mo, pd, post_texts, read_screening, screened_file, screening, screening_codes, spreadsheet_csv, x_posts):
    mo.stop(not screened_file.value, mo.md("Upload the screened sheet to build the confirmed set."))
    screened_codes = read_screening(screened_file, screening, "screening sheet")
    confirmed_pairs = (
        screening[["pair_id", "seed_id", "fact_check_claim", "fact_check_url", "text_id"]]
        .join(screened_codes[["same_claim", "claim_stance"]], on="pair_id")
        .loc[lambda screened: screened["same_claim"].eq("yes")]
        .drop(columns="same_claim")
    )
    mo.stop(confirmed_pairs.empty, mo.md("No pair is coded **yes**, so there is nothing to trace."))
    post_details = x_posts[["post_id", "created_at", "url", "author", "author_id", "full_text"]]
    # Every X post whose text, without links and mentions, matches a confirmed pair's text.
    confirmed_posts = (
        confirmed_pairs.merge(post_texts, on="text_id").merge(post_details, on="post_id")
        .sort_values(["seed_id", "created_at", "post_id"], kind="stable", ignore_index=True)
    )
    status_link = r"(?i)\bhttps?://(?:(?:www|mobile)\.)?(?:x\.com|twitter\.com)/[\w/]+?/status(?:es)?/([0-9]+)(?!\w)"
    reply_rows = x_posts.loc[x_posts["engagement_type"].eq("REPLY")]
    quote_rows = x_posts.loc[x_posts["engagement_type"].eq("QUOTE")]
    reply_parents = reply_rows["reply_to_url"].str.extract(status_link, expand=False).dropna()
    # A quote's parent is the first X post link in its expanded URLs that is not the quote itself.
    quote_links = quote_rows["expanded_urls"].str.extractall(status_link)[0]
    quote_own_ids = quote_links.index.get_level_values(0).map(x_posts["post_id"])
    quote_parents = quote_links.loc[quote_links.ne(quote_own_ids)].groupby(level=0, sort=False).first()
    parent_links = pd.concat([
        pd.DataFrame({"interaction": "reply", "parent_post_id": reply_parents}),
        pd.DataFrame({"interaction": "quote", "parent_post_id": quote_parents}),
    ])
    replies_with_parent = parent_links.loc[
        parent_links["interaction"].eq("reply"), "parent_post_id"].isin(x_posts["post_id"]).sum()
    quotes_with_parent = parent_links.loc[
        parent_links["interaction"].eq("quote"), "parent_post_id"].isin(x_posts["post_id"]).sum()
    confirmed_parents = confirmed_posts[["seed_id", "fact_check_claim", "post_id", "url", "claim_stance"]].rename(
        columns={"post_id": "parent_post_id", "url": "parent_url", "claim_stance": "parent_stance"}
    )
    interactions = (
        parent_links.join(post_details).merge(confirmed_parents, on="parent_post_id")
        [["seed_id", "fact_check_claim", "interaction", "parent_post_id", "parent_url", "parent_stance",
          "post_id", "created_at", "url", "author", "author_id", "full_text"]]
        .sort_values(["seed_id", "created_at", "post_id"], kind="stable", ignore_index=True)
    )
    jakarta_date = confirmed_posts["created_at"].dt.tz_convert("Asia/Jakarta").dt.strftime("%Y-%m-%d")
    spread = confirmed_posts.assign(jakarta_date=jakarta_date).groupby("seed_id").agg(
        fact_check_claim=("fact_check_claim", "first"),
        confirmed_posts=("post_id", "nunique"),
        distinct_authors=("author_id", "nunique"),
        first_date=("jakarta_date", "min"),
        last_date=("jakarta_date", "max"),
    )
    spread = spread.join(
        pd.crosstab(interactions["seed_id"], interactions["interaction"])
        .reindex(index=spread.index, columns=["reply", "quote"], fill_value=0).astype(int)
        .rename(columns={"reply": "replies_found", "quote": "quotes_found"})
    ).join(
        pd.crosstab(confirmed_posts["seed_id"], confirmed_posts["claim_stance"])
        .reindex(index=spread.index, columns=screening_codes["claim_stance"], fill_value=0).astype(int)
    ).reset_index()
    mo.vstack([
        mo.md(f"""
        ## {len(spread):,} fact-checked claims were confirmed in {confirmed_posts["post_id"].nunique():,} posts

        {len(confirmed_pairs):,} screened pairs are coded **yes**. Each pair stands
        for every X post with the same text once links and mentions are removed;
        a post confirmed for two fact-checks counts under both. Stance columns count
        posts by the stance coded for their text. Within the export,
        {interactions["interaction"].eq("reply").sum():,} replies and
        {interactions["interaction"].eq("quote").sum():,} quotes point to a confirmed
        post. Replies are matched by Brandwatch's reply-to field. Quotes are matched
        by the first X post link in Expanded URLs that does not point to the quote
        itself, a candidate rather than a verified link.

        These counts are lower bounds within the export, not cascades. Most linked
        parents are missing from the export: only {replies_with_parent:,} of
        {len(reply_rows):,} replies and {quotes_with_parent:,} of {len(quote_rows):,}
        quotes point to a post that is also in it. The export does not record
        reposts, so a claim that spread by reposting looks smaller here than on X.
        """),
        mo.ui.table(spread, selection=None),
        mo.download(lambda: spreadsheet_csv(confirmed_posts), filename="rq1b-confirmed-posts.csv",
                    label="Download the confirmed posts"),
        mo.download(lambda: spreadsheet_csv(interactions), filename="rq1b-traced-interactions.csv",
                    label="Download the traced replies and quotes"),
    ])
    return


if __name__ == "__main__":
    app.run()
