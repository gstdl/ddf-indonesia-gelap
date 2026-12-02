import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    from io import BytesIO
    from pathlib import Path
    from random import Random

    import altair as alt
    import marimo as mo
    import pandas as pd

    from pipeline.agreement import cohen_kappa
    from pipeline.fact_check_archive import AI_TERMS, FORM_TERMS, load_archive, media_form, mentions_ai
    from pipeline.spreadsheet import spreadsheet_csv

    data = Path(__file__).resolve().parent.parent / "data"
    return (
        AI_TERMS, BytesIO, FORM_TERMS, Random, alt, cohen_kappa, data, load_archive, media_form, mentions_ai, mo, pd,
        spreadsheet_csv,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # RQ1: how fact-checked hoaxes changed with generative AI

    This notebook reads three fact-check archives, Komdigi, TurnBackHoax and
    AFP Periksa Fakta (false-rated items only). **They show what fact-checkers
    chose to cover, not how common hoaxes were.** Every count and share below
    is a share of fact-checks, not of hoaxes in circulation.

    The AI and media-form flags come from keyword rules. They are candidates
    until people code the validation sample at the end of this notebook; the
    correction section turns the coded sample into corrected AI shares.
    """)
    return


@app.cell(hide_code=True)
def _(data, load_archive, mo):
    archive = load_archive(data)
    counts = archive.pivot_table(index="year", columns="source", values="source_url", aggfunc="count", fill_value=0)
    count_rows = "\n    ".join(
        f"| {year} | " + " | ".join(f"{value:,}" for value in values) + " |"
        for year, *values in counts.itertuples(name=None)
    )
    komdigi_2018 = int(counts.loc[2018, "Komdigi"]) if 2018 in counts.index else 0
    mo.md(f"""
    ## The archives hold {len(archive):,} false-rated fact-checks, enough per year from 2019 on

    | Year | {' | '.join(counts.columns)} |
    | --- | {' | '.join(['---:'] * len(counts.columns))} |
    {count_rows}

    Komdigi 2018 holds only {komdigi_2018:,} items and TurnBackHoax's early
    years are thin too, so trends and the validation sample start in 2019.
    TurnBackHoax counts only items whose title label is a false rating. AFP
    Periksa Fakta counts the review pages Google's Fact Check Tools lists for
    AFP's site that rate at least one claim false; Google's index may not hold
    all of AFP's reviews.
    """)
    return (archive,)


@app.cell(hide_code=True)
def _(AI_TERMS, alt, archive, mentions_ai, mo):
    flagged_archive = archive.assign(flagged=mentions_ai(archive["text"]))
    trend = (
        flagged_archive.loc[flagged_archive["year"] >= 2019]
        .groupby(["source", "year"], sort=True)
        .agg(items=("flagged", "size"), flagged_items=("flagged", "sum"))
        .reset_index()
    )
    trend["share"] = trend["flagged_items"] / trend["items"]
    endpoints = [
        f"{source} {first.share:.1%} in {first.year} → {last.share:.1%} in {last.year}"
        for source, group in trend.groupby("source", sort=True)
        for first, last in [(group.iloc[0], group.iloc[-1])]
    ]
    trend_chart = (
        alt.Chart(trend)
        .mark_line(point=True)
        .encode(
            x=alt.X("year:O", title="Publication year, Jakarta time", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="Share of fact-checks mentioning AI", axis=alt.Axis(format="%")),
            color=alt.Color("source:N", title="Archive"),
            tooltip=[
                alt.Tooltip("source:N", title="Archive"),
                alt.Tooltip("year:O", title="Year"),
                alt.Tooltip("flagged_items:Q", title="Fact-checks mentioning AI", format=",d"),
                alt.Tooltip("items:Q", title="All fact-checks", format=",d"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
            ],
        )
        .properties(width=560, height=260)
    )
    mo.vstack([
        mo.md(f"""
        ## Keyword flags for AI: {'; '.join(endpoints)}

        Share of each archive's fact-checks per year whose text matches an AI
        term. These are fact-checker coverage shares and keyword candidates, not
        validated counts. The text read is the title plus the full article
        (Komdigi), the conclusion (TurnBackHoax) or the reviewed claims (AFP
        Periksa Fakta), so levels are not directly comparable across archives;
        compare each archive's trend with itself.
        Terms (regular expressions, case-insensitive except `AI`):
        {', '.join(f'`{term}`' for term in AI_TERMS)}.
        """),
        trend_chart,
    ])
    return (flagged_archive,)


@app.cell(hide_code=True)
def _(FORM_TERMS, alt, flagged_archive, media_form, mo):
    forms = (
        flagged_archive.loc[flagged_archive["year"] >= 2019]
        .assign(form=lambda frame: media_form(frame["title"]))
        .groupby(["source", "year", "form"], sort=True)
        .size()
        .rename("items")
        .reset_index()
    )
    forms["share"] = forms["items"] / forms.groupby(["source", "year"])["items"].transform("sum")
    form_order = [*FORM_TERMS, "unspecified"]
    form_chart = (
        alt.Chart(forms)
        .mark_bar()
        .encode(
            x=alt.X("year:O", title="Publication year", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("share:Q", title="Share of fact-checks", axis=alt.Axis(format="%"), stack="zero"),
            color=alt.Color("form:N", title="Form in title", sort=form_order),
            order=alt.Order("form_rank:Q"),
            column=alt.Column("source:N", title=None),
            tooltip=[
                alt.Tooltip("source:N", title="Archive"),
                alt.Tooltip("year:O", title="Year"),
                alt.Tooltip("form:N", title="Form"),
                alt.Tooltip("items:Q", title="Fact-checks", format=",d"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
            ],
        )
        .transform_calculate(form_rank=f"indexof({form_order}, datum.form)")
        .properties(width=220, height=240)
    )
    form_rows = "\n    ".join(
        f"| {form} | {', '.join(f'`{term}`'.replace('|', '\\|') for term in terms)} |"
        for form, terms in FORM_TERMS.items()
    )
    mo.vstack([
        mo.md(f"""
        ## Media form named in fact-check titles, per archive and year

        The form comes from title wording only; **unspecified** means the title
        names no form, not that the hoax was text. Coverage shares, not prevalence.

        | Form | Title terms |
        | --- | --- |
        {form_rows}
        """),
        form_chart,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    coding_guide = [
        ("ai_made", ["yes", "no", "unclear"],
         "**yes** if the fact-check says the content was generated or altered with AI, including voice clones "
         "and deepfakes. **no** if it says the content is real, recycled, edited without AI, or does not mention "
         "AI as its origin. **unclear** if the fact-check does not settle it."),
        ("form", ["video", "photo", "screenshot", "audio", "text", "other"],
         "The form of the hoax content the fact-check examines."),
        ("main_actor", None, "The person or institution the hoax is about."),
        ("notes", None, "Anything a second reviewer needs."),
    ]
    coding_values = {column: values for column, values, _ in coding_guide if values}
    coding_fields = [column for column, _, _ in coding_guide]
    guide_rows = "\n    ".join(
        f"| `{column}` | {' / '.join(f'`{value}`' for value in values) if values else 'free text'} | {rule} |"
        for column, values, rule in coding_guide
    )
    mo.md(f"""
    ## Coding guide: code what the fact-check says, not what the keyword found

    | Column | Codes | Rule |
    | --- | --- | --- |
    {guide_rows}

    Open `source_url` and read the fact-check. Type codes exactly as listed; the
    checks below reject anything else (case and surrounding spaces are ignored).
    """)
    return coding_fields, coding_values


@app.cell(hide_code=True)
def _(Random, coding_fields, flagged_archive, mo, pd, spreadsheet_csv):
    # Seed of the validation sample draw.
    SAMPLING_SEED = 20261202
    # Items drawn per stratum where the keyword flags AI.
    FLAGGED_PER_STRATUM = 15
    # Items drawn per stratum where the keyword does not flag AI.
    UNFLAGGED_PER_STRATUM = 20
    # Periods of the correction; years before 2019 are dropped (Komdigi 2018 has 13 items only).
    PERIODS = {"2019–2022": range(2019, 2023), "2023–2024": range(2023, 2025), "2025–2026": range(2025, 2027)}
    # Archives in draw order. AFP Periksa Fakta joined last, so drawing its strata last keeps the Komdigi and
    # TurnBackHoax draws the seed gave before it joined.
    DRAW_ORDER = ["Komdigi", "TurnBackHoax", "AFP Periksa Fakta"]
    unknown_sources = sorted(set(flagged_archive["source"]) - set(DRAW_ORDER))
    if unknown_sources:
        raise ValueError(f"Archives missing from DRAW_ORDER: {unknown_sources}")
    year_period = {year: period for period, years in PERIODS.items() for year in years}
    unknown_years = sorted(year for year in set(flagged_archive["year"]) if year >= 2019 and year not in year_period)
    if unknown_years:
        raise ValueError(f"Years outside the sampling periods: {unknown_years}")
    frame = flagged_archive.loc[flagged_archive["year"] >= 2019].assign(
        period=lambda rows: rows["year"].map(year_period)
    )
    sample_rng = Random(SAMPLING_SEED)
    sampled_strata = []
    for (_source, _period, _flagged), group in sorted(
        frame.groupby(["source", "period", "flagged"], sort=True), key=lambda item: DRAW_ORDER.index(item[0][0])
    ):
        ordered = group.sort_values("source_url", kind="stable")
        population = len(ordered)
        drawn = min(FLAGGED_PER_STRATUM if _flagged else UNFLAGGED_PER_STRATUM, population)
        selected = ordered.iloc[sorted(sample_rng.sample(range(population), drawn))]
        sampled_strata.append(selected.assign(
            published=selected["published_at"].dt.strftime("%Y-%m-%d"),
            stratum_items=population,
            stratum_sampled=drawn,
            sample_weight=population / drawn,
        ))
    validation_sample = pd.concat(sampled_strata, ignore_index=True)[[
        "source", "period", "flagged", "published", "title", "claim_text", "text", "source_url",
        "stratum_items", "stratum_sampled", "sample_weight",
    ]]
    validation_sample.insert(0, "sample_id", range(1, len(validation_sample) + 1))
    validation_sample[coding_fields] = ""
    period_items = frame.groupby(["source", "period"]).size().rename("period_items")
    stratum_table = (
        validation_sample[["source", "period", "flagged", "stratum_items", "stratum_sampled"]].drop_duplicates()
        .reset_index(drop=True)
    )
    stratum_rows = "\n        ".join(
        f"| {row.source} | {row.period} | {'yes' if row.flagged else 'no'} | {row.stratum_items:,} | "
        f"{row.stratum_sampled:,} |"
        for row in stratum_table.itertuples()
    )
    mo.vstack([
        mo.md(f"""
        ## The validation sample holds {len(validation_sample):,} fact-checks across {len(stratum_table)} strata

        Strata are archive × period × keyword flag. Within each stratum we sorted
        by `source_url`, then drew without replacement with seed `{SAMPLING_SEED}`,
        stratum by stratum in archive order {', '.join(DRAW_ORDER)}, then period
        and flag: up to {FLAGGED_PER_STRATUM} flagged and {UNFLAGGED_PER_STRATUM}
        unflagged items, all of them when a stratum is smaller. `sample_weight`
        is stratum items / sampled items.

        | Archive | Period | AI keyword | Items | Sampled |
        | --- | --- | --- | ---: | ---: |
        {stratum_rows}
        """),
        mo.download(lambda: spreadsheet_csv(validation_sample), filename="fact-check-ai-validation-sample.csv",
                    label="Download private validation sample"),
    ])
    return period_items, validation_sample


@app.cell(hide_code=True)
def _(mo, spreadsheet_csv, validation_sample):
    # Seed of the second-reviewer overlap draw.
    OVERLAP_SEED = 20261203
    # Share of the validation sample both reviewers code.
    OVERLAP_SHARE = 0.2
    # Cohen's kappa each compared column must reach.
    KAPPA_TARGET = 0.7
    overlap_sample = (
        validation_sample.sample(frac=OVERLAP_SHARE, random_state=OVERLAP_SEED)
        .sort_values("sample_id", kind="stable", ignore_index=True)
    )
    mo.vstack([
        mo.md(f"""
        ## Two reviewers code the same {len(overlap_sample):,} fact-checks before anyone codes the rest

        We drew {OVERLAP_SHARE:.0%} of the validation sample with seed
        `{OVERLAP_SEED}`. Each reviewer codes their own copy without discussing
        it. Cohen's kappa compares `ai_made` and `form`. Code the rest when no
        column falls below κ = {KAPPA_TARGET}; a column where both reviewers used
        one shared code has no κ and does not block.
        """),
        mo.download(lambda: spreadsheet_csv(overlap_sample), filename="fact-check-ai-overlap.csv",
                    label="Download the overlap batch"),
    ])
    return KAPPA_TARGET, overlap_sample


@app.cell(hide_code=True)
def _(BytesIO, coding_values, mo, pd):
    def read_codes(upload, sheet, sheet_name):
        """Normalized codes of an uploaded copy of `sheet`, indexed by sample_id; stops the cell on any invalid row."""
        name = upload.name()
        rows = pd.read_csv(BytesIO(upload.contents()), dtype=str, keep_default_na=False)
        missing = sorted({"sample_id", "source_url", *coding_values} - set(rows.columns))
        mo.stop(bool(missing), mo.md(f"`{name}` is missing columns: {', '.join(missing)}"))
        mo.stop(
            rows["sample_id"].duplicated().any() or set(rows["sample_id"]) != set(sheet["sample_id"].astype(str)),
            mo.md(f"`{name}` does not contain exactly the sample IDs of the {sheet_name}."),
        )
        compared = sheet[["sample_id", "source_url"]].astype(str).merge(
            rows[["sample_id", "source_url"]], on="sample_id", suffixes=("", "_uploaded")
        )
        changed = compared.loc[compared["source_url"].ne(compared["source_url_uploaded"]), "sample_id"]
        mo.stop(not changed.empty, mo.md(f"`{name}` changes the `source_url` of sample IDs: {', '.join(changed)}"))
        codes = rows.set_index("sample_id")[list(coding_values)].apply(lambda column: column.str.strip().str.casefold())
        invalid = [
            f"- sample {sample_id}, `{column}`: `{code or '(blank)'}`"
            for column, values in coding_values.items()
            for sample_id, code in codes.loc[~codes[column].isin(values), column].items()
        ]
        mo.stop(bool(invalid), mo.md(f"`{name}` has codes outside the coding guide:\n\n" + "\n".join(invalid)))
        codes.index = codes.index.astype(int)
        return codes.sort_index()

    return (read_codes,)


@app.cell(hide_code=True)
def _(mo):
    overlap_a = mo.ui.file(filetypes=[".csv"], label="Reviewer A's coded overlap batch")
    overlap_b = mo.ui.file(filetypes=[".csv"], label="Reviewer B's coded overlap batch")
    mo.vstack([overlap_a, overlap_b])
    return overlap_a, overlap_b


@app.cell(hide_code=True)
def _(KAPPA_TARGET, cohen_kappa, mo, overlap_a, overlap_b, overlap_sample, pd, read_codes):
    mo.stop(
        not (overlap_a.value and overlap_b.value),
        mo.md("Upload both reviewers' coded overlap batches to compute agreement."),
    )
    codes_a = read_codes(overlap_a, overlap_sample, "overlap batch")
    codes_b = read_codes(overlap_b, overlap_sample, "overlap batch")

    def column_agreement(a, b):
        observed = a.eq(b).mean()
        kappa = cohen_kappa(a, b)
        if kappa is None:
            return observed, None, "one shared code: does not block"
        return observed, kappa, "meets target" if kappa >= KAPPA_TARGET else "below target"

    agreement = {column: column_agreement(codes_a[column], codes_b[column]) for column in ["ai_made", "form"]}
    below = sum(status == "below target" for *_, status in agreement.values())
    agreement_table = "\n        ".join(
        f"| `{column}` | {len(codes_a):,} | {observed:.0%} | {'n/a' if kappa is None else f'{kappa:.2f}'} | {status} |"
        for column, (observed, kappa, status) in agreement.items()
    )
    disagreements = pd.concat([
        pd.DataFrame({"sample_id": codes_a.index, "column": column,
                      "reviewer_a": codes_a[column].to_numpy(), "reviewer_b": codes_b[column].to_numpy()})
        .loc[codes_a[column].ne(codes_b[column]).to_numpy()]
        for column in agreement
    ]).merge(overlap_sample[["sample_id", "source", "title", "source_url"]], on="sample_id").sort_values(
        ["sample_id", "column"], kind="stable", ignore_index=True
    )
    headline = (
        f"No coding column falls below κ = {KAPPA_TARGET} on the overlap batch" if below == 0
        else f"{below} of {len(agreement)} coding columns fall below κ = {KAPPA_TARGET} on the overlap batch"
    )
    mo.vstack([
        mo.md(f"""
        ## {headline}

        | Column | Items compared | Raw agreement | Cohen's κ | Status |
        | --- | ---: | ---: | ---: | --- |
        {agreement_table}

        {len(disagreements):,} coded cells disagree. Resolve each one, and revise
        the rule of any column below the target before coding the rest.
        """),
        mo.ui.table(disagreements, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    coded_file = mo.ui.file(filetypes=[".csv"], label="Fully coded validation sample")
    coded_file
    return (coded_file,)


@app.cell(hide_code=True)
def _(coded_file, mo, pd, period_items, read_codes, validation_sample):
    mo.stop(not coded_file.value, mo.md("Upload the fully coded validation sample to correct the keyword shares."))
    coded = validation_sample[["sample_id", "source", "period", "flagged", "stratum_items"]].merge(
        read_codes(coded_file, validation_sample, "validation sample")[["ai_made"]],
        left_on="sample_id", right_index=True, validate="one_to_one",
    )

    def wilson(yes, n):
        """Wilson 95% interval of yes / n as a 'low–high' string; 'n/a' when n is 0."""
        if n == 0:
            return "n/a"
        z = 1.96
        centre = (yes + z**2 / 2) / (n + z**2)
        half = z * ((yes * (n - yes) / n + z**2 / 4) ** 0.5) / (n + z**2)
        return f"{centre - half:.0%}–{centre + half:.0%}"

    strata_codes = (
        coded.groupby(["source", "period", "flagged"], sort=True)
        .agg(
            stratum_items=("stratum_items", "first"),
            sampled=("ai_made", "size"),
            yes=("ai_made", lambda codes: codes.eq("yes").sum()),
            no=("ai_made", lambda codes: codes.eq("no").sum()),
            unclear=("ai_made", lambda codes: codes.eq("unclear").sum()),
        )
        .reset_index()
    )
    strata_codes["coded"] = strata_codes["yes"] + strata_codes["no"]
    strata_codes["yes_share"] = strata_codes["yes"] / strata_codes["coded"].where(strata_codes["coded"] > 0)
    strata_codes["interval"] = [wilson(y, n) for y, n in zip(strata_codes["yes"], strata_codes["coded"], strict=True)]
    coded_rows = "\n        ".join(
        f"| {row.source} | {row.period} | {'yes' if row.flagged else 'no'} | {row.sampled} | {row.unclear} | "
        f"{'n/a' if pd.isna(row.yes_share) else f'{row.yes_share:.0%}'} | {row.interval} | "
        f"{'precision' if row.flagged else 'miss rate'} |"
        for row in strata_codes.itertuples()
    )
    by_flag = strata_codes.pivot(index=["source", "period"], columns="flagged", values=["stratum_items", "yes_share"])
    flagged_items = by_flag[("stratum_items", True)].reindex(period_items.index).fillna(0)
    unflagged_items = by_flag[("stratum_items", False)].reindex(period_items.index).fillna(0)
    flagged_yes = by_flag[("yes_share", True)].reindex(period_items.index)
    unflagged_yes = by_flag[("yes_share", False)].reindex(period_items.index)
    corrected = pd.DataFrame({
        "keyword_share": flagged_items / period_items,
        "corrected_share": (
            flagged_items * flagged_yes.where(flagged_items > 0, 0)
            + unflagged_items * unflagged_yes.where(unflagged_items > 0, 0)
        ) / period_items,
    })
    corrected_rows = "\n        ".join(
        f"| {source} | {period} | {items:,} | {keyword:.1%} | "
        f"{'n/a' if pd.isna(share) else f'{share:.1%}'} |"
        for (source, period), items, keyword, share in zip(
            corrected.index, period_items, corrected["keyword_share"], corrected["corrected_share"], strict=True
        )
    )
    mo.md(f"""
    ## Corrected AI shares of fact-checks, per archive and period

    `yes` share is yes / (yes + no) among sampled items; **unclear** codes are
    left out of both and counted separately. In flagged strata the share is the
    keyword's precision; in unflagged strata it is the miss rate (AI items the
    keyword did not catch). With only 15–20 items per stratum the Wilson 95%
    intervals are wide, so read the corrected shares as rough.

    | Archive | Period | AI keyword | Sampled | Unclear | `yes` share | Wilson 95% | Measures |
    | --- | --- | --- | ---: | ---: | ---: | --- | --- |
    {coded_rows}

    Corrected share = (flagged items × flagged `yes` share + unflagged items ×
    unflagged `yes` share) / all items in that archive and period. It is
    computed **per period, not per year**: the sample is too small to correct
    single years. A stratum with no item coded yes or no makes the share n/a.
    These remain shares of fact-checker coverage, not of hoaxes in circulation.

    | Archive | Period | Fact-checks | Keyword share | Corrected share |
    | --- | --- | ---: | ---: | ---: |
    {corrected_rows}
    """)
    return


if __name__ == "__main__":
    app.run()
