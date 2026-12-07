import marimo

__generated_with = "0.26.0"
app = marimo.App(width="medium")


@app.cell(hide_code=True)
def _():
    from collections import Counter
    from io import BytesIO
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd
    from sklearn.decomposition import NMF
    from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
    from wordcloud import WordCloud

    repo = Path(__file__).resolve().parent.parent
    # Komdigi and TurnBackHoax as scraped for the full-export run; the Google Fact Check Tools snapshot of
    # 22 Aug 2026 from the sibling project. These are the inputs of the yearly fact-check chart in the 8 Dec deck.
    ARCHIVES = repo / "data" / "full_export" / "layer2_label" / "track1_hoax"
    GOOGLE_SNAPSHOT = repo.parent / "google-fact-check-tool-api" / "data" / "google_fact_check_tool_id.parquet"
    STOPWORDS_ID = repo / "data" / "raw" / "lexicon" / "stopwords-id.txt"
    YEARS = range(2019, 2027)
    PLATFORMS = ["Komdigi", "TurnBackHoax", "Google Fact Check"]
    return (
        ARCHIVES, BytesIO, Counter, CountVectorizer, GOOGLE_SNAPSHOT, NMF, PLATFORMS, STOPWORDS_ID, TfidfVectorizer,
        WordCloud, YEARS, alt, mo, np, pd,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    # What each fact-check archive covered, year by year, and why Komdigi's output fell

    Three archives: Komdigi (Kominfo's hoax reports), TurnBackHoax (Mafindo) and the
    Google Fact Check Tools snapshot (claim reviews from AFP, Tempo, Suara, Tirto,
    TurnBackHoax and others that Google indexes for the project's 112 queries).
    **The archives show what fact-checkers chose to cover, not how common hoaxes were.**
    A topic's share is a share of fact-checks; a falling count can mean less checking
    as easily as fewer hoaxes.

    Topics come from the claim text only (the one short field all three archives
    share), so the archives are compared on the same kind of text.
    """)
    return


@app.cell(hide_code=True)
def _(ARCHIVES, GOOGLE_SNAPSHOT, PLATFORMS, YEARS, pd):
    komdigi = pd.read_parquet(ARCHIVES / "komdigi.parquet")
    turnbackhoax = pd.read_parquet(ARCHIVES / "turnbackhoax.parquet")
    # Google lists one row per (review, claim); a review URL can repeat across queries.
    google = pd.read_parquet(GOOGLE_SNAPSHOT).drop_duplicates(["review_url", "claim_text"])
    google_date = pd.to_datetime(google["claim_date"], errors="coerce", utc=True).dt.tz_convert("Asia/Jakarta")
    corpus = pd.concat(
        [
            pd.DataFrame({"platform": "Komdigi", "published_at": komdigi["published_at"], "text": komdigi["claim_text"]}),
            pd.DataFrame(
                {"platform": "TurnBackHoax", "published_at": turnbackhoax["published_at"], "text": turnbackhoax["claim_text"]}
            ),
            pd.DataFrame(
                {"platform": "Google Fact Check", "published_at": google_date, "text": google["claim_text"],
                 "publisher": google["publisher_site"]}
            ),
        ],
        ignore_index=True,
    ).dropna(subset=["published_at"])
    corpus["year"] = corpus["published_at"].dt.year
    corpus = corpus.loc[corpus["year"].isin(YEARS)].reset_index(drop=True)
    counts = corpus.pivot_table(index="year", columns="platform", values="text", aggfunc="size")[PLATFORMS]
    return corpus, counts, komdigi


@app.cell(hide_code=True)
def _(PLATFORMS, corpus, counts, mo, pd):
    google_publishers = pd.crosstab(
        corpus.loc[corpus["platform"].eq("Google Fact Check"), "publisher"],
        corpus.loc[corpus["platform"].eq("Google Fact Check"), "year"],
    )
    tbh_in_google = google_publishers.loc[google_publishers.index.str.contains("turnbackhoax")].sum() / google_publishers.sum()
    count_rows = "\n    ".join(
        f"| {year} | " + " | ".join(f"{counts.loc[year, platform]:,}" for platform in PLATFORMS) + " |"
        for year in counts.index
    )
    mo.vstack([
        mo.md(f"""
        ## Komdigi recorded {counts.loc[2019, 'Komdigi']:,} fact-checks in 2019 and {counts.loc[2022, 'Komdigi']:,} in 2022, then held near that level

        | Year | {' | '.join(PLATFORMS)} |
        | --- | ---: | ---: | ---: |
        {count_rows}

        Years are Jakarta time, so a few counts differ by up to 4 from the deck chart,
        which bins by UTC year. Google counts only reviews with a parseable claim date.
        Google is not independent of TurnBackHoax: turnbackhoax.id supplies
        {tbh_in_google.loc[2019]:.0%} of Google's 2019 records and {tbh_in_google.loc[2026]:.0%}
        of its 2026 records (publishers per year below).
        """),
        google_publishers.rename(columns=str),
    ])
    return


@app.cell(hide_code=True)
def _(STOPWORDS_ID):
    # Fact-check boilerplate (verdict labels, "viral video", "account") names how a claim spread, not what it was
    # about; English function words come from AFP and Google records written in English.
    BOILERPLATE = {
        "hoaks", "hoax", "salah", "disinformasi", "misinformasi", "cek", "fakta", "benarkah", "beredar", "video",
        "foto", "klaim", "viral", "unggahan", "akun", "pesan", "berita", "informasi", "tidak", "benar", "keliru",
        "menyesatkan", "sebut", "disebut", "diklaim", "gambar", "postingan", "media", "sosial", "konten",
        "the", "and", "of", "to", "in", "for", "is", "on", "with",
    }
    STOPWORDS = sorted(set(STOPWORDS_ID.read_text().split()) | BOILERPLATE)
    # Lowercase words of 3+ characters that start with a letter.
    TOKEN = r"(?u)\b[a-z][a-z0-9]{2,}\b"

    def clean(text):
        """Lowercase; drop bracketed verdict labels such as "[HOAKS]" and URLs."""
        return text.str.lower().str.replace(r"\[[^\]]*\]|https?://\S+", " ", regex=True)

    return STOPWORDS, TOKEN, clean


@app.cell(hide_code=True)
def _(NMF, STOPWORDS, TOKEN, TfidfVectorizer, clean, corpus, np, pd):
    # Number of topics: 12 separates COVID, impersonation, scam links and each political figure; fewer merges them.
    TOPICS = 12
    # Readable name per topic, keyed by the topic's top word. A refit whose top word is not here fails loudly
    # instead of mislabelling a topic.
    THEMES = {
        "lowongan": "Fake job vacancies",
        "whatsapp": "Officials impersonated on WhatsApp",
        "facebook": "Officials impersonated on Facebook",
        "tautan": "Fake registration and recruitment links",
        "bantuan": "Cash aid and giveaways",
        "covid": "COVID-19 vaccines and pandemic",
        "corona": "Coronavirus outbreak",
        "jokowi": "Jokowi (diploma, PKI, term)",
        "anies": "Anies, Ganjar and Jakarta",
        "prabowo": "Prabowo-Gibran and government",
        "meninggal": "Deaths, accidents and celebrities",
        "indonesia": "Mixed: foreign affairs, banks, sport",
    }
    vectorizer = TfidfVectorizer(
        token_pattern=TOKEN, stop_words=STOPWORDS, min_df=10, max_df=0.3, sublinear_tf=True
    )
    tfidf = vectorizer.fit_transform(clean(corpus["text"]))
    nmf = NMF(TOPICS, init="nndsvd", random_state=0, max_iter=500)
    weights = nmf.fit_transform(tfidf)
    vocabulary = np.array(vectorizer.get_feature_names_out())
    top_words = [vocabulary[component.argsort()[::-1][:10]] for component in nmf.components_]
    theme_names = np.array([THEMES[words[0]] for words in top_words])
    # A claim joins its highest-weight topic; claims with no vocabulary word have zero weight everywhere.
    topics = corpus.assign(
        theme=np.where(weights.max(axis=1) > 0, theme_names[weights.argmax(axis=1)], "No topic words")
    )
    topic_words = pd.DataFrame(
        {"Topic": theme_names, "Top words": [", ".join(words) for words in top_words]}
    ).sort_values("Topic")
    return topic_words, topics


@app.cell(hide_code=True)
def _(mo, topic_words, topics):
    mo.vstack([
        mo.md(f"""
        ## Twelve topics cover {topics['theme'].ne('No topic words').mean():.1%} of the claims

        TF-IDF of the claim text, then non-negative matrix factorisation (NMF,
        12 topics, fixed seed), fitted on all three archives together so a topic
        means the same thing in each. Each claim joins its strongest topic. The
        names are ours, read off the top words; "Mixed" is a residual topic of
        claims about foreign countries, banks and football that share no single
        story. Topics are keyword clusters for exploration, not coded categories.
        """),
        mo.ui.table(topic_words, selection=None, show_column_summaries=False),
    ])
    return


@app.cell(hide_code=True)
def _(PLATFORMS, alt, mo, topics):
    shares = (
        topics.groupby(["platform", "year", "theme"]).size().rename("items").reset_index()
        .assign(share=lambda frame: frame["items"] / frame.groupby(["platform", "year"])["items"].transform("sum"))
    )

    def peak(platform, theme):
        rows = shares.loc[shares["platform"].eq(platform) & shares["theme"].eq(theme)]
        top = rows.loc[rows["share"].idxmax()]
        return f"{top.share:.0%} ({top.year})"

    def share(platform, theme, year):
        rows = shares.loc[shares["platform"].eq(platform) & shares["theme"].eq(theme) & shares["year"].eq(year)]
        return f"{rows['share'].iloc[0]:.0%}"

    heatmap = (
        alt.Chart(shares)
        .mark_rect()
        .encode(
            x=alt.X("year:O", title=None, axis=alt.Axis(labelAngle=0)),
            y=alt.Y("theme:N", title=None),
            color=alt.Color("share:Q", title="Share of the archive's year", scale=alt.Scale(scheme="blues"),
                            legend=alt.Legend(format="%")),
            tooltip=[
                alt.Tooltip("platform:N", title="Archive"),
                alt.Tooltip("year:O", title="Year"),
                alt.Tooltip("theme:N", title="Topic"),
                alt.Tooltip("items:Q", title="Fact-checks", format=",d"),
                alt.Tooltip("share:Q", title="Share", format=".1%"),
            ],
        )
        .properties(width=260, height=320)
        .facet(column=alt.Column("platform:N", title=None, sort=PLATFORMS))
    )
    mo.vstack([
        mo.md(f"""
        ## All three archives moved together: COVID in 2020-21, elections in 2019 and 2023-24, scam links from 2025

        Share of each archive's fact-checks per year in each topic (hover for counts).

        - **COVID** (both COVID topics) dominated 2020-2021 everywhere; the vaccine
          topic peaked at Komdigi {peak('Komdigi', 'COVID-19 vaccines and pandemic')},
          TurnBackHoax {peak('TurnBackHoax', 'COVID-19 vaccines and pandemic')} and
          Google {peak('Google Fact Check', 'COVID-19 vaccines and pandemic')}.
        - **Elections**: Prabowo claims are high in the 2019 election year, near zero
          in 2020-2022 and climb again from 2023 as he runs and then governs (Komdigi
          {share('Komdigi', 'Prabowo-Gibran and government', 2019)} in 2019,
          {share('Komdigi', 'Prabowo-Gibran and government', 2022)} in 2022,
          {share('Komdigi', 'Prabowo-Gibran and government', 2026)} in 2026);
          Anies and Ganjar peak in 2023 (Google {share('Google Fact Check', 'Anies, Ganjar and Jakarta', 2023)},
          TurnBackHoax {share('TurnBackHoax', 'Anies, Ganjar and Jakarta', 2023)}).
        - **Scams** rose from 2024: fake registration links reached
          {share('Komdigi', 'Fake registration and recruitment links', 2025)} of Komdigi in 2025 and
          {share('TurnBackHoax', 'Fake registration and recruitment links', 2026)} of TurnBackHoax in 2026.
        - **Komdigi's own beat** is impersonated local officials on WhatsApp:
          {peak('Komdigi', 'Officials impersonated on WhatsApp')}, against at most
          {peak('TurnBackHoax', 'Officials impersonated on WhatsApp')} for TurnBackHoax.
        """),
        heatmap,
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Why Komdigi's count fell: the evidence below points to a smaller output, not fewer hoaxes

    Komdigi's archive has no record of staffing or editorial policy, so the cells
    below test what the archive itself can show: when the drop happened, how many
    items Komdigi published per day, which topics lost items, whether the rest of
    the website shrank too, and how the reports were labelled and sourced.
    """)
    return


@app.cell(hide_code=True)
def _(alt, komdigi, mo):
    komdigi_dated = komdigi.loc[komdigi["published_at"].dt.year.between(2019, 2026)]
    quarterly = (
        komdigi_dated.set_index("published_at").resample("QE").size().rename("items").reset_index()
        .assign(quarter=lambda frame: frame["published_at"].dt.tz_localize(None).dt.to_period("Q").astype(str))[
            ["quarter", "items"]
        ]
    )
    daily = (
        komdigi_dated.groupby(komdigi_dated["published_at"].dt.normalize()).size().rename("items").reset_index()
        .assign(year=lambda frame: frame["published_at"].dt.year)[["year", "items"]]
    )
    per_day = daily.groupby("year")["items"].agg(["median", "max", "std"])
    quarter_chart = (
        alt.Chart(quarterly)
        .mark_bar()
        .encode(
            x=alt.X("quarter:O", title="Quarter (2026 Q4 to date)", axis=alt.Axis(labelAngle=-60)),
            y=alt.Y("items:Q", title="Komdigi fact-checks"),
            tooltip=[alt.Tooltip("quarter:O", title="Quarter"), alt.Tooltip("items:Q", title="Fact-checks", format=",d")],
        )
        .properties(width=560, height=200)
    )
    day_chart = (
        alt.Chart(daily)
        .mark_boxplot(extent="min-max")
        .encode(
            x=alt.X("year:O", title="Year", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("items:Q", title="Fact-checks per publishing day"),
        )
        .properties(width=560, height=200)
    )
    mo.vstack([
        mo.md(f"""
        ### The drop came in two steps, late 2020 and 2021, and since 2022 Komdigi publishes a steady {per_day.loc[2022, 'median']:.0f} items a day

        Quarterly output fell from about 900 in 2019-2020 to about 400 from 2021 on.
        Per publishing day, the median fell from {per_day.loc[2019, 'median']:.0f}
        in 2019 (busiest day {per_day.loc[2019, 'max']:.0f}) to {per_day.loc[2022, 'median']:.0f}
        from 2022, and the day-to-day spread shrank (standard deviation
        {per_day.loc[2019, 'std']:.1f} in 2019, {per_day.loc[2025, 'std']:.1f} in 2025;
        busiest 2025 day {per_day.loc[2025, 'max']:.0f}). A daily rhythm this flat
        barely moves with news peaks, such as the 2024 election or the August 2025
        protests: it looks like a production quota, not a measure of how many hoaxes
        circulated.
        """),
        quarter_chart,
        day_chart,
    ])
    return (komdigi_dated,)


@app.cell(hide_code=True)
def _(mo, topics):
    komdigi_topics = (
        topics.loc[topics["platform"].eq("Komdigi")].pivot_table(index="theme", columns="year", values="text",
                                                                  aggfunc="size", fill_value=0)
    )
    change = (komdigi_topics[2022] - komdigi_topics[2019]).sort_values()
    lost = -change.loc[change < 0].sum()
    whatsapp_gain = change.loc["Officials impersonated on WhatsApp"]
    top_losses = change.head(4)
    mo.vstack([
        mo.md(f"""
        ### Almost every topic shrank between 2019 and 2022; only impersonation grew (+{whatsapp_gain:,})

        Shrinking topics lost {lost:,} items in total. The largest losses:
        {'; '.join(f'{theme} {value:,}' for theme, value in top_losses.items())}.
        No single topic explains the drop: election claims (2019) and coronavirus
        claims (2020) faded as expected, but the mixed, deaths and Jokowi topics,
        which have no reason to shrink, fell by similar proportions. Komdigi cut its
        whole output and kept checking impersonation, which it alone covers heavily.
        Komdigi fact-checks per topic and year:
        """),
        komdigi_topics.rename(columns=str),
    ])
    return


@app.cell(hide_code=True)
def _(komdigi_dated, mo, pd):
    # komdigi_id is the number in the article URL. It rises with publication date across the whole website
    # (rank correlation below), so the yearly span of ids approximates how many articles the site published.
    # Using the 1st-99th percentile avoids old articles re-dated into a later year (2024 holds ids as low as 8).
    ids = komdigi_dated.assign(year=komdigi_dated["published_at"].dt.year)
    id_rank_correlation = ids["komdigi_id"].rank().corr(ids["published_at"].rank())
    upper_id = ids.groupby("year")["komdigi_id"].quantile(0.99)
    site = pd.DataFrame({
        "site articles (id growth)": upper_id.diff(),
        "hoax reports": ids.groupby("year").size(),
    }).dropna()
    site["hoax share of site output"] = site["hoax reports"] / site["site articles (id growth)"]
    mo.vstack([
        mo.md(f"""
        ### The website kept publishing about 7,000 articles a year through 2023 while hoax reports halved

        [INFERENCE] Article ids rise with publication date (rank correlation
        {id_rank_correlation:.2f}), so the yearly growth of the 99th-percentile id
        approximates the website's total output. Output held at
        {site.loc[2021, 'site articles (id growth)']:,.0f} articles in 2021 while hoax
        reports fell to {site.loc[2021, 'hoax reports']:,}; the hoax desk's share of the
        site fell from {site.loc[2020, 'hoax share of site output']:.0%} in 2020 to
        {site.loc[2022, 'hoax share of site output']:.0%} in 2022. The cut was specific
        to hoax reporting. From 2024 the whole site publishes less (Kominfo became
        Komdigi in October 2024), yet hoax reports stayed near 1,500-1,900, so the
        hoax share rose again. The id reading assumes one shared id counter for all
        site articles; it is not documented by Komdigi.
        """),
        site,
    ])
    return


@app.cell(hide_code=True)
def _(komdigi_dated, mo, pd):
    year = komdigi_dated["published_at"].dt.year
    label = komdigi_dated["title"].str.extract(r"^\[(\w+)\]")[0].str.upper()
    labels = pd.crosstab(year, label.where(label.isin(["HOAKS", "DISINFORMASI"]), "other or none"))
    # A report relays another fact-checker when its body names that fact-checker's site.
    relays = komdigi_dated["content"].str.contains(r"turnbackhoax|cekfakta|periksafakta|afp\.com", case=False)
    relay_share = relays.groupby(year).mean()
    mo.vstack([
        mo.md(f"""
        ### Komdigi increasingly relays other fact-checkers: {relay_share.loc[2019]:.0%} of reports cite one in 2019, {relay_share.loc[2026]:.0%} in 2026

        Share of Komdigi report bodies that name TurnBackHoax, a CekFakta outlet or
        AFP: {', '.join(f'{y} {s:.0%}' for y, s in relay_share.items())}. Fewer
        reports, and more of them second-hand, fit a desk with less capacity for
        original checking. Labels changed too: Komdigi split items into HOAKS and
        DISINFORMASI until 2023 and has used HOAKS only since 2024, a relabelling
        that does not change counts.
        """),
        labels,
    ])
    return


@app.cell(hide_code=True)
def _():
    # Komdigi's own hoax counts ("temuan isu hoaks"), per month of identification.
    # Jan 2019-Oct 2021: Satu Data Komdigi, "Temuan Isu Hoaks Tahun 2018-2021"
    # (https://data.komdigi.go.id/opendata/dataset/temuan-isu-hoaks-tahun-2018-2021).
    # 2024: Komdigi press release of 8 Jan 2025, as quoted by Antara
    # (https://www.antaranews.com/berita/4570934/kemkomdigi-identifikasi-1923-konten-hoaks-sepanjang-2024).
    OFFICIAL_MONTHLY = {
        "2019-01": 175, "2019-02": 353, "2019-03": 453, "2019-04": 501, "2019-05": 402, "2019-06": 330,
        "2019-07": 340, "2019-08": 271, "2019-09": 280, "2019-10": 295, "2019-11": 260, "2019-12": 286,
        "2020-01": 310, "2020-02": 290, "2020-03": 359, "2020-04": 302, "2020-05": 274, "2020-06": 302,
        "2020-07": 327, "2020-08": 279, "2020-09": 319, "2020-10": 285, "2020-11": 193, "2020-12": 193,
        "2021-01": 205, "2021-02": 161, "2021-03": 141, "2021-04": 142, "2021-05": 157, "2021-06": 128,
        "2021-07": 167, "2021-08": 154, "2021-09": 147, "2021-10": 126,
        "2024-01": 143, "2024-02": 131, "2024-03": 162, "2024-04": 143, "2024-05": 164, "2024-06": 153,
        "2024-07": 170, "2024-08": 162, "2024-09": 173, "2024-10": 215, "2024-11": 166, "2024-12": 141,
    }
    # Yearly totals from Kominfo's press release of 2 Jan 2024, as quoted by InfoPublik
    # (https://infopublik.id/kategori/nasional-sosial-budaya/813291/kominfo-tangani-1-615-isu-hoaks-selama-2023),
    # and the 2024 release above.
    OFFICIAL_YEARLY = {2022: 1528, 2023: 1615, 2024: 1923}
    # Items per day in the table of contents of Kominfo's monthly "Laporan Isu Hoaks" PDFs (PPID Komdigi),
    # counted from their numbered lists: day of month -> issues listed for that day.
    # Oct 2020: https://eppid.komdigi.go.id/attachments/2599c3e36332062e9ad62cb9e9b8256333a15b271e1313feb422a0bfdd1283f2/2_31__Oktober_2020_-_Isu_Hoaks_Bulanan_compressed.pdf
    # Nov 2020: https://eppid.komdigi.go.id/attachments/8f7470e3e2daaae0bb0df60728017e4789c21942f96953dc2410a2be64da5167/2_31__November_2020_-_Isu_Hoaks_Bulanan_compressed.pdf
    # Jan 2021: https://eppid.komdigi.go.id/attachments/6099f7428c80c4e156aa3f53897c7522a9040272e0b02c3c2e5c51c19f93e7db/2_31_Januari_2021_-_Isu_Hoaks_Bulanan.pdf
    REPORT_DAYS = {
        "2020-10": [9, 15, 13, 6, 9, 9, 15, 18, 10, 12, 10, 6, 7, 10, 8, 12, 7, 3, 7, 7, 9, 9, 8, 6, 4, 7, 6, 5, 8, 5, 5],
        "2020-11": [4, 6, 7, 7, 8, 9, 7, 7, 8, 6, 10, 7, 6, 8, 5, 4, 5, 5, 6, 8, 6, 5, 8, 7, 8, 8, 7, 5, 1, 5],
        "2021-01": [5, 4, 7, 8, 8, 9, 3, 5, 5, 3, 10, 9, 8, 7, 7, 8, 6, 10, 9, 7, 4, 8, 9, 7, 4, 7, 6, 5, 5, 8, 4],
    }
    # First day of October 2020 at the lower daily level in the October report.
    STEP_DAY = 17
    # Satu Data monthly counts before the archive starts (same source as OFFICIAL_MONTHLY); the series begins in
    # August 2018, when Kominfo started its periodic hoax reports.
    OFFICIAL_2018 = {"2018-08": 25, "2018-09": 26, "2018-10": 53, "2018-11": 63, "2018-12": 75}
    # Issues per day in the October 2020 report whose title names the Omnibus Law or its protests: titles matching
    # omnibus|cipta ?kerja|ciptaker|demo|unjuk rasa|pendemo|demonstra|aksi massa|buruh|pesangon|cuti|penjarahan|phk
    # (case-insensitive). The rest of REPORT_DAYS["2020-10"] is every other topic.
    OCTOBER_OMNIBUS = [0, 0, 0, 0, 0, 0, 4, 13, 8, 7, 3, 1, 2, 5, 1, 3, 3, 1, 2, 2, 3, 2, 1, 1, 0, 0, 1, 1, 3, 0, 0]
    # Events on the timeline: (date, label). The 14 Oct 2020 interview: Suara, 15 Oct 2020
    # (https://www.suara.com/news/2020/10/15/161912/menkominfo-kalau-versi-pemerintah-sudah-bilang-hoaks-ya-hoaks).
    EVENTS = [
        ("2019-04-17", "Presidential election"),
        ("2020-03-02", "First COVID-19 cases"),
        ("2020-10-05", "DPR passes UU Cipta Kerja"),
        ("2020-10-08", "Protests across cities"),
        ("2020-10-14", "Minister: 'if the government says hoax, it is a hoax'"),
        ("2020-10-17", "Lower daily level starts"),
    ]
    return EVENTS, OCTOBER_OMNIBUS, OFFICIAL_2018, OFFICIAL_MONTHLY, OFFICIAL_YEARLY, REPORT_DAYS, STEP_DAY


@app.cell(hide_code=True)
def _(OFFICIAL_MONTHLY, OFFICIAL_YEARLY, alt, komdigi_dated, mo, pd):
    month = komdigi_dated["published_at"].dt.strftime("%Y-%m")
    archive_monthly = month.value_counts()
    monthly = pd.DataFrame({
        "month": list(OFFICIAL_MONTHLY),
        "Komdigi official count": list(OFFICIAL_MONTHLY.values()),
        "Our archive": [int(archive_monthly.get(key, 0)) for key in OFFICIAL_MONTHLY],
    })
    monthly_long = monthly.melt("month", var_name="series", value_name="items").assign(
        date=lambda frame: pd.to_datetime(frame["month"]),
        # The official series has no monthly figures for 2022-2023; segments keep the line from bridging the gap.
        segment=lambda frame: frame["month"].str[:4].ge("2024").map({False: "2019-2021", True: "2024"}),
    )
    official_chart = (
        alt.Chart(monthly_long)
        .mark_line(point=True)
        .encode(
            x=alt.X("date:T", title="Month", axis=alt.Axis(format="%Y-%m")),
            y=alt.Y("items:Q", title="Hoax reports per month"),
            color=alt.Color("series:N", title=None),
            detail="segment:N",
            tooltip=[alt.Tooltip("month:N", title="Month"), alt.Tooltip("series:N", title="Series"),
                     alt.Tooltip("items:Q", title="Reports", format=",d")],
        )
        .properties(width=560, height=220)
    )
    archive_yearly = komdigi_dated["published_at"].dt.year.value_counts()
    yearly = pd.DataFrame({
        "Komdigi official count": OFFICIAL_YEARLY,
        "Our archive": {year: int(archive_yearly[year]) for year in OFFICIAL_YEARLY},
    })
    yearly.index = yearly.index.astype(str)
    gap = (monthly["Our archive"] - monthly["Komdigi official count"]).abs()
    mo.vstack([
        mo.md(f"""
        ### Komdigi's official hoax count is its published reports, and it fell from {OFFICIAL_MONTHLY['2020-10']} in October 2020 to {OFFICIAL_MONTHLY['2020-11']} in November

        Komdigi reports "hoax issues identified" per month and year. Those figures
        track our scraped archive month by month (median gap {gap.median():.0f}
        reports a month), so the drop is in Komdigi's own statistics, not an
        artefact of scraping. Official monthly figures: about 300 a month until
        October 2020, {OFFICIAL_MONTHLY['2020-11']} in November and December, about
        150 from February 2021. Archive months differ a little because the website
        posts some reports days after the date they were identified.
        """),
        official_chart,
        yearly,
    ])
    return


@app.cell(hide_code=True)
def _(OFFICIAL_MONTHLY, REPORT_DAYS, STEP_DAY, alt, mo, pd):
    report_days = pd.DataFrame(
        [(period, day, items) for period, counts in REPORT_DAYS.items() for day, items in enumerate(counts, start=1)],
        columns=["period", "day", "items"],
    )
    october = report_days.loc[report_days["period"].eq("2020-10")]
    before = october.loc[october["day"].lt(STEP_DAY), "items"].mean()
    after = october.loc[october["day"].ge(STEP_DAY), "items"].mean()
    per_month = report_days.groupby("period")["items"].agg(["sum", "mean"])
    report_chart = (
        alt.Chart(report_days)
        .mark_bar()
        .encode(
            x=alt.X("day:O", title="Day of month", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("items:Q", title="Issues listed"),
            row=alt.Row("period:N", title=None),
            tooltip=[alt.Tooltip("period:N", title="Month"), alt.Tooltip("day:O", title="Day"),
                     alt.Tooltip("items:Q", title="Issues listed")],
        )
        .properties(width=560, height=110)
    )
    mo.vstack([
        mo.md(f"""
        ### Kominfo's daily reports show the cut in mid-October 2020: {before:.1f} issues a day before the {STEP_DAY}th, {after:.1f} after

        Kominfo's monthly "Laporan Isu Hoaks" PDFs list the hoax issues of each day.
        Counted from their tables of contents, October 2020 lists
        {per_month.loc['2020-10', 'sum']:.0f} issues, November {per_month.loc['2020-11', 'sum']:.0f}
        and January 2021 {per_month.loc['2021-01', 'sum']:.0f}, against official monthly
        counts of {OFFICIAL_MONTHLY['2020-10']}, {OFFICIAL_MONTHLY['2020-11']} and {OFFICIAL_MONTHLY['2021-01']}.
        The daily level drops within October: the first
        {STEP_DAY - 1} days average {before:.1f} issues, close to September's
        {OFFICIAL_MONTHLY['2020-09'] / 30:.1f} a day, and the rest of the month
        {after:.1f}. It stays there in November ({per_month.loc['2020-11', 'mean']:.1f}
        a day) and January ({per_month.loc['2021-01', 'mean']:.1f}). Report dates are
        identification dates; the website's publication dates bunch reports into
        some days and leave others empty, so the PDFs time the cut more precisely.
        Between November 2020 and January 2021 the PDF titles gain a [HOAKS] or
        [DISINFORMASI] label. Each PDF opens straight into the list, with no preface
        or note on method or volume.
        """),
        report_chart,
    ])
    return


@app.cell(hide_code=True)
def _(EVENTS, OCTOBER_OMNIBUS, OFFICIAL_2018, OFFICIAL_MONTHLY, REPORT_DAYS, STEP_DAY, alt, mo, pd):
    events = pd.DataFrame(EVENTS, columns=["date", "event"]).assign(date=lambda frame: pd.to_datetime(frame["date"]))
    official = pd.DataFrame(
        [(month, items) for month, items in {**OFFICIAL_2018, **OFFICIAL_MONTHLY}.items() if month <= "2021-10"],
        columns=["month", "items"],
    ).assign(date=lambda frame: pd.to_datetime(frame["month"]))
    monthly_events = events.loc[events["event"].isin(
        ["Presidential election", "First COVID-19 cases", "DPR passes UU Cipta Kerja"]
    )].assign(label_y=[560, 520, 480])
    monthly_base = alt.Chart(official).encode(x=alt.X("date:T", title=None, axis=alt.Axis(format="%Y-%m")))
    monthly_chart = (
        monthly_base.mark_line(point=True).encode(
            y=alt.Y("items:Q", title="Hoax issues per month (official)"),
            tooltip=[alt.Tooltip("month:N", title="Month"), alt.Tooltip("items:Q", title="Issues", format=",d")],
        )
        + alt.Chart(monthly_events).mark_rule(strokeDash=[4, 3], color="gray").encode(x="date:T")
        + alt.Chart(monthly_events).mark_text(align="left", dx=4, color="gray").encode(
            x="date:T", y="label_y:Q", text="event:N"
        )
    ).properties(width=640, height=220, title="Built up from 25 a month in 2018, steady at about 300, cut in October 2020")

    october_days = pd.DataFrame({
        "day": range(1, 32),
        "Omnibus Law and protests": OCTOBER_OMNIBUS,
        "Every other topic": [total - omnibus for total, omnibus in zip(REPORT_DAYS["2020-10"], OCTOBER_OMNIBUS)],
    }).melt("day", var_name="topic", value_name="items")
    september_daily = OFFICIAL_MONTHLY["2020-09"] / 30
    october_events = events.loc[events["date"].dt.strftime("%Y-%m").eq("2020-10")].assign(
        day=lambda frame: frame["date"].dt.day,
        # Stagger label heights so neighbouring events do not overlap.
        label_y=[25.5, 24, 22.5, 21],
    )
    october_chart = (
        alt.Chart(october_days).mark_bar().encode(
            x=alt.X("day:O", title="Day of October 2020 (report date)", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("items:Q", title="Hoax issues listed", scale=alt.Scale(domain=[0, 26])),
            color=alt.Color("topic:N", title=None, sort=["Every other topic", "Omnibus Law and protests"],
                            scale=alt.Scale(range=["#9CA3AF", "#E4572E"])),
            order=alt.Order("topic:N", sort="descending"),
            tooltip=[alt.Tooltip("day:O", title="Day"), alt.Tooltip("topic:N", title="Topic"),
                     alt.Tooltip("items:Q", title="Issues")],
        )
        + alt.Chart(pd.DataFrame({"y": [september_daily]})).mark_rule(strokeDash=[6, 3], color="black").encode(y="y:Q")
        + alt.Chart(pd.DataFrame({"y": [september_daily], "text": [f"September average, {september_daily:.1f} a day"]}))
        .mark_text(align="right", x=640, dy=-6).encode(y="y:Q", text="text:N")
        + alt.Chart(october_events).mark_rule(strokeDash=[4, 3], color="gray").encode(x="day:O")
        + alt.Chart(october_events).mark_text(align="left", dx=4, color="dimgray").encode(
            x="day:O", y="label_y:Q", text=alt.Text("event:N")
        )
    ).properties(width=640, height=280, title="October 2020: Omnibus items displaced other topics, then the total stayed low")

    days = pd.Series(REPORT_DAYS["2020-10"], index=range(1, 32))
    omnibus = pd.Series(OCTOBER_OMNIBUS, index=range(1, 32))
    other = days - omnibus
    mo.vstack([
        mo.md(f"""
        ### Timeline: the cut follows the Omnibus Law episode, and other topics never recovered

        Top: Komdigi's official monthly count, from the first reports in August 2018
        to October 2021. Bottom: issues per day in the October 2020 report, split by
        whether the title names the Omnibus Law (UU Cipta Kerja) or its protests.

        - **1-6 October**: {days.loc[1:6].mean():.1f} issues a day, all other topics,
          as in September ({september_daily:.1f}).
        - **7-16 October**: the total holds at {days.loc[7:STEP_DAY - 1].mean():.1f},
          but {omnibus.loc[7:STEP_DAY - 1].mean():.1f} a day are about the law, and
          other topics fall to {other.loc[7:STEP_DAY - 1].mean():.1f}. Many are claims
          about the law's content that the government labelled hoaxes.
        - **From {STEP_DAY} October**: the law fades ({omnibus.loc[STEP_DAY:].mean():.1f} a day),
          other topics stay at {other.loc[STEP_DAY:].mean():.1f}, and the total settles at
          {days.loc[STEP_DAY:].mean():.1f}, the level of the following months.

        The lower level starts three days after the minister's televised remark
        (uploaded 14 October 2020) drew wide criticism. The timing matches; the
        reports do not say why. The Omnibus split uses title keywords
        (see `OCTOBER_OMNIBUS`), so a few items may concern other protests.
        """),
        monthly_chart,
        october_chart,
    ])
    return


@app.cell(hide_code=True)
def _(OFFICIAL_MONTHLY, alt, mo, pd, topics):
    # Topics about political figures. Not every claim in them is about an election, so their share is an upper
    # bound on election-related reports.
    POLITICAL = ["Jokowi (diploma, PKI, term)", "Anies, Ganjar and Jakarta", "Prabowo-Gibran and government"]
    komdigi_topics_by_year = topics.loc[topics["platform"].eq("Komdigi")].assign(
        group=lambda frame: frame["theme"].isin(POLITICAL).map({True: "Political figures", False: "Every other topic"})
    )
    by_year = komdigi_topics_by_year.groupby(["year", "group"]).size().rename("items").reset_index()
    non_political = by_year.loc[by_year["group"].eq("Every other topic")].set_index("year")["items"]
    political = by_year.loc[by_year["group"].eq("Political figures")].set_index("year")["items"]
    # Post-election plateau: June 2019 to September 2020, before the October 2020 cut.
    plateau = pd.Series(OFFICIAL_MONTHLY).loc["2019-06":"2020-09"].mean()
    campaign = pd.Series(OFFICIAL_MONTHLY).loc["2019-02":"2019-05"]
    excess = (campaign - plateau).sum()
    year_2024 = pd.Series(OFFICIAL_MONTHLY).loc["2024-01":"2024-12"]
    elections = pd.DataFrame({
        "Election": ["Presidential, 17 Apr 2019", "Regional (Pilkada), 9 Dec 2020", "Presidential, 14 Feb 2024"],
        "Election month": [OFFICIAL_MONTHLY["2019-04"], OFFICIAL_MONTHLY["2020-12"], OFFICIAL_MONTHLY["2024-02"]],
        "Rank of that month in its year (1 = busiest)": [
            int(pd.Series(OFFICIAL_MONTHLY).loc["2019-01":"2019-12"].rank(ascending=False, method="min")["2019-04"]),
            int(pd.Series(OFFICIAL_MONTHLY).loc["2020-01":"2020-12"].rank(ascending=False, method="min")["2020-12"]),
            int(year_2024.rank(ascending=False, method="min")["2024-02"]),
        ],
    })
    year_chart = (
        alt.Chart(by_year)
        .mark_bar()
        .encode(
            x=alt.X("year:O", title="Year", axis=alt.Axis(labelAngle=0)),
            y=alt.Y("items:Q", title="Komdigi reports"),
            color=alt.Color("group:N", title=None, sort=["Every other topic", "Political figures"],
                            scale=alt.Scale(range=["#9CA3AF", "#4FC3F7"])),
            order=alt.Order("group:N", sort="descending"),
            tooltip=[alt.Tooltip("year:O", title="Year"), alt.Tooltip("group:N", title="Topics"),
                     alt.Tooltip("items:Q", title="Reports", format=",d")],
        )
        .properties(width=560, height=240, title="Non-political reports held steady through 2020, then halved")
    )
    mo.vstack([
        mo.md(f"""
        ### Was it the election? It explains the early-2019 spike, not the high level or the cut

        The 2019 presidential election did lift the count: the official monthly
        figure peaked at {OFFICIAL_MONTHLY['2019-04']} in April 2019, the election month.
        But February-May 2019 sits only about {excess:,.0f} reports above the
        post-election plateau of {plateau:.0f} a month (June 2019-September 2020), about
        {excess / non_political.add(political, fill_value=0).loc[2019]:.0%} of 2019's reports.
        The plateau then held for 16 months, through a year without a national election.

        - **Non-political topics did not change with the election**: {non_political.loc[2019]:,} in 2019,
          {non_political.loc[2020]:,} in 2020, then {non_political.loc[2022]:,} in 2022. The halving came
          after October 2020, not after the 2019 vote.
        - **Political-figure topics** (Jokowi, Anies/Ganjar, Prabowo) were
          {political.loc[2019] / (political.loc[2019] + non_political.loc[2019]):.0%} of 2019's reports,
          an upper bound on the election share, since not every such claim is about the vote.
        - **Later elections left no spike**: February 2024, the month of the next
          presidential election, had {OFFICIAL_MONTHLY['2024-02']} reports, the quietest month
          of 2024 (average {year_2024.mean():.0f}). The December 2020 regional elections fell
          in the lower period ({OFFICIAL_MONTHLY['2020-12']}).

        Reading: Kominfo built its hoax desk up in the run-up to the 2019 election
        (from {OFFICIAL_MONTHLY['2019-01']} in January 2019; 25 in August 2018) and kept that
        capacity until October 2020. The election may explain why the desk was built
        up; it does not explain why it shrank. Political topics come from claim-text
        keyword clusters, not coded categories.
        """),
        year_chart,
        mo.ui.table(elections, selection=None, show_column_summaries=False),
    ])
    return


@app.cell(hide_code=True)
def _(alt, komdigi_dated, mo, pd):
    # Ministers of Kominfo (Komdigi from October 2024): (first day in office, name). Each holds office until the
    # next one's first day. Johnny G. Plate was detained on 17 May 2023; Mahfud MD was named acting minister on
    # 19 May 2023 (Ngopibareng, 19 May 2023); Budi Arie Setiadi was sworn in on 17 July 2023 (Setneg); Meutya Hafid
    # on 21 October 2024 and still in office in November 2026 (Komdigi press release, 10 Nov 2026).
    MINISTERS = [
        ("2014-10-27", "Rudiantara"),
        ("2019-10-23", "Johnny G. Plate"),
        ("2023-05-19", "Mahfud MD (acting)"),
        ("2023-07-17", "Budi Arie Setiadi"),
        ("2024-10-21", "Meutya Hafid"),
    ]
    ministers = pd.DataFrame(MINISTERS, columns=["start", "minister"]).assign(
        start=lambda frame: pd.to_datetime(frame["start"])
    )
    weekly = (
        komdigi_dated.set_index(komdigi_dated["published_at"].dt.tz_localize(None))
        .resample("W-MON", label="left", closed="left").size().rename("reports").reset_index()
        .rename(columns={"published_at": "week"})
    )
    # A week takes the minister in office on its first day (Monday).
    weekly = pd.merge_asof(weekly.sort_values("week"), ministers, left_on="week", right_on="start")
    # Phases for the table, by first week: each minister's tenure (first full week in office), with Rudiantara's
    # split at the end of the election season and Plate's at the week of the cut (17 Oct 2020 is in the week of 12 Oct).
    PHASES = [
        ("2018-12-31", "Rudiantara, election run-up"),
        ("2019-06-03", "Rudiantara, after the election"),
        ("2019-10-28", "Johnny G. Plate, before the cut"),
        ("2020-10-12", "Johnny G. Plate, after the cut"),
        ("2023-05-22", "Mahfud MD (acting)"),
        ("2023-07-17", "Budi Arie Setiadi"),
        ("2024-10-21", "Meutya Hafid"),
    ]
    phases = pd.DataFrame(PHASES, columns=["phase_start", "phase"]).assign(
        phase_start=lambda frame: pd.to_datetime(frame["phase_start"])
    )
    weekly = pd.merge_asof(weekly, phases, left_on="week", right_on="phase_start")
    tenure = weekly.groupby("phase", sort=False).agg(
        weeks=("reports", "size"), median_reports=("reports", "median"),
        first_week=("week", "min"), last_week=("week", "max"),
    )
    week_chart = (
        alt.Chart(weekly)
        .mark_bar()
        .encode(
            x=alt.X("week:T", title="Week (publication date on the Komdigi website)",
                    axis=alt.Axis(format="%Y", tickCount="year")),
            y=alt.Y("reports:Q", title="Hoax reports per week"),
            color=alt.Color("minister:N", title="Minister", sort=[name for _, name in MINISTERS]),
            tooltip=[alt.Tooltip("week:T", title="Week of", format="%d %b %Y"),
                     alt.Tooltip("minister:N", title="Minister"), alt.Tooltip("reports:Q", title="Reports")],
        )
        .properties(width=720, height=260, title="The October 2020 cut came a year into Johnny G. Plate's term")
    )
    tenure_rows = "\n        ".join(
        f"| {name} | {row.first_week:%d %b %Y} | {row.last_week:%d %b %Y} | {row.weeks} | {row.median_reports:.0f} |"
        for name, row in tenure.iterrows()
    )
    mo.vstack([
        mo.md(f"""
        ### Weekly reports by minister: the cut came under Plate, and no later minister restored the old level

        Komdigi hoax reports per week, coloured by the minister in office on the
        week's first day. Weeks follow the website's publication dates, which bunch
        some reports, so single weeks are noisy; the medians below are steadier.

        | Minister and phase | First week | Last week | Weeks | Median reports a week |
        | --- | --- | --- | ---: | ---: |
        {tenure_rows}

        The change of minister in October 2019 barely moved the count: Rudiantara's
        post-election months ran at a median of
        {tenure.loc['Rudiantara, after the election', 'median_reports']:.0f} reports a week,
        Plate's first year at {tenure.loc['Johnny G. Plate, before the cut', 'median_reports']:.0f}.
        The cut came in October 2020, a year into Plate's term, halving the weekly
        median to {tenure.loc['Johnny G. Plate, after the cut', 'median_reports']:.0f}. The level
        then stayed there under Mahfud ({tenure.loc['Mahfud MD (acting)', 'median_reports']:.0f}),
        Budi Arie ({tenure.loc['Budi Arie Setiadi', 'median_reports']:.0f}) and Meutya Hafid
        ({tenure.loc['Meutya Hafid', 'median_reports']:.0f}). A change of minister did not
        cause the cut, and no later minister reversed it. The archive's first reports
        date from late January 2019, so January 2019 is missing.
        """),
        week_chart,
    ])
    return


@app.cell(hide_code=True)
def _(komdigi_dated, mo, pd):
    content = komdigi_dated["content"]
    features = pd.DataFrame({
        "month": komdigi_dated["published_at"].dt.tz_localize(None).dt.to_period("M"),
        "kategori_first": content.str.match(r"\s*KATEGORI", case=False),
        "kategori_any": content.str.contains(r"KATEGORI\s*:", case=False),
        "disinformasi": komdigi_dated["title"].str.upper().str.startswith("[DISINFORMASI]"),
        "evening": komdigi_dated["published_at"].dt.hour.ge(18),
        "quotes_outlet": content.str.contains(r"dilansir dari|dikutip dari", case=False),
    }).groupby("month").mean()
    # (change, feature, first month after the change); found by reading the monthly series.
    changes = [
        ('"KATEGORI:" line moves from the top of the report to the end', "kategori_first", "2019-11"),
        ("DISINFORMASI label dropped; every report is HOAKS", "disinformasi", "2023-11"),
        ("Reports published only in the evening (18:00-23:59), timestamps on the whole minute", "evening", "2024-10"),
        ('"KATEGORI:" line dropped (half the reports already lacked it from June 2025)', "kategori_any", "2025-10"),
    ]

    def window(feature, start, offset):
        months = pd.period_range(pd.Period(start, "M") + offset, periods=3, freq="M")
        return features.loc[months, feature].mean()

    change_table = pd.DataFrame(
        [(text, start, window(feature, start, -3), window(feature, start, 0)) for text, feature, start in changes],
        columns=["Change", "From", "Share 3 months before", "Share 3 months after"],
    )
    quotes = features["quotes_outlet"].groupby(features.index.year).mean()
    mo.vstack([
        mo.md(f"""
        ### Komdigi changed its report format four times, but never in the months its output fell

        Each change below is a jump in a monthly share of reports (3 months before
        vs 3 months after). None falls in October 2020-February 2021, when the
        volume fell, and the counting definition is described the same way in every
        document we read. The evening-only schedule starts the month Kominfo became
        Komdigi (October 2024). One change is gradual rather than a jump: reports
        quoting another outlet ("dilansir dari", "dikutip dari") rose from
        {quotes.loc[2019]:.0%} in 2019 to {quotes.loc[2023]:.0%} in 2023 and
        {quotes.loc[2025]:.0%} in 2025.
        """),
        mo.ui.table(
            change_table, selection=None, show_column_summaries=False,
            format_mapping={"Share 3 months before": "{:.0%}".format, "Share 3 months after": "{:.0%}".format},
        ),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ### No documented change in method; the cut coincides with the Omnibus Law episode, its cause is undocumented

    What Komdigi's documents say. The 2020 and 2021 annual reports and the 2021
    performance report (LAKIP) describe the same detection method throughout: the
    AIS machine, running since 3 January 2018, searches by keyword with AI support,
    and a team of verifiers checks what it flags. They report no change to the
    method or to what counts as a hoax issue. The AIS team handles all negative
    content (255,948 website items in 2021, mostly gambling and pornography); hoax
    reports are a small part of its work. By 2024 the releases credit the AIS team
    of the content-control sub-directorate in Ditjen Aptika, and the open data now
    belongs to Ditjen Pengawasan Ruang Digital.

    Supported by the archive and the documents: Komdigi's published reports are
    its official count; the count fell in mid-October 2020 and again in February
    2021 to a steady daily rhythm; the fall hit nearly every topic; the rest of the
    website kept publishing; and format changes came at other times. In October
    2020 Omnibus Law items displaced other topics from 7 October, and when they
    faded the total stayed at the lower level from 17 October, three days after
    the minister's widely criticised remark. Later reports increasingly relay
    other fact-checkers.

    Not supported: *why* the total stayed low after the Omnibus Law episode.
    Possible causes are a more cautious desk after the backlash over labelling
    claims about the law as hoaxes, staff moved to the Omnibus work or other AIS
    negative-content work and not returned, a quota on published issues, or a
    move from listing every debunk to a curated selection. Treat these as
    hypotheses. A public-information (PPID) request asking whether hoax-reporting
    staff, guidance or targets changed in October 2020 is the direct way to test them.
    """)
    return


@app.cell(hide_code=True)
def _(BytesIO, Counter, CountVectorizer, STOPWORDS, TOKEN, WordCloud, clean, mo):
    analyzer = CountVectorizer(token_pattern=TOKEN, stop_words=STOPWORDS).build_analyzer()

    def word_cloud(texts):
        """PNG word cloud of the texts' word frequencies (same tokens and stopwords as the topics)."""
        frequencies = Counter(word for text in clean(texts) for word in analyzer(text))
        cloud = WordCloud(width=480, height=280, background_color="white", random_state=0, max_words=80)
        image = BytesIO()
        cloud.generate_from_frequencies(frequencies).to_image().save(image, format="PNG")
        return mo.image(image.getvalue(), width=240)

    return (word_cloud,)


@app.cell(hide_code=True)
def _(mo):
    mo.md("""
    ## Word clouds: the most frequent claim words per archive and year

    Word size is frequency in the claim texts, after removing Indonesian stopwords
    and fact-check boilerplate (verdict labels, "video", "viral", "akun"). They
    show the same shifts as the topic heatmap in raw words: *corona* and
    *vaksin* in 2020-2021, candidates' names in election years, and *tautan*
    (link), *pendaftaran* (registration) and *bantuan* (aid) from 2024.
    """)
    return


@app.cell(hide_code=True)
def _(YEARS, mo, topics, word_cloud):
    def platform_clouds(platform):
        rows = topics.loc[topics["platform"].eq(platform)]
        panels = [
            mo.vstack([mo.md(f"**{year}** ({rows['year'].eq(year).sum():,} claims)"),
                       word_cloud(rows.loc[rows["year"].eq(year), "text"])])
            for year in YEARS
        ]
        return mo.vstack([mo.md(f"### {platform}"), mo.hstack(panels[:4]), mo.hstack(panels[4:])])

    return (platform_clouds,)


@app.cell(hide_code=True)
def _(platform_clouds):
    platform_clouds("Komdigi")
    return


@app.cell(hide_code=True)
def _(platform_clouds):
    platform_clouds("TurnBackHoax")
    return


@app.cell(hide_code=True)
def _(platform_clouds):
    platform_clouds("Google Fact Check")
    return


if __name__ == "__main__":
    app.run()
