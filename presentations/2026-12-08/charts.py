"""Charts for 20261208_DDF.html, in the 3 December deck theme.

Run from the repo root: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-08/charts.py
Writes PNGs next to this file and prints every number it plots; the slide titles quote those numbers.
build_deck.py embeds the PNGs. Aggregates only: no post text, handles or account ids in any chart
(the word chart shows single words, the network shows no labels).
Inputs: the full-export pipeline run (data/full_export), the Google Fact Check Tools API snapshot of
22 Aug 2026 (data/raw/google_fact_check_tool_id.parquet, copied from the google-fact-check-tool-api project),
and the team's Canva timeline (assets/dpr_timeline_canva.png), from which the annotation photos are cropped.
"""

import re
from pathlib import Path
from urllib.parse import urlparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import networkx as nx  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.dates import DateFormatter, MonthLocator  # noqa: E402
from matplotlib.patches import Circle, PathPatch  # noqa: E402
from matplotlib.path import Path as MplPath  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402
from PIL import Image  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS  # noqa: E402

from pipeline.fact_check_archive import load_archive, mentions_ai  # noqa: E402

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "data"
RUN = DATA / "full_export"
ARCHIVES = RUN / "layer2_label" / "track1_hoax"
GOOGLE_SNAPSHOT = DATA / "raw" / "google_fact_check_tool_id.parquet"
STOPWORDS_ID = DATA / "raw" / "lexicon" / "stopwords-id.txt"
CANVA_TIMELINE = HERE / "assets" / "dpr_timeline_canva.png"
WHITE, MUTED, GRAY, DARK, ACCENT, AMBER, GREEN, PINK = (
    "#FFFFFF", "#6B7280", "#9CA3AF", "#4B5563", "#4FC3F7", "#FFB74D", "#81C784", "#F06292",
)
TZ = "Asia/Jakarta"
WAVE_START, WAVE_END = pd.Timestamp("2025-08-01", tz=TZ), pd.Timestamp("2025-11-01", tz=TZ)
YEARS = range(2019, 2027)
# Seed for the network layout, so reruns draw the same picture.
SEED = 42
# Movement volume, from the team's Canva deck ("A volume worth investigate"): posts per day, total posts, days.
MOVEMENTS = [
    ("#BlackLivesMatter", 485_714, "3.4 million posts in 7 days"),
    ("#IndonesiaGelap", 214_286, "3 million posts in 14 days"),
    ("#KawalPutusanMK", 184_812, "1.29 million posts"),
]
# Share of Komdigi debunks per topic (%), before vs after Dec 2022, from the 3 December deck's topics.py run
# (IndoBERT embeddings of claim titles, KMeans k=8), and the insight each topic belongs to.
TOPICS = [
    ("Politicians and elections", 15, 29, "Politics"),
    ("Fake registration links", 10, 17, "Scams"),
    ("Impersonated official accounts", 7, 14, "Scams"),
    ("Fake job vacancies", 3, 6, "Scams"),
    ("COVID and health", 14, 6, "COVID"),
    ("Local disasters and incidents", 10, 9, "Other"),
    ("Viral videos (mixed)", 21, 10, "Other"),
    ("Miscellaneous", 20, 8, "Other"),
]
INSIGHT_COLORS = {"Politics": ACCENT, "Scams": AMBER, "COVID": GREEN, "Other": GRAY}
# Events on the export timeline, in date order: (Jakarta date, photo crop box in CANVA_TIMELINE). Their number on the
# chart is their position here; the slide lists them on a vertical timeline with the photos saved as 04_event_<n>.png.
EVENTS = [
    ("2025-08-18", (18, 566, 208, 690)),
    ("2025-08-22", (283, 715, 452, 884)),
    ("2025-08-22", (772, 723, 1002, 895)),
    ("2025-08-29", (1079, 265, 1264, 466)),
]
# A wave fact-check is about the protests when its title names a protest term.
PROTEST_TERMS = (
    r"\b(?:dpr|demo|demonstrasi|demonstran|unjuk rasa|affan|ojol|brimob|rantis|tunjangan|dijarah|penjarahan|jarah"
    r"|sahroni|uya kuya|eko patrio|nafa urbach|bubarkan|kerusuhan|ricuh)\b"
)
ARCHIVE_COLORS = {"Komdigi": ACCENT, "TurnBackHoax": AMBER, "AFP Periksa Fakta": GREEN}
# Monetising posts: a post text pattern or a linked domain pattern per kind. Matched automatically; no hand-coding.
MONETISING = {
    "Online gambling": (
        r"\b(?:slot\w*|gacor|maxwin|jackpot|scatter|togel\w*|link daftar)\b",
        r"slot|gacor|togel|heylink\.me|mez\.ink|seminyak\.site|laju89|kiwi4d|fan7a777",
    ),
    "Adult content": (r"\b(?:vcs|openbo|bokep\w*|cerita nakal|tobrut|colmek)\b", r"preciseurl\.org|tobrut"),
    "Products and referral codes": (
        r"(?:open order|ready stock|cek keranjang|keranjang kuning|kode voucher|kode promo|kode referral|link produk)",
        r"shopee\.co\.id|shope\.ee|tokopedia\.(?:com|link)|lazada|blibli|shopeepay|itemku\.com",
    ),
    "Tips and link-in-bio shops": (
        r"\b(?:saweria|trakteer|donate/req)\b",
        r"saweria\.co|trakteer\.id|sociabuzz|karyakarsa|lynk\.id|linktr\.ee|hopp\.bio",
    ),
    "Paid buzzer services": (r"jasa (?:buzzer|followers|like|view)", None),
}
# Account types in priority order: an account takes the first type it qualifies for.
ACCOUNT_COLORS = {
    "Verified": ACCENT,
    "Monetising, unverified": AMBER,
    "Buzzer-flagged": PINK,
    "Organic": GRAY,
    "Outside the export": DARK,
    "Buzzer-flagged or monetising": PINK,
}
# Flow chart order (top to bottom) of who sends and who receives replies and quotes.
FLOW_SENDERS = ["Organic", "Verified", "Buzzer-flagged", "Monetising, unverified"]
FLOW_RECEIVERS = ["Verified", "Outside the export", "Organic", "Buzzer-flagged or monetising"]
# How many of the strongest bridges between communities to report.
BRIDGES = 20
X_STATUS = re.compile(r"(?:twitter|x)\.com/([A-Za-z0-9_]+)/status(?:es)?/(\d+)")
# Word tokens: letters only, 3+ characters; extra stopwords are placeholders, URL parts, slang fillers and
# words read from screenshots of X's own interface ("trending", "posts", "loc").
WORD = re.compile(r"[a-z]{3,}")
EXTRA_STOPWORDS = {"httpurl", "user", "https", "http", "amp", "nya", "aja", "yang", "gak", "ga", "yg", "dgn", "utk", "tdk",
                   "loc", "trending", "posts", "post"}
TOP_WORDS = 15
plt.rcParams.update(
    {
        "font.size": 11,
        "text.color": WHITE,
        "axes.labelcolor": WHITE,
        "xtick.color": WHITE,
        "ytick.color": WHITE,
        "axes.edgecolor": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "legend.frameon": False,
    }
)


def save(fig, name: str) -> None:
    fig.tight_layout()
    fig.savefig(HERE / f"{name}.png", dpi=200, transparent=True, bbox_inches="tight", pad_inches=0.05, metadata={"Software": None})
    plt.close(fig)


def yearly_fact_checks() -> None:
    """Reported fact checks per year for the three archives, grouped bars, with ChatGPT's launch marked."""
    years = {}
    for name, file in [("Komdigi", "komdigi"), ("TurnBackHoax", "turnbackhoax")]:
        published = pd.to_datetime(pd.read_parquet(ARCHIVES / f"{file}.parquet", columns=["published_at"])["published_at"], utc=True)
        years[name] = published.dt.year.value_counts()
    google = pd.read_parquet(GOOGLE_SNAPSHOT).drop_duplicates(["review_url", "claim_text"])
    years["Google Fact Check"] = pd.to_datetime(google["claim_date"], errors="coerce", utc=True).dropna().dt.year.value_counts()
    table = pd.DataFrame(years).reindex(YEARS, fill_value=0).fillna(0).astype(int)
    print(f"[yearly] reported fact checks per year:\n{table.to_string()}")
    total = table.sum(axis=1)
    print(f"[yearly] total of the three: {total.to_dict()}")
    fig, ax = plt.subplots(figsize=(11.4, 4.0))
    table.columns = [f"{name}{'¹²³'[i]}" for i, name in enumerate(table.columns)]  # superscripts point to the footnote
    x = np.arange(len(table))
    width = 0.27
    for i, (name, color) in enumerate(zip(table.columns, [ACCENT, AMBER, GREEN])):
        bars = ax.bar(x + (i - 1) * width, table[name], width=width, color=color, label=name)
        for bar, value in zip(bars, table[name]):
            ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value:,}", ha="center", va="bottom", fontsize=7.5, color=WHITE)
    ax.axvline(3.5, color=WHITE, linestyle="--", linewidth=1.1)
    ax.text(3.45, table.to_numpy().max() * 1.66, "ChatGPT launch, 30 Nov 2022", ha="right", va="top", color=WHITE, fontsize=9)
    ax.set_xticks(x, [f"{y}" if y < 2026 else "2026 (to date)" for y in table.index])
    ax.set_ylabel("Fact checks per archive")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(0, table.to_numpy().max() * 1.7)
    line = ax.twinx()
    line.plot(x, total.to_numpy(), color=WHITE, marker="o", markersize=4, linewidth=1.4, label="Total (right axis)")
    for xi, value in zip(x, total):
        line.annotate(f"{value:,}", (xi, value), xytext=(0, 6), textcoords="offset points", ha="center", fontsize=8, color=WHITE)
    line.set_ylim(0, total.max() * 1.12)
    line.set_ylabel("Total")
    line.spines["right"].set_visible(True)
    line.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    handles = ax.get_legend_handles_labels()[0] + line.get_legend_handles_labels()[0]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4, fontsize=10)
    save(fig, "01_fact_checks_yearly")


def topics_by_insight() -> None:
    """Komdigi topic shares before vs after, coloured by insight: faint bar before, solid bar after."""
    fig, ax = plt.subplots(figsize=(7.4, 3.9))
    y = np.arange(len(TOPICS))[::-1]
    for row, (name, before, after, insight) in zip(y, TOPICS):
        color = INSIGHT_COLORS[insight]
        ax.barh(row + 0.18, before, height=0.36, color=color, alpha=0.35)
        ax.barh(row - 0.18, after, height=0.36, color=color)
        ax.text(before, row + 0.18, f" {before}%", va="center", fontsize=9, color=GRAY)
        ax.text(after, row - 0.18, f" {after}%", va="center", fontsize=9, fontweight="bold")
    ax.set_yticks(y, [name for name, *_ in TOPICS])
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 34)
    ax.set_xlabel("Share (%): faint = before Dec 2022, solid = after")
    for label, (*_, insight) in zip(ax.get_yticklabels(), TOPICS):
        label.set_color(INSIGHT_COLORS[insight] if insight != "Other" else GRAY)
    save(fig, "03_topics_by_insight")


def movement_volume() -> None:
    fig, ax = plt.subplots(figsize=(6.0, 3.0))
    names = [name for name, _, _ in MOVEMENTS][::-1]
    values = [value for _, value, _ in MOVEMENTS][::-1]
    notes = [note for _, _, note in MOVEMENTS][::-1]
    bars = ax.barh(names, values, color=[ACCENT if name == "#IndonesiaGelap" else GRAY for name in names], height=0.6)
    for bar, value, note in zip(bars, values, notes):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {value:,}\n  {note}", va="center", fontsize=9.5)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x / 1000:.0f}K"))
    ax.set_xlim(0, max(values) * 1.6)
    ax.set_xlabel("Average posts per day")
    ax.tick_params(axis="y", length=0, labelsize=11)
    save(fig, "02_movement_volume")


def export_platforms() -> None:
    """Brandwatch export rows by platform as a donut, X (kept) highlighted, the rest dropped."""
    sources = pd.read_parquet(RUN / "layer1_prepare" / "export.parquet", columns=["Content Source Name"])["Content Source Name"]
    rows = sources.replace({"Facebook Public": "Facebook", "Instagram Public": "Instagram"}).value_counts()
    print(f"[platforms] {rows.to_dict()}")
    fig, ax = plt.subplots(figsize=(4.0, 4.0))
    colors = [ACCENT if name == "X" else shade for name, shade in zip(rows.index, [ACCENT, GRAY, MUTED, DARK])]
    ax.pie(rows, colors=colors, startangle=90, counterclock=False, wedgeprops={"width": 0.34, "edgecolor": "#000000", "linewidth": 1.5})
    print(f"[platforms] shares {(rows / rows.sum()).round(3).to_dict()}")  # the slide lists the platforms as text
    ax.text(0, 0.07, f"{rows.sum():,}", ha="center", va="center", fontsize=19, fontweight="bold")
    ax.text(0, -0.15, "exported", ha="center", va="center", fontsize=10.5, color=GRAY)
    ax.set_aspect("equal")
    save(fig, "04_export_platforms")


def daily_x_posts() -> pd.DataFrame:
    """X posts per Jakarta day, by Replies / Quotes / Other, every day of the export."""
    x = pd.read_parquet(RUN / "layer1_prepare" / "x_only.parquet", columns=["created_at", "engagement_type"])
    day = x["created_at"].dt.tz_convert(TZ).dt.tz_localize(None).dt.normalize()
    kind = x["engagement_type"].map({"REPLY": "Replies", "QUOTE": "Quotes"}).fillna("Other")
    daily = pd.crosstab(day, kind).reindex(columns=["Replies", "Quotes", "Other"], fill_value=0)
    return daily.reindex(pd.date_range(daily.index.min(), daily.index.max()), fill_value=0)


def export_timeline() -> None:
    """X posts per day by type, with the events that drove the wave and the people in them."""
    daily = daily_x_posts()
    total = daily.sum(axis=1)
    peak = total.idxmax()
    print(f"[timeline] {total.sum():,} posts; peak {peak:%d %b %Y} = {total[peak]:,}; by type {daily.sum().to_dict()}")
    fig, ax = plt.subplots(figsize=(6.0, 4.2))
    bottom = np.zeros(len(daily))
    for column, color in zip(daily.columns, [ACCENT, AMBER, GRAY]):
        ax.bar(daily.index, daily[column], bottom=bottom, color=color, width=0.9, label=column)
        bottom += daily[column].to_numpy()
    canva = Image.open(CANVA_TIMELINE).convert("RGB")
    same_day = pd.Series([date for date, _ in EVENTS]).value_counts()
    seen = {}
    for number, (date, box) in enumerate(EVENTS, start=1):
        canva.crop(box).save(HERE / f"04_event_{number}.png")
        when = pd.Timestamp(date)
        k = seen[date] = seen.get(date, -1) + 1
        # Events on the same day sit side by side, each with its own leader line to that day's bar.
        ax.annotate(str(number), xy=(when, total[when]), xytext=((k - (same_day[date] - 1) / 2) * 24, 30), textcoords="offset points",
                    ha="center", va="center", fontsize=9, fontweight="bold", color="#000000",
                    bbox={"boxstyle": "circle,pad=0.3", "facecolor": ACCENT, "edgecolor": "none"},
                    arrowprops={"arrowstyle": "-", "color": WHITE, "linewidth": 0.7, "shrinkA": 0, "shrinkB": 0})
    ax.annotate(f"{total[peak]:,} posts", xy=(peak, total[peak]), xytext=(8, -4), textcoords="offset points",
                fontsize=9.5, fontweight="bold", color=WHITE)
    ax.set_ylabel("X posts per day")
    ax.set_ylim(0, total.max() * 1.15)
    ax.legend(loc="upper right", fontsize=9)
    ax.xaxis.set_major_locator(MonthLocator())
    ax.xaxis.set_major_formatter(DateFormatter("%-d %b"))
    save(fig, "04_export_timeline")


def protest_fact_checks() -> None:
    """Fact checks about the protests per week during the wave, by archive, against X posts per week."""
    archive = load_archive(RUN)
    wave = archive[(archive["published_at"] >= WAVE_START) & (archive["published_at"] < WAVE_END)]
    wave = wave.assign(protest=wave["title"].str.lower().str.contains(PROTEST_TERMS, regex=True), ai=mentions_ai(wave["text"]))
    protest = wave[wave["protest"]]
    video = protest["title"].str.lower().str.contains(r"\bvideo\b", regex=True)
    print(f"[protest] wave fact checks {len(wave)}; about the protests {len(protest)} {protest['source'].value_counts().to_dict()}; "
          f"AI-made {int(protest['ai'].sum())}; title names a video {int(video.sum())}")
    week = protest["published_at"].dt.tz_convert(TZ).dt.tz_localize(None).dt.to_period("W-SUN").dt.start_time
    weekly = pd.crosstab(week, protest["source"]).reindex(columns=list(ARCHIVE_COLORS), fill_value=0)
    posts = daily_x_posts().sum(axis=1).resample("W-MON", label="left", closed="left").sum()
    weekly = weekly.reindex(posts.index, fill_value=0)
    print(f"[protest] peak week {weekly.sum(axis=1).idxmax():%d %b} = {weekly.sum(axis=1).max()}")
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    bottom = np.zeros(len(weekly))
    for source, color in ARCHIVE_COLORS.items():
        ax.bar(weekly.index, weekly[source], bottom=bottom, width=5.5, color=color, label=source, align="edge")
        bottom += weekly[source].to_numpy()
    ax.set_ylabel("Protest fact checks per week")
    line = ax.twinx()
    line.plot(posts.index + pd.Timedelta(days=3), posts.to_numpy(), color=WHITE, linewidth=1.2, label="X posts per week")
    line.set_ylabel("X posts per week")
    line.spines["right"].set_visible(True)
    line.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v / 1000:.0f}K"))
    handles = ax.get_legend_handles_labels()[0] + line.get_legend_handles_labels()[0]
    ax.legend(handles, [h.get_label() for h in handles], loc="upper right", fontsize=8.5)
    ax.xaxis.set_major_formatter(DateFormatter("%-d %b"))
    save(fig, "05_protest_fact_checks")


def monetising_posts(merged: pd.DataFrame) -> pd.DataFrame:
    """One boolean column per MONETISING kind, per post."""
    text = merged["full_text"].fillna("").str.lower()
    hosts = merged["expanded_urls"].fillna("").map(
        lambda urls: " ".join(urlparse(u).netloc.lower().removeprefix("www.") for u in re.split(r"[,\s]+", urls) if u.startswith("http"))
    )
    flags = {}
    for kind, (text_pattern, host_pattern) in MONETISING.items():
        flag = text.str.contains(text_pattern, regex=True)
        if host_pattern:
            flag |= hosts.str.contains(host_pattern, regex=True)
        flags[kind] = flag
    return pd.DataFrame(flags)


def account_types(merged: pd.DataFrame, monetising: pd.Series) -> dict[str, str]:
    """Lowercase handle -> account type, for every author in the export."""
    handle = merged["author"].str.lower()
    verified = set(handle[merged["Author Verified Type"].notna()])
    paid = set(handle[monetising]) - verified
    buzzer = set(handle[merged["buzzer_label"] == "buzzer"]) - verified - paid
    types = {h: "Organic" for h in handle}
    types.update({h: "Buzzer-flagged" for h in buzzer})
    types.update({h: "Monetising, unverified" for h in paid})
    types.update({h: "Verified" for h in verified})
    return types


def reply_quote_edges(merged: pd.DataFrame) -> pd.DataFrame:
    """Author -> parent author for replies (reply-to link) and quotes (the quoted status link); weighted by count."""
    rows = []
    for author, kind, reply_to, parent_id, urls in merged[["author", "engagement_type", "reply_to_url", "parent_post_id", "expanded_urls"]].itertuples(index=False):
        if kind == "REPLY" and isinstance(reply_to, str) and (match := X_STATUS.search(reply_to)):
            rows.append((author.lower(), match.group(1).lower()))
        elif kind == "QUOTE" and isinstance(urls, str) and isinstance(parent_id, str):
            rows += [(author.lower(), h.lower()) for h, status in X_STATUS.findall(urls) if status == parent_id][:1]
    edges = pd.DataFrame(rows, columns=["source", "target"])
    edges = edges[edges["source"] != edges["target"]]
    return edges.groupby(["source", "target"]).size().rename("weight").reset_index()


def accounts_network(merged: pd.DataFrame) -> None:
    """Social network analysis of who replies to or quotes whom.

    Boundary: accounts in the X export, 1 Aug to 31 Oct 2025. Tie: a reply or quote from one account to another,
    directed, weighted by count. Metrics: concentration of received ties, Louvain communities, and betweenness
    (sampled) to find the accounts that bridge communities. The chart is a flow diagram between account types:
    left, who sends replies and quotes; right, who receives them; band width, how many. No handles are shown.
    """
    flags = monetising_posts(merged)
    unverified = merged["Author Verified Type"].isna()
    for kind in flags:
        posts = merged[flags[kind]]
        print(f"[monetising] {kind}: {len(posts)} posts, {posts['author'].nunique()} accounts, "
              f"{posts.loc[unverified[flags[kind]], 'author'].nunique()} unverified")
    types = account_types(merged, flags.any(axis=1))
    kind_of = lambda handle: types.get(handle, "Outside the export")  # noqa: E731
    print(f"[monetising] any: {flags.any(axis=1).sum()} posts; account types {pd.Series(types).value_counts().to_dict()}")
    edges = reply_quote_edges(merged)
    edges["source_type"], edges["target_type"] = edges["source"].map(kind_of), edges["target"].map(kind_of)
    total = edges["weight"].sum()
    # Buzzer-flagged and monetising accounts receive almost nothing (48 and 4), so the chart shows them as one receiver.
    small = {"Buzzer-flagged": "Buzzer-flagged or monetising", "Monetising, unverified": "Buzzer-flagged or monetising"}
    flows = edges.assign(target_type=edges["target_type"].replace(small)).groupby(["source_type", "target_type"])["weight"].sum()
    senders = edges.groupby("source_type")["source"].nunique()
    print(f"[network] {total:,} replies and quotes; flows {flows.to_dict()}; senders {senders.to_dict()}")
    directed = nx.DiGraph()
    directed.add_weighted_edges_from(edges[["source", "target", "weight"]].itertuples(index=False))
    in_strength = pd.Series(dict(directed.in_degree(weight="weight"))).sort_values(ascending=False)
    top10 = in_strength.head(10)
    received = edges.groupby("target")["weight"].sum()
    print(f"[network] {directed.number_of_nodes():,} accounts; top 10 accounts receive {top10.sum() / total:.1%}, "
          f"types {pd.Series([kind_of(h) for h in top10.index]).value_counts().to_dict()}")
    graph = directed.to_undirected()
    communities = nx.community.louvain_communities(graph, weight="weight", seed=SEED)
    print(f"[network] {len(communities):,} communities, modularity {nx.community.modularity(graph, communities):.2f}")
    bridges = pd.Series(nx.betweenness_centrality(graph, k=400, seed=SEED)).sort_values(ascending=False).head(BRIDGES)
    print(f"[network] top {BRIDGES} bridges by type {pd.Series([kind_of(h) for h in bridges.index]).value_counts().to_dict()}")
    lines = [f"Accounts behind the slide 12 reads. X export, 1 Aug to 31 Oct 2025; {total:,} replies and quotes among {directed.number_of_nodes():,} accounts.",
             "Types are automated labels (see slide 12 key), not verified.", "",
             "Top 10 accounts by replies and quotes received", "rank\thandle\ttype\treceived\tshare"]
    lines += [f"{i}\t@{h}\t{kind_of(h)}\t{received[h]:,}\t{received[h] / total:.1%}" for i, h in enumerate(top10.index, start=1)]
    lines += ["", f"Top {BRIDGES} bridges by betweenness (sampled, k=400, seed {SEED})", "rank\thandle\ttype\tbetweenness"]
    lines += [f"{i}\t@{h}\t{kind_of(h)}\t{b:.4f}" for i, (h, b) in enumerate(bridges.items(), start=1)]
    (HERE / "accounts_top_receivers_and_bridges.txt").write_text("\n".join(lines) + "\n")
    fig, ax = plt.subplots(figsize=(6.8, 4.4))
    x0, x1, bar = 0.0, 1.0, 0.03
    gap = total * 0.05
    sent_total = flows.groupby(level=0).sum().reindex(FLOW_SENDERS, fill_value=0)
    received_total = flows.groupby(level=1).sum().reindex(FLOW_RECEIVERS, fill_value=0)

    def stack(totals: pd.Series) -> dict[str, float]:
        """Top of each node, nodes stacked top-down with gaps and centred on the same height."""
        height = totals.sum() + gap * (len(totals) - 1)
        top, tops = (total + gap * (len(FLOW_RECEIVERS) - 1) + height) / 2, {}
        for name, value in totals.items():
            tops[name] = top
            top -= value + gap
        return tops

    left, right = stack(sent_total), stack(received_total)
    left_cursor, right_cursor = dict(left), dict(right)
    for source in FLOW_SENDERS:
        for target in FLOW_RECEIVERS:
            value = flows.get((source, target), 0)
            if not value:
                continue
            a, b = left_cursor[source], right_cursor[target]
            left_cursor[source], right_cursor[target] = a - value, b - value
            middle = (x0 + x1) / 2
            band = MplPath(
                [(x0 + bar, a), (middle, a), (middle, b), (x1, b), (x1, b - value), (middle, b - value),
                 (middle, a - value), (x0 + bar, a - value), (x0 + bar, a)],
                [MplPath.MOVETO, MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.LINETO,
                 MplPath.CURVE4, MplPath.CURVE4, MplPath.CURVE4, MplPath.CLOSEPOLY],
            )
            ax.add_patch(PathPatch(band, facecolor=ACCOUNT_COLORS[source], alpha=0.5, linewidth=0))
            if value >= 2000:
                ax.text(middle, (a + b) / 2 - value / 2, f"{value:,}", ha="center", va="center", fontsize=8.5, color=WHITE)
    for name, top in left.items():
        ax.add_patch(plt.Rectangle((x0, top - sent_total[name]), bar, max(sent_total[name], total * 0.004), color=ACCOUNT_COLORS[name]))
        ax.text(x0 - 0.02, top - sent_total[name] / 2, f"{name}\n{senders.get(name, 0):,} accounts send {sent_total[name]:,}",
                ha="right", va="center", fontsize=8.5)
    for name, top in right.items():
        ax.add_patch(plt.Rectangle((x1, top - received_total[name]), bar, max(received_total[name], total * 0.004), color=ACCOUNT_COLORS[name]))
        ax.text(x1 + bar + 0.02, top - received_total[name] / 2, f"{name}\nreceive {received_total[name]:,}",
                ha="left", va="center", fontsize=8.5)
    ax.text(x0 + bar / 2, total * 1.2, "Who replies or quotes", ha="center", fontsize=9.5, fontweight="bold")
    ax.text(x1 + bar / 2, total * 1.2, "Who receives it", ha="center", fontsize=9.5, fontweight="bold")
    ax.set_xlim(-0.75, 1.75)
    ax.set_ylim(-total * 0.02, total * 1.26)
    ax.axis("off")
    save(fig, "06_accounts_network")


def ai_top_words(merged: pd.DataFrame) -> None:
    """Share of AI-labelled photo and text posts that use each of the 15 most common words (post text plus text read
    from the photo). Prints how many of them also appear in the titles of protest fact checks."""
    ai = merged[(merged["ai_label"] == "ai_generated") & (merged["media_type"] != "video")]
    text = (ai["full_text"].fillna("") + " " + ai["media_ocr"].fillna("")).str.lower()
    text = text.str.replace(r"https?://\S+|@\w+", " ", regex=True)
    stopwords = set(STOPWORDS_ID.read_text().split()) | set(ENGLISH_STOP_WORDS) | EXTRA_STOPWORDS
    per_post = pd.Series([w for doc in text for w in set(WORD.findall(doc)) if w not in stopwords]).value_counts()
    top = (per_post.head(TOP_WORDS) / len(ai) * 100)[::-1]
    archive = load_archive(RUN)
    wave = archive[(archive["published_at"] >= WAVE_START) & (archive["published_at"] < WAVE_END)]
    protest = wave[wave["title"].str.lower().str.contains(PROTEST_TERMS, regex=True)]
    debunked = set(WORD.findall(" ".join(protest["title"].str.lower())))
    shared = [w for w in top.index if w in debunked]
    print(f"[words] {len(ai):,} AI-labelled photo and text posts; top words (% of posts) {top[::-1].round(1).to_dict()}; "
          f"{len(shared)} of {TOP_WORDS} also in protest fact-check titles")
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    bars = ax.barh(top.index, top.to_numpy(), color=ACCENT, height=0.7)
    for bar, value in zip(bars, top):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f" {value:.0f}%", va="center", fontsize=9)
    ax.tick_params(axis="y", length=0, labelsize=10.5)
    ax.set_xlabel("Share of AI-labelled posts using the word (%)")
    ax.set_xlim(0, top.max() * 1.15)
    save(fig, "07_ai_top_words")


DETECTORS = {
    "Text posts": {"XLM-RoBERTa": "text_ai_probability_multilingual_xlmr", "IndoBERT": "text_ai_probability_indobert",
                   "mmBERT": "text_ai_probability_german_academic_mmbert"},
    "Photo posts": {"Comm. Forensics": "image_ai_probability_community_forensics", "OpenFake": "image_ai_probability_openfake",
                    "ConvNeXt": "image_ai_probability_mkk_convnext"},
}
VENN_CENTRES = [(-0.6, 0.35), (0.6, 0.35), (0.0, -0.68)]  # detector 1 top left, 2 top right, 3 bottom
# Region label positions, keyed by which detectors vote AI (1 = votes AI at probability 0.5 or more).
VENN_LABELS = {"100": (-1.0, 0.6), "010": (1.0, 0.6), "001": (0.0, -1.2), "110": (0.0, 0.82), "101": (-0.56, -0.4),
               "011": (0.56, -0.4), "111": (0.0, 0.02)}


def detector_venn(merged: pd.DataFrame) -> None:
    """Per content type, how many scored posts each combination of the three detectors calls AI (probability 0.5 or
    more). Shaded regions are where two or three agree: only those posts count as AI-made."""
    posts = merged[merged["media_type"] != "video"]
    fig, axes = plt.subplots(1, 2, figsize=(11.0, 5.0))
    for ax, (kind, detectors) in zip(axes, DETECTORS.items()):
        scored = posts.dropna(subset=list(detectors.values()))
        votes = scored[list(detectors.values())] >= 0.5
        regions = votes.apply(lambda row: "".join("1" if vote else "0" for vote in row), axis=1).value_counts()
        agree = int((votes.sum(axis=1) >= 2).sum())
        print(f"[venn] {kind}: {len(scored)} scored; regions {regions.to_dict()}; two or more agree {agree}; "
              f"single-detector rates {votes.mean().round(3).to_dict()}")
        circles = [Circle(centre, 1.0) for centre in VENN_CENTRES]
        for i, j in ((0, 1), (0, 2), (1, 2)):  # shade each pairwise overlap: their union is "two or more agree"
            lens = ax.add_patch(Circle(VENN_CENTRES[i], 1.0, facecolor=ACCENT, edgecolor="none"))
            lens.set_clip_path(ax.add_patch(Circle(VENN_CENTRES[j], 1.0, facecolor="none", edgecolor="none")))
        for circle in circles:
            ax.add_patch(Circle(circle.center, 1.0, facecolor="none", edgecolor=WHITE, linewidth=1.4))
        for key, (x, y) in VENN_LABELS.items():
            shaded = key.count("1") >= 2
            ax.text(x, y, f"{regions.get(key, 0):,}", ha="center", va="center", fontsize=15 if shaded else 14,
                    fontweight="bold" if shaded else "normal", color="#000000" if shaded else WHITE)
        for (name, column), (x, y) in zip(detectors.items(), [(-1.25, 1.45), (1.25, 1.45), (0.0, -1.95)]):
            ax.text(x, y, f"{name}\n{votes[column].mean():.1%}", ha="center", va="center", fontsize=12.5, color=WHITE,
                    linespacing=1.25)
        ax.set_title(f"{kind}, {len(scored):,} scored\n{agree:,} count as AI-made", fontsize=14, color=WHITE, linespacing=1.4)
        ax.set_xlim(-2.0, 2.0)
        ax.set_ylim(-2.25, 1.8)
        ax.set_aspect("equal")
        ax.axis("off")
    save(fig, "06_detector_venn")


if __name__ == "__main__":
    merged = pd.read_parquet(RUN / "layer3_analyze" / "merge.parquet")
    yearly_fact_checks()
    topics_by_insight()
    movement_volume()
    export_platforms()
    export_timeline()
    protest_fact_checks()
    accounts_network(merged)
    ai_top_words(merged)
    detector_venn(merged)
