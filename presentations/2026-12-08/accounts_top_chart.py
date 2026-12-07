"""Charts of accounts_top_receivers_and_bridges.txt: ranked bars, and the reply/quote network around those accounts.

Run from the repo root: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-08/accounts_top_chart.py
Writes next to this file:
- accounts_top_receivers_and_bridges.png: the two ranked tables of the text file charts.py writes.
- accounts_top_network.png: the named accounts (top receivers and bridges), the replies and quotes among them, and
  the accounts that reply to or quote at least CONNECTOR_MIN of them. Rebuilt from the merged export
  (data/full_export/layer3_analyze/merge.parquet) with charts.py's edge and account-type rules. Drawn for the deck's
  slide: wide, no title or subtitle (the slide carries them).
Shows handles: the account types are automated labels, not verified, so both charts say so.
"""

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from charts import ACCOUNT_COLORS, HERE, MUTED, RUN, SEED, WHITE, account_types, monetising_posts, reply_quote_edges, save

SOURCE = HERE / "accounts_top_receivers_and_bridges.txt"
# An unnamed account is drawn when it replies to or quotes at least this many named accounts (139 accounts at 3).
CONNECTOR_MIN = 3
SUBTITLE = ("X export, 1 Aug to 31 Oct 2025: 22,747 replies and quotes among 17,568 accounts. "
            "Account types are automated labels, not verified.")


def tables() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The two tab-separated tables in SOURCE, each starting at its 'rank' header line."""
    lines = SOURCE.read_text().splitlines()
    starts = [i for i, line in enumerate(lines) if line.startswith("rank\t")]
    parsed = []
    for start in starts:
        block = []
        for line in lines[start:]:
            if not line:
                break
            block.append(line.split("\t"))
        parsed.append(pd.DataFrame(block[1:], columns=block[0]))
    receivers, bridges = parsed
    receivers["received"] = receivers["received"].str.replace(",", "").astype(int)
    bridges["betweenness"] = bridges["betweenness"].astype(float)
    return receivers, bridges


def ranked_bars(ax, table: pd.DataFrame, value: str, title: str, label) -> None:
    rows = table.iloc[::-1]
    bars = ax.barh(rows["handle"], rows[value], color=rows["type"].map(ACCOUNT_COLORS), height=0.7)
    for bar, v in zip(bars, rows[value]):
        ax.text(bar.get_width(), bar.get_y() + bar.get_height() / 2, f"  {label(v)}", va="center", fontsize=9)
    ax.set_title(title, loc="left", fontsize=11, color=WHITE)
    ax.tick_params(axis="y", length=0, labelsize=9)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8)
    ax.set_xlim(0, rows[value].max() * 1.22)


def bars(receivers: pd.DataFrame, bridges: pd.DataFrame) -> None:
    print(receivers.to_string(index=False), bridges.to_string(index=False), sep="\n\n")
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 6.2), gridspec_kw={"width_ratios": [1, 1]})
    ranked_bars(left, receivers, "received", "Top 10 by replies and quotes received", lambda v: f"{v:,}")
    left.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ranked_bars(right, bridges, "betweenness", "Top 20 bridges by betweenness (sampled, k=400)", lambda v: f"{v:.3f}")
    types = [t for t in ACCOUNT_COLORS if t in set(receivers["type"]) | set(bridges["type"])]
    fig.legend(handles=[Patch(color=ACCOUNT_COLORS[t], label=t) for t in types], loc="lower center", ncol=len(types),
               fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("@kompascom draws 18% of all replies and quotes; buzzer-flagged accounts show up only as bridges",
                 x=0.01, ha="left", fontsize=14, fontweight="bold", color=WHITE)
    fig.text(0.01, 0.925, SUBTITLE, fontsize=9, color=MUTED)
    fig.subplots_adjust(top=0.85)
    save(fig, "accounts_top_receivers_and_bridges")


def network(named: set[str]) -> None:
    """Named accounts and the accounts that tie to CONNECTOR_MIN or more of them; spring layout, seeded."""
    merged = pd.read_parquet(RUN / "layer3_analyze" / "merge.parquet")
    types = account_types(merged, monetising_posts(merged).any(axis=1))
    kind_of = lambda handle: types.get(handle, "Outside the export")  # noqa: E731
    edges = reply_quote_edges(merged)
    received = edges.groupby("target")["weight"].sum()
    touching = edges[edges["source"].isin(named) | edges["target"].isin(named)]
    ends = pd.concat([touching[["source", "target"]].set_axis(["other", "named"], axis=1),
                      touching[["target", "source"]].set_axis(["other", "named"], axis=1)])
    ends = ends[~ends["other"].isin(named) & ends["named"].isin(named)]
    reach = ends.groupby("other")["named"].nunique()
    connectors = set(reach[reach >= CONNECTOR_MIN].index)
    shown = edges[edges["source"].isin(named | connectors) & edges["target"].isin(named | connectors)]
    among_named = shown[shown["source"].isin(named) & shown["target"].isin(named)]
    hubs_hit = among_named.groupby("source")["target"].nunique()
    print(f"[network] {len(named)} named, {len(connectors)} connectors (types "
          f"{pd.Series([kind_of(h) for h in connectors]).value_counts().to_dict()}), {len(shown)} ties drawn")
    print(f"[network] named accounts each named account replies to or quotes: {hubs_hit.sort_values().to_dict()}")

    graph = nx.Graph()
    graph.add_nodes_from(sorted(named | connectors))  # sorted: set order varies per run, the layout must not
    graph.add_weighted_edges_from(shown[["source", "target", "weight"]].itertuples(index=False))
    # Named accounts on two rings: those that reply to or quote other named accounts inside, the rest outside,
    # ordered by type then replies received. Connectors settle around them by a seeded spring layout.
    order = lambda handles: sorted(handles, key=lambda h: (list(ACCOUNT_COLORS).index(kind_of(h)), -received.get(h, 0), h))  # noqa: E731
    senders = order(set(hubs_hit.index))
    rings = nx.shell_layout(graph.subgraph(named), nlist=[senders, order(named - set(senders))], scale=1.0)
    fixed = {h: p * (0.45 if h in senders else 1.0) / np.linalg.norm(p) for h, p in rings.items()}
    position = nx.spring_layout(graph, pos=fixed, fixed=list(named), weight="weight", k=0.15, iterations=200, seed=SEED)
    fig, ax = plt.subplots(figsize=(12.4, 5.3))
    background = shown[~(shown["source"].isin(named) & shown["target"].isin(named))]
    for source, target, weight in background.itertuples(index=False):
        ax.plot(*zip(position[source], position[target]), color=MUTED, alpha=0.12, linewidth=0.5, zorder=1)
    for source, target, weight in among_named.itertuples(index=False):
        ax.plot(*zip(position[source], position[target]), color=ACCOUNT_COLORS[kind_of(source)], alpha=0.7,
                linewidth=0.6 + np.log1p(weight), zorder=2)
    others = sorted(connectors)
    ax.scatter([position[h][0] for h in others], [position[h][1] for h in others], s=10, alpha=0.6, zorder=3,
               color=[ACCOUNT_COLORS[kind_of(h)] for h in others], linewidths=0)
    for handle in sorted(named):
        x, y = position[handle]
        ax.scatter(x, y, s=60 + 8 * np.sqrt(received.get(handle, 0)), color=ACCOUNT_COLORS[kind_of(handle)],
                   edgecolors=WHITE, linewidths=0.8, zorder=4)
        direction = np.array([x, y]) / np.hypot(x, y)
        ax.annotate(f"@{handle}", (x, y), xytext=tuple(direction * 12), textcoords="offset points", va="center",
                    ha="left" if x > 0.05 else "right" if x < -0.05 else "center", fontsize=10.5, color=WHITE, zorder=5)
    ax.axis("off")
    present = {kind_of(h) for h in named | connectors}
    ax.legend(handles=[Patch(color=ACCOUNT_COLORS[t], label=t) for t in ACCOUNT_COLORS if t in present],
              loc="upper center", ncol=len(present), fontsize=11, bbox_to_anchor=(0.5, -0.01), frameon=False)
    save(fig, "accounts_top_network")


def main() -> None:
    receivers, bridges = tables()
    bars(receivers, bridges)
    network(set(pd.concat([receivers["handle"], bridges["handle"]]).str.lstrip("@")))


if __name__ == "__main__":
    main()
