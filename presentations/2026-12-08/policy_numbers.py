"""Prints the figures drawn on the recommendations slide (slide 10) and the gaps slide (slide 9).

Media availability: every X photo or video post (Brandwatch "Subtype"), by whether download_media could fetch its
first media file ("still on X"), the link answered 403/404/410 ("removed by X"), or the export lists no media link.
Reach: share of posts and of Brandwatch's reach estimate written by verified accounts (any "Author Verified Type").
Hashtag sellers: unverified accounts with a post matching each charts.MONETISING kind (an account can match several).
Run from the repo root: PYTHONPATH=. uv run --with matplotlib python presentations/2026-12-08/policy_numbers.py
"""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from charts import monetising_posts  # noqa: E402
from pipeline.layer1_prepare.download_media import first_media_url

RUN = "data/full_export"


def main() -> None:
    media = pd.read_parquet(f"{RUN}/layer1_prepare/download_media.parquet", columns=["brandwatch_media_type", "media_type", "media_urls"])
    media = media[media["brandwatch_media_type"].notna()]
    media["state"] = ["still on X" if kind != "text" else "no media link in export" if first_media_url(urls) is None else "removed by X"
                      for kind, urls in zip(media["media_type"], media["media_urls"])]
    counts = pd.crosstab(media["brandwatch_media_type"], media["state"])
    print(counts.assign(total=counts.sum(axis=1)).to_string())
    print((counts.div(counts.sum(axis=1), axis=0) * 100).round(1).to_string())
    merged = pd.read_parquet(f"{RUN}/layer3_analyze/merge.parquet", columns=["author", "Author Verified Type", "reach", "full_text", "expanded_urls"])
    verified = merged["Author Verified Type"].notna()
    reach = merged["reach"].fillna(0)
    print(f"verified accounts {merged.loc[verified, 'author'].str.lower().nunique()}; "
          f"share of posts {verified.mean():.1%}; share of reach {reach[verified].sum() / reach.sum():.1%}")
    flags = monetising_posts(merged)
    sellers = {kind: merged.loc[flags[kind] & ~verified, "author"].str.lower().nunique() for kind in flags}
    print(f"unverified hashtag sellers {merged.loc[flags.any(axis=1) & ~verified, 'author'].str.lower().nunique()}: {sellers}")


if __name__ == "__main__":
    main()
