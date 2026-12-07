"""Box (RQ1c): Narrative distribution; compare the narratives of AI hoax candidates with other hoaxes, over time.

Output: narrative typology, one row per week x narrative_theme x hoax_group (see layer3_analyze.hoax_group).
Columns: week (Monday of the UTC week), narrative_theme, hoax_group, posts, authors.
Traction and monetization are RQ1b (H2), in rq1b_monetization.
"""

import pandas as pd

from pipeline.layer3_analyze.hoax_group import hoax_group

KEYS = ["week", "narrative_theme", "hoax_group"]


def run(merged: pd.DataFrame) -> pd.DataFrame:
    utc = merged["created_at"].dt.tz_convert("UTC").dt.tz_localize(None)
    posts = merged.assign(week=utc.dt.to_period("W-SUN").dt.start_time.dt.date, hoax_group=hoax_group(merged))
    table = posts.groupby(KEYS).agg(posts=("post_id", "size"), authors=("author", "nunique"))
    return table.reset_index().sort_values(KEYS, ignore_index=True)
