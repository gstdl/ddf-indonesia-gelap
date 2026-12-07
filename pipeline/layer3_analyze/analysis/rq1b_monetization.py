"""Box (RQ1b, H2): Do spreaders seek traction to monetize? Compare AI hoax spreaders with other accounts.

An account's spreader_group is the strongest hoax group among its posts (see layer3_analyze.hoax_group):
"ai_hoax" if it posted an AI hoax candidate, else "other_hoax" if it posted a hoax, else "not_hoax".

Output: evidence on traction-seeking, one row per spreader_group x buzzer_label (the RQ1b H1 breakdown). Columns:
    spreader_group, buzzer_label, authors
    paid_share            share of accounts shown with X's paid "blue" checkmark on any post (Brandwatch
                          "Author Verified Type"); X Premium is a requirement for X's creator revenue sharing
    monetized_link_share  share of accounts with a post linking to a tipping or shop domain (monetization_flag)
    traction_score        mean over accounts of each account's mean traction_score (engagement / reach)
    follower_growth       median over accounts of follower_growth (followers gained within the export)
"""

import pandas as pd

from pipeline.layer3_analyze.hoax_group import HOAX_GROUPS, hoax_group

PAID_VERIFIED_TYPE = "blue"  # Brandwatch "Author Verified Type" of an X Premium checkmark
BUZZER_LABELS = ["buzzer", "uncertain", "organic"]


def run(merged: pd.DataFrame) -> pd.DataFrame:
    posts = merged.assign(
        group_rank=hoax_group(merged).map({group: rank for rank, group in enumerate(HOAX_GROUPS)}),
        paid=merged["Author Verified Type"].eq(PAID_VERIFIED_TYPE),
        monetized=merged["monetization_flag"].astype(bool),
    )
    # buzzer_label and follower_growth are account-level already, so every post of an account carries the same value.
    accounts = posts.groupby("author").agg(
        group_rank=("group_rank", "min"),
        buzzer_label=("buzzer_label", "first"),
        paid=("paid", "any"),
        monetized=("monetized", "any"),
        traction_score=("traction_score", "mean"),
        follower_growth=("follower_growth", "first"),
    )
    accounts["spreader_group"] = pd.Categorical([HOAX_GROUPS[rank] for rank in accounts["group_rank"]], HOAX_GROUPS)
    accounts["buzzer_label"] = pd.Categorical(accounts["buzzer_label"], BUZZER_LABELS)
    table = accounts.groupby(["spreader_group", "buzzer_label"], observed=True).agg(
        authors=("paid", "size"),
        paid_share=("paid", "mean"),
        monetized_link_share=("monetized", "mean"),
        traction_score=("traction_score", "mean"),
        follower_growth=("follower_growth", "median"),
    )
    table = table.reset_index().sort_values(["spreader_group", "buzzer_label"], ignore_index=True)
    return table.astype({"spreader_group": "str", "buzzer_label": "str"})
