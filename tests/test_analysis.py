import pandas as pd

from pipeline.layer3_analyze.analysis import rq1b_monetization


def test_rq1b_monetization_groups_accounts_by_their_strongest_hoax_post():
    # Account a posted one AI hoax candidate among ordinary posts, so it is an ai_hoax spreader; its paid badge and
    # monetized link each show on only one post but still count for the account.
    merged = pd.DataFrame({
        "author": ["a", "a", "a", "b", "c"],
        "hoax_label": ["manual_review", "hoax", "hoax", "hoax", "manual_review"],
        "ai_label": ["authentic", "ai_generated", "uncertain", "authentic", "ai_generated"],
        "buzzer_label": ["buzzer", "buzzer", "buzzer", "organic", "organic"],
        "Author Verified Type": [None, "blue", None, "business", None],
        "monetization_flag": [True, False, False, False, False],
        "traction_score": [0.2, 0.4, 0.6, 1.0, 0.0],
        "follower_growth": [10, 10, 10, 0, 5],
    })
    table = rq1b_monetization.run(merged)
    assert table[["spreader_group", "buzzer_label", "authors"]].values.tolist() == [
        ["ai_hoax", "buzzer", 1],
        ["other_hoax", "organic", 1],
        ["not_hoax", "organic", 1],
    ]
    ai_hoax = table.iloc[0]
    assert (ai_hoax["paid_share"], ai_hoax["monetized_link_share"]) == (1.0, 1.0)
    assert round(ai_hoax["traction_score"], 6) == 0.4
    # "business" is a checkmark organisations get, not the paid X Premium one.
    assert table.iloc[1]["paid_share"] == 0.0
