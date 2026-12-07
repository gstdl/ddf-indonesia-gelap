"""Shared helper: each post's hoax group, the comparison the RQ1b and RQ1c analyses make.

    ai_hoax      hoax_label "hoax" and ai_label "ai_generated" (an AI hoax candidate)
    other_hoax   hoax_label "hoax" with any other ai_label
    not_hoax     every other post (hoax_label "manual_review")
"""

import numpy as np
import pandas as pd

# Strongest first: an account's group is the first one any of its posts falls in.
HOAX_GROUPS = ["ai_hoax", "other_hoax", "not_hoax"]


def hoax_group(posts: pd.DataFrame) -> pd.Series:
    """Hoax group per post, from the merged hoax_label and ai_label columns."""
    hoax = posts["hoax_label"] == "hoax"
    ai_generated = posts["ai_label"] == "ai_generated"
    return pd.Series(np.select([hoax & ai_generated, hoax], HOAX_GROUPS[:2], HOAX_GROUPS[2]), index=posts.index)
