"""Backup for slide 8: how many replies in the X export answer another reply, who is talking, and how long chains run.

A reply's parent is the status id in its reply-to link. When the parent is in the export we know its kind (original,
quote or reply) and follow it up the chain while it is itself a reply, keeping the posts already visited so a loop stops
the walk. When the parent is outside the export its kind is unknown; leading @handles are checked as a proxy and
reported, not used, because they separate replies to replies from replies to originals poorly.
Each reply to a reply is also typed by its two accounts: the same account (a self-thread), Grok on either side, or two
different accounts.
Run from the repo root: uv run python presentations/2026-12-08/reply_chains.py
Prints every number the backup slide shows.
"""

import re

import pandas as pd

POSTS = "data/full_export/layer1_prepare/x_only.parquet"


def chain_length(post_id: str, kind_of: dict, parent_of: dict) -> tuple[int, bool]:
    """Replies in a row ending at this reply, counted up the chain inside the export; True if a loop was hit."""
    seen, length, current = set(), 0, post_id
    while kind_of.get(current) == "REPLY" and isinstance(parent_of.get(current), str):
        if current in seen:
            return length, True
        seen.add(current)
        current = parent_of[current]
        length += 1
    return length, False


def main() -> None:
    posts = pd.read_parquet(POSTS, columns=["post_id", "engagement_type", "reply_to_url", "full_text", "author"])
    posts["kind"] = posts["engagement_type"].fillna("ORIGINAL")
    posts["parent"] = posts["reply_to_url"].str.extract(r"/status(?:es)?/(\d+)")[0]
    kind_of = dict(zip(posts["post_id"], posts["kind"]))
    parent_of = dict(zip(posts["post_id"], posts["parent"]))
    replies = posts[posts["kind"] == "REPLY"].copy()
    replies["parent_kind"] = replies["parent"].map(kind_of)
    replies.loc[replies["parent"].notna() & replies["parent_kind"].isna(), "parent_kind"] = "outside the export"
    replies["parent_kind"] = replies["parent_kind"].fillna("no parent link")
    print(f"replies {len(replies)}; by parent: {replies['parent_kind'].value_counts().to_dict()}")
    walks = [chain_length(post_id, kind_of, parent_of) for post_id in replies["post_id"]]
    replies["chain"] = [length for length, _ in walks]
    print(f"loops found {sum(loop for _, loop in walks)}; longest chain {replies['chain'].max()}")
    to_reply = replies[replies["parent_kind"] == "REPLY"].copy()
    print(f"replies to replies {len(to_reply)}; chain lengths {to_reply['chain'].value_counts().sort_index().to_dict()}")
    author = to_reply["author"].str.lower()
    parent_author = to_reply["reply_to_url"].str.extract(r"\.com/([^/]+)/status")[0].str.lower()
    to_reply["who"] = "two different accounts"
    to_reply.loc[(author == "grok") | (parent_author == "grok"), "who"] = "conversation with Grok"
    to_reply.loc[author == parent_author, "who"] = "same account (self-thread)"
    print(f"replies to replies by who is talking: {to_reply['who'].value_counts().to_dict()}")
    replies["leading"] = replies["full_text"].fillna("").map(lambda text: len(re.match(r"^(?:\s*@\w+)*", text).group(0).split()))
    for kind in ("REPLY", "ORIGINAL"):
        known = replies[replies["parent_kind"] == kind]
        print(f"parent {kind}: {(known['leading'] >= 2).mean():.1%} start with two or more @handles")


if __name__ == "__main__":
    main()
