"""Box: CekFakta.

Output: CekFakta fact-checks. Columns: claim_text, source_url, published_at. Like every fact-check source, each
item counts as a known hoax.

Not built: from this machine cekfakta.com and old.cekfakta.com time out, so the scraper can neither be
written against real pages nor verified. Commented out in main.py until reachable.
"""

import pandas as pd


def run() -> pd.DataFrame:
    raise NotImplementedError("Box: CekFakta (cekfakta.com and old.cekfakta.com time out)")
