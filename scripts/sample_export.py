"""Write a seeded random sample of a Brandwatch export's X posts, in the same CSV layout export.py reads.

Run: PYTHONPATH=. uv run python scripts/sample_export.py <export.csv> <share> <out.csv>
e.g. PYTHONPATH=. uv run python scripts/sample_export.py data/raw/brandwatch_export_indonesia_gelap.csv 0.25 \
         data/raw/brandwatch_export_indonesia_gelap_sample25pct.csv
Only X posts are kept (x_only drops every other source anyway). Values are copied as text, unchanged.
"""

import sys
from pathlib import Path

import pandas as pd

from pipeline.layer1_prepare.export import HEADER_ROW
from pipeline.layer1_prepare.x_only import is_x_post

# Fixed seed, so the same export and share always give the same sample.
SEED = 20251225


def main(export: Path, share: float, out: Path) -> None:
    if not 0 < share < 1:
        raise ValueError(f"share must be between 0 and 1, got {share}")
    # The report metadata lines and the blank line before the column header, kept verbatim.
    with export.open(encoding="utf-8-sig") as file:
        preamble = [next(file) for _ in range(HEADER_ROW + 1)]
    rows = pd.read_csv(export, header=HEADER_ROW, dtype=str, keep_default_na=False)
    x_rows = rows[rows["Url"].map(is_x_post)]
    sample = x_rows.sample(frac=share, random_state=SEED).sort_index()
    with out.open("w", encoding="utf-8", newline="") as file:
        file.writelines(preamble)
        sample.to_csv(file, index=False)
    print(f"wrote {out}: {len(sample):,} of {len(x_rows):,} X posts ({share:.0%}, seed {SEED})")


if __name__ == "__main__":
    main(Path(sys.argv[1]), float(sys.argv[2]), Path(sys.argv[3]))
