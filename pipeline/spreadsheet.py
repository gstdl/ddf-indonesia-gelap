"""Shared helper: CSV downloads that are safe to open in spreadsheet apps."""

import pandas as pd

# A cell starting with =, +, -, @ or a control character can run as a formula (CSV injection).
FORMULA_START = r"^([\t\r\n]|\s*[=+\-@])"


def spreadsheet_csv(rows: pd.DataFrame) -> bytes:
    """UTF-8 CSV of `rows`; text cells that a spreadsheet would read as a formula get a leading apostrophe."""
    safe = rows.copy()
    for column in safe.select_dtypes(include=["str", "object"]).columns:
        safe[column] = safe[column].str.replace(FORMULA_START, r"'\1", regex=True)
    return safe.to_csv(index=False).encode("utf-8")
