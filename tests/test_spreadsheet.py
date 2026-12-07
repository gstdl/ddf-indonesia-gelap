from io import BytesIO

import pandas as pd
from openpyxl import load_workbook

from pipeline.spreadsheet import CODING_SHEET, INSTRUCTIONS_SHEET, read_coding_xlsx, spreadsheet_xlsx

GUIDE = [
    ("in_scope", ["yes", "no", "unclear"], "**yes** if the post is about the protests."),
    ("notes", None, "Anything else."),
]
INSTRUCTIONS = [("Before you start", ["Code alone.", "=Read the Guide."]), ("After", ["Compare."])]


def test_coding_workbook_round_trips_text_and_lists_codes():
    rows = pd.DataFrame({
        "sample_id": [1, 2],
        "month": pd.PeriodIndex(["2025-08", "2025-09"], freq="M"),
        "Full Text": ["=HYPERLINK(\"http://x\")", "biasa saja"],
        "in_scope": ["", ""],
        "notes": ["", ""],
    })
    contents = spreadsheet_xlsx(rows, GUIDE, INSTRUCTIONS)

    workbook = load_workbook(BytesIO(contents))
    assert workbook.sheetnames[0] == INSTRUCTIONS_SHEET  # opens on the instructions
    instructions = [row for row in workbook[INSTRUCTIONS_SHEET].iter_rows(values_only=True) if any(row)]
    assert instructions == [
        (None, "Before you start"), (1, "Code alone."), (2, "=Read the Guide."), (None, "After"), (3, "Compare."),
    ]
    sheet = workbook[CODING_SHEET]
    assert sheet["C2"].data_type == "s"  # stays text, never a formula
    (validation,) = sheet.data_validations.dataValidation
    assert validation.formula1 == '"yes,no,unclear"'
    assert str(validation.sqref) == "D2:D3"

    coded = read_coding_xlsx(contents)
    assert coded["sample_id"].tolist() == ["1", "2"]
    assert coded["Full Text"].tolist() == ["=HYPERLINK(\"http://x\")", "biasa saja"]
    assert coded["in_scope"].tolist() == ["", ""]  # blanks read as "", which the agreement check reports
