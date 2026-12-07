"""Shared helper: CSV and Excel downloads that are safe to open in spreadsheet apps."""

import re
from io import BytesIO
from numbers import Number

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

# A cell starting with =, +, -, @ or a control character can run as a formula (CSV injection).
FORMULA_START = r"^([\t\r\n]|\s*[=+\-@])"


def spreadsheet_csv(rows: pd.DataFrame) -> bytes:
    """UTF-8 CSV of `rows`; text cells that a spreadsheet would read as a formula get a leading apostrophe."""
    safe = rows.copy()
    for column in safe.select_dtypes(include=["str", "object"]).columns:
        safe[column] = safe[column].str.replace(FORMULA_START, r"'\1", regex=True)
    return safe.to_csv(index=False).encode("utf-8")


CODING_SHEET = "Coding"
GUIDE_SHEET = "Guide"
INSTRUCTIONS_SHEET = "Instructions"
COLUMN_WIDTH = 40  # characters, for text columns of the coding sheet


def spreadsheet_xlsx(
    rows: pd.DataFrame,
    guide: list[tuple[str, list[str] | None, str]],
    instructions: list[tuple[str, list[str]]],
) -> bytes:
    """Excel workbook of `rows` to code by hand.

    Sheet INSTRUCTIONS_SHEET, shown first, lists each (heading, steps) section of `instructions`, steps numbered
    across sections. Sheet CODING_SHEET holds `rows`; each guide column with fixed codes gets a drop-down list of
    exactly those codes. Sheet GUIDE_SHEET lists each guide column, its codes and its rule (markdown emphasis
    removed). Every cell is written as a value, so no text cell can run as a formula.
    """
    workbook = Workbook()
    instructions_sheet = workbook.active
    instructions_sheet.title = INSTRUCTIONS_SHEET
    instructions_sheet.column_dimensions["A"].width = 4
    instructions_sheet.column_dimensions["B"].width = 110
    number = 0
    for heading, steps in instructions:
        instructions_sheet.append([None, heading])
        instructions_sheet.cell(row=instructions_sheet.max_row, column=2).font = Font(bold=True)
        for step in steps:
            number += 1
            instructions_sheet.append([number, step])
        instructions_sheet.append([])
    for row in instructions_sheet.iter_rows():
        for cell in row:
            if isinstance(cell.value, str):
                cell.data_type = "s"
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    sheet = workbook.create_sheet(CODING_SHEET)
    sheet.append(list(rows.columns))
    for values in rows.itertuples(index=False):
        sheet.append(["" if pd.isna(value) else value if isinstance(value, Number) else str(value) for value in values])
    for row in sheet.iter_rows(min_row=2):
        for cell in row:
            if isinstance(cell.value, str):
                cell.data_type = "s"  # openpyxl would store a leading "=" as a formula
                cell.alignment = Alignment(wrap_text=True, vertical="top")
    for cell in sheet[1]:
        cell.font = Font(bold=True)
        sheet.column_dimensions[cell.column_letter].width = COLUMN_WIDTH
    sheet.freeze_panes = "B2"
    columns = list(rows.columns)
    for column, codes, _ in guide:
        if not codes:
            continue
        if any("," in code for code in codes):
            raise ValueError(f"codes for {column} contain a comma, which an Excel list cannot hold")
        letter = sheet.cell(row=1, column=columns.index(column) + 1).column_letter
        validation = DataValidation(type="list", formula1='"' + ",".join(codes) + '"', allow_blank=True)
        validation.error = f"Use one of the {column} codes on the {GUIDE_SHEET} sheet."
        validation.add(f"{letter}2:{letter}{len(rows) + 1}")
        sheet.add_data_validation(validation)

    guide_sheet = workbook.create_sheet(GUIDE_SHEET)
    guide_sheet.append(["column", "codes", "rule"])
    for column, codes, rule in guide:
        guide_sheet.append([column, " / ".join(codes) if codes else "free text", re.sub(r"\*\*|`", "", rule)])
    for cell in guide_sheet[1]:
        cell.font = Font(bold=True)
    for letter, width in zip("ABC", (24, 40, 100), strict=True):
        guide_sheet.column_dimensions[letter].width = width
    for row in guide_sheet.iter_rows(min_row=2):
        for cell in row:
            cell.data_type = "s"
            cell.alignment = Alignment(wrap_text=True, vertical="top")

    buffer = BytesIO()
    workbook.save(buffer)
    return buffer.getvalue()


def read_coding_xlsx(contents: bytes) -> pd.DataFrame:
    """The CODING_SHEET of a workbook written by spreadsheet_xlsx, every cell as text, blanks as ""."""
    return pd.read_excel(BytesIO(contents), sheet_name=CODING_SHEET, dtype=str, keep_default_na=False)
