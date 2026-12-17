"""
Build a blank sheet for labelling 50 of the 300 test headlines a second time.

Comparing the two rounds shows how consistent the annotator is (Cohen's kappa). The second
round is only used for that: the original labels stay the reference for scoring the models.
The sheet contains no earlier labels and no model labels.

Run:  python 07_make_relabel_sheet.py   (refuses to overwrite an existing sheet)
"""
import pandas as pd
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font
from openpyxl.worksheet.datavalidation import DataValidation

import config as C

# Left out because their labels were discussed after the first round, so they are no longer blind.
DISCUSSED = ["h00137", "h00186", "h00268", "h00281", "h00161"]


def main():
    if C.RELABEL_XLSX.exists():
        raise SystemExit(f"{C.RELABEL_XLSX.name} already exists. Not overwriting it.")
    sample = pd.read_csv(C.SAMPLE_CSV)
    pool = sample[(sample["split"] == "test") & ~sample["id"].isin(DISCUSSED)]
    rows = pool.sample(C.N_RELABEL, random_state=C.SEED)            # random choice, random order

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    ws.append(["id", "ticker", "headline", "label", "notes"])
    for r in rows.itertuples():
        ws.append([r.id, r.ticker, r.title, None, None])
    for cell in ws[1]:
        cell.font = Font(bold=True)
    for col, width in zip("ABCDE", [9, 8, 90, 12, 25]):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2, min_col=3, max_col=3):
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"
    dropdown = DataValidation(type="list", formula1='"' + ",".join(C.LABELS) + '"', allow_blank=True,
                              showErrorMessage=True, errorTitle="Invalid label",
                              error="Choose positive, neutral or negative")
    ws.add_data_validation(dropdown)
    dropdown.add(f"D2:D{len(rows) + 1}")

    # Same guidelines as in the first round
    guide = wb.create_sheet("guidelines")
    for row in load_workbook(C.TEST_SHEET_XLSX)["guidelines"].iter_rows(values_only=True):
        guide.append(row)
    guide.column_dimensions["A"].width = 12
    guide.column_dimensions["B"].width = 110
    for row in guide.iter_rows():
        row[0].font = Font(bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")

    wb.save(C.RELABEL_XLSX)
    print(f"Saved {C.RELABEL_XLSX} with {len(rows)} headlines")


if __name__ == "__main__":
    main()
