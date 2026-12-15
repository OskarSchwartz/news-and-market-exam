"""
Step 2: build the Excel sheet you use to hand-label the 300 test headlines.

The sheet shows only the headline and ticker (no date, no model labels), so your
labels are blind to the other models and to what the stock did next. The label
column has a dropdown so typos can't sneak in. A second tab holds the guidelines.

Run:  python src/02_make_labelling_sheet.py
Then: fill in column D, save, and keep the file in data/processed/.
"""
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.worksheet.datavalidation import DataValidation

import config as C

GUIDELINES = [
    ("Question", "If you held this stock, is the headline good, bad or neither for its price?"),
    ("positive", "Good news for THIS ticker: earnings beat, upgrade, raised guidance, new contract, "
                 "approval, buyback, listed as a 'stock to buy', price reported as rising."),
    ("negative", "Bad news for THIS ticker: miss, downgrade, cut guidance, lawsuit, recall, "
                 "investigation, layoffs from weakness, listed as 'stock to avoid', price reported as falling."),
    ("neutral",  "No clear direction: factual notices (dividend declared as usual, conference call scheduled), "
                 "questions ('Is X a buy?'), mixed news, or news mainly about another company."),
    ("Rule 1", "Judge only the headline. Do not look up the story or the price."),
    ("Rule 2", "If torn between neutral and a direction, choose neutral."),
    ("Rule 3", "Market recaps ('X shares up 5%') follow the reported move. Flag them in notes with 'recap' "
               "(they describe returns that already happened, useful to discuss in the paper)."),
    ("Rule 4", "Label in one or two sittings and do not change earlier labels after seeing model output."),
]


def main():
    sample = pd.read_csv(C.SAMPLE_CSV)
    test = sample[sample["split"] == "test"].reset_index(drop=True)

    wb = Workbook()
    ws = wb.active
    ws.title = "labels"
    headers = ["id", "ticker", "headline", "label", "notes"]
    ws.append(headers)
    for _, r in test.iterrows():
        ws.append([r["id"], r["ticker"], r["title"], None, None])

    head_fill = PatternFill("solid", fgColor="DDE3EA")
    for cell in ws[1]:
        cell.font = Font(bold=True)
        cell.fill = head_fill
    for col, width in zip("ABCDE", [9, 8, 90, 12, 25]):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows(min_row=2, min_col=3, max_col=3):
        row[0].alignment = Alignment(wrap_text=True, vertical="top")
    ws.freeze_panes = "A2"

    dv = DataValidation(type="list", formula1='"' + ",".join(C.LABELS) + '"', allow_blank=True,
                        showErrorMessage=True, errorTitle="Invalid label",
                        error="Choose positive, neutral or negative")
    ws.add_data_validation(dv)
    dv.add(f"D2:D{len(test) + 1}")

    # Progress counter
    ws["G1"], ws["G2"] = "labelled", f'=COUNTA(D2:D{len(test) + 1})'
    ws["H1"], ws["H2"] = "of", len(test)
    ws["G1"].font = ws["H1"].font = Font(bold=True)

    g = wb.create_sheet("guidelines")
    g.append(["", "How to label"])
    for k, v in GUIDELINES:
        g.append([k, v])
    g.column_dimensions["A"].width = 12
    g.column_dimensions["B"].width = 110
    for row in g.iter_rows():
        row[0].font = Font(bold=True)
        row[1].alignment = Alignment(wrap_text=True, vertical="top")

    wb.save(C.TEST_SHEET_XLSX)
    print(f"Saved {C.TEST_SHEET_XLSX} with {len(test)} headlines to label")


if __name__ == "__main__":
    main()
