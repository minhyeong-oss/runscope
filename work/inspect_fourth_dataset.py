from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl


SOURCE = Path(
    "../"
    "Data for Initial contact and toe off event identification for treadmill running at different speeds/"
    "All Subjects All Speeds Combined Data File.xlsx"
)


def normalized(value):
    if value is None:
        return None
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return value


wb_formula = openpyxl.load_workbook(SOURCE, read_only=False, data_only=False)
wb_values = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)

report = {
    "source": str(SOURCE),
    "sheetnames": wb_formula.sheetnames,
    "defined_names": sorted(str(x) for x in wb_formula.defined_names),
    "sheets": {},
}

for sheet_name in wb_formula.sheetnames:
    ws = wb_formula[sheet_name]
    wsv = wb_values[sheet_name]
    formula_count = 0
    formula_examples = []
    nonempty_count = 0
    row_nonempty_counts = []
    column_nonempty_counts = [0] * ws.max_column
    first_rows = []
    last_rows = []

    for row_idx, row in enumerate(wsv.iter_rows(values_only=True), start=1):
        norm_row = [normalized(value) for value in row]
        count = sum(value is not None for value in norm_row)
        row_nonempty_counts.append(count)
        nonempty_count += count
        for col_idx, value in enumerate(norm_row):
            if value is not None:
                column_nonempty_counts[col_idx] += 1
        if row_idx <= 12:
            first_rows.append(norm_row)
        if count:
            last_rows.append((row_idx, norm_row))
            if len(last_rows) > 8:
                last_rows.pop(0)

    for row in ws.iter_rows():
        for cell in row:
            if cell.data_type == "f":
                formula_count += 1
                if len(formula_examples) < 20:
                    formula_examples.append({"cell": cell.coordinate, "formula": cell.value})

    tables = []
    for name, table in ws.tables.items():
        tables.append({"name": name, "ref": getattr(table, "ref", None)})

    report["sheets"][sheet_name] = {
        "dimensions": ws.calculate_dimension(),
        "max_row": ws.max_row,
        "max_column": ws.max_column,
        "sheet_state": ws.sheet_state,
        "freeze_panes": str(ws.freeze_panes) if ws.freeze_panes else None,
        "merged_ranges": [str(rng) for rng in ws.merged_cells.ranges],
        "tables": tables,
        "charts": len(ws._charts),
        "images": len(ws._images),
        "autofilter_ref": ws.auto_filter.ref,
        "formula_count": formula_count,
        "formula_examples": formula_examples,
        "nonempty_cell_count": nonempty_count,
        "row_nonempty_count_distribution": dict(Counter(row_nonempty_counts)),
        "column_nonempty_counts": column_nonempty_counts,
        "first_rows": first_rows,
        "last_nonempty_rows": last_rows,
    }

print(json.dumps(report, ensure_ascii=False, indent=2, default=str))
