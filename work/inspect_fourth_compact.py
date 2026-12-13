from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import openpyxl


SOURCE = Path(
    "../"
    "Data for Initial contact and toe off event identification for treadmill running at different speeds/"
    "All Subjects All Speeds Combined Data File.xlsx"
)


def q(values):
    array = np.asarray(values, dtype=float)
    return {
        "min": float(np.min(array)),
        "q05": float(np.quantile(array, 0.05)),
        "median": float(np.median(array)),
        "q95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
    }


wb = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
ws = wb["All data"]
headers = [cell.value for cell in next(ws.iter_rows(min_row=1, max_row=1))][:10]
records = []
for row in ws.iter_rows(min_row=2, values_only=True):
    record = dict(zip(headers, row[:10], strict=True))
    records.append(record)

grouped = defaultdict(list)
for record in records:
    grouped[(int(record["Subject #"]), float(record["Speed"]))].append(record)

issues = Counter()
stance = []
step_interval = []
same_foot_stride = []
recovery = []
ic_errors = defaultdict(list)
to_errors = defaultdict(list)
rows_per_condition = []

for key, group in grouped.items():
    rows_per_condition.append(len(group))
    ic_values = [float(row["ICFP"]) for row in group]
    for index, row in enumerate(group):
        ic = float(row["ICFP"])
        to = float(row["TOFP"])
        if to <= ic:
            issues["to_not_after_ic"] += 1
        stance.append(to - ic)
        ic_errors["ICMilner"].append(float(row["ICMIlner"]) - ic)
        ic_errors["ICAlvim"].append(float(row["ICAlvim"]) - ic)
        ic_errors["ICAlvim_mod"].append(float(row["ICAlvim-mod"]) - ic)
        to_errors["TOFellin"].append(float(row["TOFellin"]) - to)
        if index + 1 < len(group):
            step = ic_values[index + 1] - ic
            step_interval.append(step)
            if step <= 0:
                issues["nonincreasing_ic"] += 1
        if index + 2 < len(group):
            next_same = ic_values[index + 2]
            same_foot_stride.append(next_same - ic)
            recovery.append(next_same - to)
            if next_same <= to:
                issues["same_foot_ic_not_after_to"] += 1

condition_counts = Counter((record["Subject #"], record["Speed"]) for record in records)
subject_counts = Counter(record["Subject #"] for record in records)
speed_counts = Counter(record["Speed"] for record in records)
self_fs = Counter(record["Self Reported FootStrike"] for record in records)
measured_fs = Counter(record["FSCategory (measured)"] for record in records)
cross = Counter((record["Self Reported FootStrike"], record["FSCategory (measured)"]) for record in records)

output = {
    "rows": len(records),
    "subjects": sorted({int(record["Subject #"]) for record in records}),
    "subject_count": len(subject_counts),
    "speeds_mps": sorted({float(record["Speed"]) for record in records}),
    "condition_count": len(condition_counts),
    "rows_per_condition": q(rows_per_condition),
    "subject_event_counts": dict(sorted((int(k), int(v)) for k, v in subject_counts.items())),
    "speed_event_counts": {str(k): int(v) for k, v in sorted(speed_counts.items())},
    "self_reported_footstrike": dict(self_fs),
    "measured_footstrike": dict(measured_fs),
    "self_vs_measured": {f"{k[0]}->{k[1]}": int(v) for k, v in sorted(cross.items())},
    "stance_s": q(stance),
    "step_interval_s": q(step_interval),
    "same_foot_stride_s": q(same_foot_stride),
    "recovery_to_same_foot_ic_s": q(recovery),
    "ic_error_s": {name: q(values) for name, values in ic_errors.items()},
    "to_error_s": {name: q(values) for name, values in to_errors.items()},
    "issues": dict(issues),
}

for sheet_name in ["FFS", "RFS"]:
    sheet = wb[sheet_name]
    headers2 = [cell.value for cell in next(sheet.iter_rows(min_row=1, max_row=1))]
    data = []
    for row in sheet.iter_rows(min_row=2, max_col=14, values_only=True):
        if row[0] is None:
            continue
        data.append(row)
    output[sheet_name] = {
        "rows": len(data),
        "subjects": sorted({int(row[0]) for row in data}),
        "subject_count": len({int(row[0]) for row in data}),
        "speeds_mph": sorted({float(row[1]) for row in data}),
        "foot_counts": dict(Counter(row[4] for row in data)),
        "self_reported": dict(Counter(row[2] for row in data)),
        "measured_cached": dict(Counter(row[13] for row in data)),
        "headers": headers2[:14],
    }

print(json.dumps(output, ensure_ascii=False, indent=2))
