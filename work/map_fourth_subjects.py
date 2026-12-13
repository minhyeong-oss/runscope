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


def r(value):
    return round(float(value), 6)


wb = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)

candidates = defaultdict(list)
relaxed_candidates = defaultdict(list)
for sheet_name in ("FFS", "RFS"):
    ws = wb[sheet_name]
    for row in ws.iter_rows(min_row=2, max_col=14, values_only=True):
        if row[0] is None:
            continue
        subject, speed_mph, srfs, contact_index, foot = int(row[0]), float(row[1]), row[2], int(row[3]), row[4]
        milner_offset, altman1, altman2, ic_fp, to_fellin, to_fp, angle, measured = row[6:14]
        key = (r(speed_mph * 0.447), srfs, r(milner_offset), r(ic_fp), r(to_fellin), r(to_fp), measured)
        candidates[key].append(
            {
                "sheet": sheet_name,
                "original_subject": subject,
                "contact_index": contact_index,
                "foot": foot,
                "ic_angle": angle,
            }
        )
        relaxed_key = key[:-1]
        relaxed_candidates[relaxed_key].append(candidates[key][-1])

ws = wb["All data"]
matches_by_subject = defaultdict(Counter)
unmatched = []
ambiguous = []
rows = []
for row_number, row in enumerate(ws.iter_rows(min_row=2, max_col=10, values_only=True), start=2):
    subject, speed, srfs, milner, alvim, alvim_mod, ic_fp, to_fellin, to_fp, measured = row
    key = (r(speed), srfs, r(milner), r(ic_fp), r(to_fellin), r(to_fp), measured)
    options = candidates.get(key, [])
    if not options:
        options = relaxed_candidates.get(key[:-1], [])
    if len(options) == 0:
        unmatched.append(row_number)
        match = None
    elif len(options) > 1:
        ambiguous.append({"row": row_number, "options": options})
        match = options[0]
    else:
        match = options[0]
    if match:
        matches_by_subject[int(subject)][match["original_subject"]] += 1
        rows.append((int(subject), match["original_subject"], match["foot"], match["sheet"]))

output = {
    "candidate_keys": len(candidates),
    "candidate_rows": sum(len(values) for values in candidates.values()),
    "matched_rows": len(rows),
    "unmatched_count": len(unmatched),
    "unmatched_sample": unmatched[:30],
    "ambiguous_count": len(ambiguous),
    "ambiguous_sample": ambiguous[:5],
    "subject_mapping_counts": {
        str(subject): dict(counter.most_common()) for subject, counter in sorted(matches_by_subject.items())
    },
    "foot_counts": dict(Counter(row[2] for row in rows)),
    "source_sheet_counts": dict(Counter(row[3] for row in rows)),
}
print(json.dumps(output, ensure_ascii=False, indent=2))
