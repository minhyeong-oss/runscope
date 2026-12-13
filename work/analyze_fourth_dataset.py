from __future__ import annotations

import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

import openpyxl


SOURCE = Path(
    "../"
    "Data for Initial contact and toe off event identification for treadmill running at different speeds/"
    "All Subjects All Speeds Combined Data File.xlsx"
)


def clean(value):
    if isinstance(value, str):
        value = value.strip()
        return value or None
    return value


def quantile(values, q):
    values = sorted(values)
    if not values:
        return None
    pos = (len(values) - 1) * q
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return values[lo]
    return values[lo] * (hi - pos) + values[hi] * (pos - lo)


def numeric_summary(values):
    vals = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not vals:
        return None
    return {
        "n": len(vals),
        "min": min(vals),
        "q05": quantile(vals, 0.05),
        "median": statistics.median(vals),
        "q95": quantile(vals, 0.95),
        "max": max(vals),
        "mean": statistics.fmean(vals),
    }


def error_summary(values):
    vals = [float(v) for v in values]
    if not vals:
        return None
    return {
        **numeric_summary(vals),
        "rmse": math.sqrt(statistics.fmean(v * v for v in vals)),
        "mae": statistics.fmean(abs(v) for v in vals),
        "within_0_010_s": sum(abs(v) <= 0.0100000001 for v in vals),
        "strictly_within_0_010_s": sum(abs(v) < 0.0099999999 for v in vals),
        "within_0_020_s": sum(abs(v) <= 0.0200000001 for v in vals),
        "strictly_within_0_020_s": sum(abs(v) < 0.0199999999 for v in vals),
        "outside_0_020_s": sum(abs(v) > 0.0200000001 for v in vals),
    }


wbv = openpyxl.load_workbook(SOURCE, read_only=True, data_only=True)
wbf = openpyxl.load_workbook(SOURCE, read_only=False, data_only=False)

results = {}
all_sheet_rows = {}

for sheet_name in wbv.sheetnames:
    ws = wbv[sheet_name]
    header = [clean(v) for v in next(ws.iter_rows(values_only=True))]
    last_header_col = max(i for i, value in enumerate(header) if value is not None)
    header = header[: last_header_col + 1]
    data_rows = []
    for row_number, row in enumerate(ws.iter_rows(min_row=2, values_only=True), start=2):
        values = [clean(v) for v in row[: len(header)]]
        if values and isinstance(values[0], (int, float)) and not isinstance(values[0], bool):
            data_rows.append((row_number, values))
    all_sheet_rows[sheet_name] = data_rows

    missing = {
        str(header[i]): sum(1 for _, row in data_rows if row[i] is None)
        for i in range(len(header))
        if header[i] is not None
    }
    exact_counter = Counter(tuple(row) for _, row in data_rows)
    exact_duplicate_groups = [
        {"count": count, "row": list(row)} for row, count in exact_counter.items() if count > 1
    ]

    formula_ws = wbf[sheet_name]
    formula_by_col = defaultdict(lambda: {"count": 0, "first": None, "last": None})
    for row in formula_ws.iter_rows():
        for cell in row:
            if cell.data_type == "f":
                item = formula_by_col[cell.column_letter]
                item["count"] += 1
                item["first"] = cell.row if item["first"] is None else min(item["first"], cell.row)
                item["last"] = cell.row if item["last"] is None else max(item["last"], cell.row)

    subject_idx = header.index("Subject #")
    speed_idx = header.index("Speed")
    subject_counts = Counter(row[subject_idx] for _, row in data_rows)
    speed_counts = Counter(row[speed_idx] for _, row in data_rows)
    subject_speed_counts = Counter((row[subject_idx], row[speed_idx]) for _, row in data_rows)

    categorical = {}
    for candidate in ["Self Reported FootStrike", "SRFS", "Foot", "FSCategory (measured)", "FSCategory"]:
        if candidate in header:
            idx = header.index(candidate)
            categorical[candidate] = dict(sorted(Counter(row[idx] for _, row in data_rows).items(), key=lambda x: str(x[0])))

    per_subject_labels = {}
    for candidate in ["Self Reported FootStrike", "SRFS", "FSCategory (measured)", "FSCategory"]:
        if candidate in header:
            idx = header.index(candidate)
            label_sets = defaultdict(set)
            for _, row in data_rows:
                label_sets[row[subject_idx]].add(row[idx])
            per_subject_labels[candidate] = {str(subject): sorted(labels, key=str) for subject, labels in sorted(label_sets.items())}

    time_columns = [
        name
        for name in header
        if name is not None and (name.startswith("IC") or name.startswith("TO"))
    ]
    time_summaries = {}
    time_grid_0_005_s = {}
    for name in time_columns:
        idx = header.index(name)
        time_summaries[name] = numeric_summary(row[idx] for _, row in data_rows)
        deviations = [
            abs(float(row[idx]) / 0.005 - round(float(row[idx]) / 0.005))
            for _, row in data_rows
            if isinstance(row[idx], (int, float)) and not isinstance(row[idx], bool)
        ]
        time_grid_0_005_s[name] = {
            "off_grid_count_tolerance_1e_7": sum(value > 1e-7 for value in deviations),
            "max_index_deviation": max(deviations, default=0),
        }

    event_quality = {}
    if "ICFP" in header and "TOFP" in header:
        ic_idx = header.index("ICFP")
        to_idx = header.index("TOFP")
        stance = [row[to_idx] - row[ic_idx] for _, row in data_rows if isinstance(row[to_idx], (int, float)) and isinstance(row[ic_idx], (int, float))]
        event_quality["stance_duration_s"] = numeric_summary(stance)
        event_quality["nonpositive_stance_count"] = sum(v <= 0 for v in stance)
        event_quality["stance_under_0_1_count"] = sum(v < 0.1 for v in stance)
        event_quality["stance_over_0_5_count"] = sum(v > 0.5 for v in stance)

    algorithm_error_summaries = {}
    if "ICFP" in header:
        ref_idx = header.index("ICFP")
        for estimate_name in ["ICMIlner", "ICMilnerNoOffset", "ICMIlnerOffset", "ICMilnerOffset", "ICAlvim", "ICAlvim-mod", "ICAltman1", "ICAltman2"]:
            if estimate_name in header:
                estimate_idx = header.index(estimate_name)
                errors = [row[estimate_idx] - row[ref_idx] for _, row in data_rows]
                algorithm_error_summaries[f"{estimate_name}-ICFP"] = error_summary(errors)
    if "TOFP" in header and "TOFellin" in header:
        ref_idx = header.index("TOFP")
        estimate_idx = header.index("TOFellin")
        errors = [row[estimate_idx] - row[ref_idx] for _, row in data_rows]
        algorithm_error_summaries["TOFellin-TOFP"] = error_summary(errors)

    sequence_quality = {}
    if all(name in header for name in ["Subject #", "Speed", "ICFP", "TOFP"]):
        indices = {name: header.index(name) for name in ["Subject #", "Speed", "ICFP", "TOFP"]}
        grouped = defaultdict(list)
        for row_number, row in data_rows:
            grouped[(row[indices["Subject #"]], row[indices["Speed"]])].append((row_number, row))
        adjacent_ic = []
        large_gap_examples = []
        two_step_ic = []
        inferred_recovery = []
        nonmonotonic_in_source_order = 0
        for rows in grouped.values():
            for (_, current), (_, nxt) in zip(rows, rows[1:]):
                gap = nxt[indices["ICFP"]] - current[indices["ICFP"]]
                adjacent_ic.append(gap)
                if gap > 0.5 and len(large_gap_examples) < 20:
                    large_gap_examples.append({
                        "subject": current[indices["Subject #"]],
                        "speed": current[indices["Speed"]],
                        "from_ic_s": current[indices["ICFP"]],
                        "to_ic_s": nxt[indices["ICFP"]],
                        "gap_s": gap,
                    })
                if gap <= 0:
                    nonmonotonic_in_source_order += 1
            sorted_rows = sorted(rows, key=lambda pair: pair[1][indices["ICFP"]])
            for (_, current), (_, same_foot_next) in zip(sorted_rows, sorted_rows[2:]):
                two_step_ic.append(same_foot_next[indices["ICFP"]] - current[indices["ICFP"]])
                inferred_recovery.append(same_foot_next[indices["ICFP"]] - current[indices["TOFP"]])
        sequence_quality = {
            "source_order_nonmonotonic_adjacent_ic_count": nonmonotonic_in_source_order,
            "adjacent_contact_interval_s": numeric_summary(adjacent_ic),
            "adjacent_interval_over_0_5_s_count": sum(value > 0.5 for value in adjacent_ic),
            "adjacent_interval_over_0_6_s_count": sum(value > 0.6 for value in adjacent_ic),
            "large_gap_examples": large_gap_examples,
            "two_contacts_later_interval_s": numeric_summary(two_step_ic),
            "inferred_recovery_if_strict_alternation_s": numeric_summary(inferred_recovery),
            "inferred_nonpositive_recovery_count": sum(v <= 0 for v in inferred_recovery),
        }

    footstrike_agreement = None
    if "Self Reported FootStrike" in header and "FSCategory (measured)" in header:
        self_idx = header.index("Self Reported FootStrike")
        measured_idx = header.index("FSCategory (measured)")
        expected = {"FFS": "nRFS", "RFS": "RFS"}
        counts = Counter((row[self_idx], row[measured_idx]) for _, row in data_rows)
        agreements = sum(count for (self_label, measured_label), count in counts.items() if expected.get(self_label) == measured_label)
        footstrike_agreement = {
            "cross_tab": {f"{key[0]}|{key[1]}": value for key, value in sorted(counts.items())},
            "agreement_count": agreements,
            "mismatch_count": len(data_rows) - agreements,
            "agreement_rate": agreements / len(data_rows),
        }

    detection_case_labels = None
    if all(name in header for name in ["ICMIlner", "ICFP", "TOFellin", "TOFP", "Speed", "FSCategory (measured)"]):
        idx = {name: header.index(name) for name in ["ICMIlner", "ICFP", "TOFellin", "TOFP", "Speed", "FSCategory (measured)"]}
        overall = Counter()
        by_speed = defaultdict(Counter)
        by_measured_fsp = defaultdict(Counter)
        review_examples = []
        scored_rows = []
        for _, row in data_rows:
            ic_abs = abs(row[idx["ICMIlner"]] - row[idx["ICFP"]])
            to_abs = abs(row[idx["TOFellin"]] - row[idx["TOFP"]])
            scored_rows.append((max(ic_abs, to_abs), row, ic_abs, to_abs))
            if ic_abs <= 0.0100000001 and to_abs <= 0.0100000001:
                label = "strict_good_10ms_both"
            elif ic_abs <= 0.0200000001 and to_abs <= 0.0200000001:
                label = "good_20ms_both"
            else:
                label = "review_over_20ms_either"
            overall[label] += 1
            by_speed[row[idx["Speed"]]][label] += 1
            by_measured_fsp[row[idx["FSCategory (measured)"]]][label] += 1
        for _, row, ic_abs, to_abs in sorted(scored_rows, key=lambda item: item[0], reverse=True)[:10]:
            review_examples.append({
                "subject": row[subject_idx],
                "speed_mps": row[speed_idx],
                "measured_fsp": row[idx["FSCategory (measured)"]],
                "ic_error_s": row[idx["ICMIlner"]] - row[idx["ICFP"]],
                "to_error_s": row[idx["TOFellin"]] - row[idx["TOFP"]],
                "ic_abs_error_s": ic_abs,
                "to_abs_error_s": to_abs,
            })
        detection_case_labels = {
            "definition": "project QC rule using force-plate reference; not a clinical good/bad running label",
            "overall": dict(overall),
            "by_speed": {str(key): dict(value) for key, value in sorted(by_speed.items())},
            "by_measured_fsp": {str(key): dict(value) for key, value in sorted(by_measured_fsp.items())},
            "largest_error_examples": review_examples,
        }

    key_duplicate_summaries = {}
    candidate_keys = [
        ["Subject #", "Speed", "Foot", "#IC"],
        ["Subject #", "Speed", "ICFP", "TOFP"],
        ["Subject #", "Speed", "ICMIlner", "ICFP", "TOFP"],
    ]
    for key_names in candidate_keys:
        if all(name in header for name in key_names):
            indices = [header.index(name) for name in key_names]
            key_counter = Counter(tuple(row[i] for i in indices) for _, row in data_rows)
            key_duplicate_summaries[" + ".join(key_names)] = {
                "duplicate_groups": sum(1 for count in key_counter.values() if count > 1),
                "duplicate_rows_beyond_first": sum(count - 1 for count in key_counter.values() if count > 1),
                "max_group_size": max(key_counter.values(), default=0),
            }

    next_same_foot = []
    bad_next_order = 0
    if all(name in header for name in ["Subject #", "Speed", "Foot", "ICFP", "TOFP"]):
        indices = {name: header.index(name) for name in ["Subject #", "Speed", "Foot", "ICFP", "TOFP"]}
        grouped = defaultdict(list)
        for _, row in data_rows:
            grouped[(row[indices["Subject #"]], row[indices["Speed"]], row[indices["Foot"]])].append(row)
        for rows in grouped.values():
            rows.sort(key=lambda row: row[indices["ICFP"]])
            for current, nxt in zip(rows, rows[1:]):
                recovery = nxt[indices["ICFP"]] - current[indices["TOFP"]]
                next_same_foot.append(recovery)
                if recovery <= 0:
                    bad_next_order += 1
        event_quality["recovery_to_next_same_foot_ic_s"] = numeric_summary(next_same_foot)
        event_quality["nonpositive_recovery_count"] = bad_next_order

    results[sheet_name] = {
        "header": header,
        "data_row_count": len(data_rows),
        "first_data_row": data_rows[0][0] if data_rows else None,
        "last_data_row": data_rows[-1][0] if data_rows else None,
        "subject_count": len(subject_counts),
        "subjects": sorted(subject_counts),
        "subject_counts": dict(sorted(subject_counts.items())),
        "speed_counts": {str(key): value for key, value in sorted(speed_counts.items())},
        "subject_speed_group_count": len(subject_speed_counts),
        "subject_speed_group_size": numeric_summary(subject_speed_counts.values()),
        "subject_speed_counts": {f"{key[0]}|{key[1]}": value for key, value in sorted(subject_speed_counts.items())},
        "categorical_counts": categorical,
        "per_subject_labels": per_subject_labels,
        "missing_counts": missing,
        "exact_duplicate_group_count": len(exact_duplicate_groups),
        "exact_duplicate_rows_beyond_first": sum(item["count"] - 1 for item in exact_duplicate_groups),
        "exact_duplicate_examples": exact_duplicate_groups[:10],
        "key_duplicate_summaries": key_duplicate_summaries,
        "time_summaries": time_summaries,
        "time_grid_0_005_s": time_grid_0_005_s,
        "event_quality": event_quality,
        "sequence_quality": sequence_quality,
        "algorithm_error_summaries": algorithm_error_summaries,
        "footstrike_agreement": footstrike_agreement,
        "detection_case_labels": detection_case_labels,
        "formula_by_column": dict(sorted(formula_by_col.items())),
    }


# FFS and RFS are complementary measured-footstrike partitions if their core event keys are disjoint.
combined_partition = {}
if "FFS" in results and "RFS" in results:
    partition_keys = {}
    for sheet_name in ["FFS", "RFS"]:
        header = results[sheet_name]["header"]
        idx = {name: header.index(name) for name in ["Subject #", "Speed", "Foot", "#IC", "ICFP", "TOFP"]}
        partition_keys[sheet_name] = {
            (
                row[idx["Subject #"]],
                row[idx["Speed"]],
                row[idx["Foot"]],
                row[idx["#IC"]],
                row[idx["ICFP"]],
                row[idx["TOFP"]],
            )
            for _, row in all_sheet_rows[sheet_name]
        }
    combined_partition = {
        "ffs_unique_keys": len(partition_keys["FFS"]),
        "rfs_unique_keys": len(partition_keys["RFS"]),
        "intersection": len(partition_keys["FFS"] & partition_keys["RFS"]),
        "union": len(partition_keys["FFS"] | partition_keys["RFS"]),
    }


all_data_to_working_tabs = None
all_data_foot_recovery_by_ground_truth = None
if all(name in results for name in ["All data", "FFS", "RFS"]):
    def rounded(value):
        return round(float(value), 6)

    working_index = defaultdict(list)
    for sheet_name in ["FFS", "RFS"]:
        header = results[sheet_name]["header"]
        offset_name = "ICMIlnerOffset" if "ICMIlnerOffset" in header else "ICMilnerOffset"
        idx = {name: header.index(name) for name in ["Subject #", "Speed", "SRFS", "Foot", offset_name, "ICAltman1", "ICAltman2", "ICFP", "TOFellin", "TOFP", "FSCategory"]}
        for row_number, row in all_sheet_rows[sheet_name]:
            key = (
                rounded(row[idx["Speed"]] * 0.447),
                row[idx["SRFS"]],
                rounded(row[idx[offset_name]]),
                rounded(row[idx["ICAltman1"]]),
                rounded(row[idx["ICAltman2"]]),
                rounded(row[idx["ICFP"]]),
                rounded(row[idx["TOFellin"]]),
                rounded(row[idx["TOFP"]]),
                row[idx["FSCategory"]],
            )
            working_index[key].append((sheet_name, row_number, row[idx["Subject #"]], row[idx["Foot"]]))

    all_header = results["All data"]["header"]
    all_idx = {name: all_header.index(name) for name in ["Subject #", "Speed", "Self Reported FootStrike", "ICMIlner", "ICAlvim", "ICAlvim-mod", "ICFP", "TOFellin", "TOFP", "FSCategory (measured)"]}
    matched = 0
    unmatched = []
    ambiguous = []
    mapping = Counter()
    foot_counts = Counter()
    for row_number, row in all_sheet_rows["All data"]:
        key = (
            rounded(row[all_idx["Speed"]]),
            row[all_idx["Self Reported FootStrike"]],
            rounded(row[all_idx["ICMIlner"]]),
            rounded(row[all_idx["ICAlvim"]]),
            rounded(row[all_idx["ICAlvim-mod"]]),
            rounded(row[all_idx["ICFP"]]),
            rounded(row[all_idx["TOFellin"]]),
            rounded(row[all_idx["TOFP"]]),
            row[all_idx["FSCategory (measured)"]],
        )
        hits = working_index.get(key, [])
        if len(hits) == 1:
            matched += 1
            _, _, old_subject, foot = hits[0]
            mapping[(row[all_idx["Subject #"]], old_subject)] += 1
            foot_counts[foot] += 1
        elif not hits:
            unmatched.append(row_number)
        else:
            ambiguous.append({"row": row_number, "hits": hits})
    all_data_to_working_tabs = {
        "matched_rows": matched,
        "unmatched_row_count": len(unmatched),
        "unmatched_row_examples": unmatched[:20],
        "ambiguous_row_count": len(ambiguous),
        "ambiguous_row_examples": ambiguous[:5],
        "new_to_old_subject_mapping_counts": {f"{key[0]}->{key[1]}": value for key, value in sorted(mapping.items())},
        "recovered_foot_counts": dict(sorted(foot_counts.items())),
    }

    ground_truth_index = defaultdict(list)
    ic_only_index = defaultdict(list)
    for sheet_name in ["FFS", "RFS"]:
        header = results[sheet_name]["header"]
        idx = {name: header.index(name) for name in ["Subject #", "Speed", "SRFS", "Foot", "ICFP", "TOFP", "FSCategory"]}
        for row_number, row in all_sheet_rows[sheet_name]:
            key = (
                row[idx["Subject #"]],
                rounded(row[idx["Speed"]] * 0.447),
                row[idx["SRFS"]],
                rounded(row[idx["ICFP"]]),
                rounded(row[idx["TOFP"]]),
                row[idx["FSCategory"]],
            )
            ground_truth_index[key].append((sheet_name, row_number, row[idx["Foot"]]))
            ic_only_key = (
                row[idx["Subject #"]],
                rounded(row[idx["Speed"]] * 0.447),
                rounded(row[idx["ICFP"]]),
            )
            ic_only_index[ic_only_key].append((sheet_name, row_number, row[idx["Foot"]], row[idx["TOFP"]], row[idx["FSCategory"]]))

    gt_matched = 0
    gt_unmatched = []
    gt_ambiguous = []
    gt_foot_counts = Counter()
    recovered_foot_by_all_row = {}
    fallback_matched = 0
    fallback_ambiguous = 0
    for row_number, row in all_sheet_rows["All data"]:
        old_subject = row[all_idx["Subject #"]] + 33
        key = (
            old_subject,
            rounded(row[all_idx["Speed"]]),
            row[all_idx["Self Reported FootStrike"]],
            rounded(row[all_idx["ICFP"]]),
            rounded(row[all_idx["TOFP"]]),
            row[all_idx["FSCategory (measured)"]],
        )
        hits = ground_truth_index.get(key, [])
        if len(hits) == 1:
            gt_matched += 1
            recovered_foot = hits[0][2]
            gt_foot_counts[recovered_foot] += 1
            recovered_foot_by_all_row[row_number] = recovered_foot
        elif not hits:
            fallback_key = (old_subject, rounded(row[all_idx["Speed"]]), rounded(row[all_idx["ICFP"]]))
            fallback_hits = ic_only_index.get(fallback_key, [])
            if len(fallback_hits) == 1:
                fallback_matched += 1
                recovered_foot = fallback_hits[0][2]
                gt_foot_counts[recovered_foot] += 1
                recovered_foot_by_all_row[row_number] = recovered_foot
            else:
                gt_unmatched.append(row_number)
                if len(fallback_hits) > 1:
                    fallback_ambiguous += 1
        else:
            gt_ambiguous.append({"row": row_number, "hits": hits})
    direct_same_foot_cycles = None
    if len(recovered_foot_by_all_row) == len(all_sheet_rows["All data"]):
        grouped_all = defaultdict(list)
        for row_number, row in all_sheet_rows["All data"]:
            grouped_all[(row[all_idx["Subject #"]], row[all_idx["Speed"]], recovered_foot_by_all_row[row_number])].append(row)
        recoveries = []
        for rows in grouped_all.values():
            rows.sort(key=lambda row: row[all_idx["ICFP"]])
            recoveries.extend(
                nxt[all_idx["ICFP"]] - current[all_idx["TOFP"]]
                for current, nxt in zip(rows, rows[1:])
            )
        direct_same_foot_cycles = {
            "subject_speed_foot_groups": len(grouped_all),
            "complete_cycles": len(recoveries),
            "recovery_to_next_same_foot_ic_s": numeric_summary(recoveries),
            "nonpositive_recovery_count": sum(value <= 0 for value in recoveries),
        }

    all_data_foot_recovery_by_ground_truth = {
        "strict_match_rows": gt_matched,
        "matched_rows_including_unique_icfp_fallback": gt_matched + fallback_matched,
        "unmatched_row_count": len(gt_unmatched),
        "unmatched_row_examples": gt_unmatched[:20],
        "ambiguous_row_count": len(gt_ambiguous),
        "ambiguous_row_examples": gt_ambiguous[:5],
        "recovered_foot_counts": dict(sorted(gt_foot_counts.items())),
        "fallback_unique_subject_speed_icfp_matches": fallback_matched,
        "fallback_ambiguous_count": fallback_ambiguous,
        "direct_same_foot_cycles": direct_same_foot_cycles,
        "mapping_rule": "All data subject N -> working-sheet subject N+33; match speed, self-report label, ICFP, TOFP, measured FSP",
    }

output = {
    "source": str(SOURCE),
    "sheets": results,
    "ffs_rfs_partition": combined_partition,
    "all_data_to_working_tabs": all_data_to_working_tabs,
    "all_data_foot_recovery_by_ground_truth": all_data_foot_recovery_by_ground_truth,
}
print(json.dumps(output, ensure_ascii=False, indent=2, default=str))
