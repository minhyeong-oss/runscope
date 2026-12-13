#!/usr/bin/env python3
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path("../running_treadmill_overground_outside")


def parse_path(path: Path) -> dict:
    rel = path.relative_to(ROOT)
    setting = rel.parts[0]
    participant = int(re.search(r"(\d+)", rel.parts[1]).group(1))
    out = {"setting": setting, "participant": participant}
    if setting == "TM_FP":
        out["speed_condition"] = rel.parts[2].replace("speed_", "")
        out["cadence_condition"] = rel.parts[3].replace("cadence_", "")
        out["record"] = int(re.search(r"(\d+)", rel.stem).group(1))
    else:
        m = re.match(r"set_(\d+)_(?:stride|straightaway)_(\d+)", rel.stem)
        out["session"] = int(m.group(1))
        out["record"] = int(m.group(2))
    return out


def contiguous_blocks(mask: np.ndarray) -> int:
    if len(mask) == 0:
        return 0
    return int(mask[0]) + int(np.sum((~mask[:-1]) & mask[1:]))


def main() -> None:
    files = sorted(ROOT.rglob("*.csv"))
    setting_counts = Counter()
    subject_counts = Counter()
    row_counts = defaultdict(list)
    dt_values = defaultdict(list)
    speed_values = defaultdict(list)
    columns = defaultdict(Counter)
    missing_by_setting = Counter()

    force_stats = Counter()
    stance_samples = []
    pre_pad = []
    post_pad = []
    crossing_pct = []
    crossing_count_after_min = []
    examples = []
    block_examples = []

    for index, path in enumerate(files, start=1):
        meta = parse_path(path)
        setting = meta["setting"]
        setting_counts[setting] += 1
        subject_counts[(setting, meta["participant"])] += 1
        usecols = ["delta_time", "speed"]
        if setting in {"TM_FP", "OG_FP"}:
            usecols += ["ap_grf", "ml_grf", "v_grf"]
        frame = pd.read_csv(path, usecols=usecols)
        row_counts[setting].append(len(frame))
        columns[setting][tuple(frame.columns)] += 1
        missing_by_setting[setting] += int(frame.isna().sum().sum())
        dt = frame["delta_time"].to_numpy(dtype=float)
        speed = frame["speed"].to_numpy(dtype=float)
        dt_values[setting].append(float(np.median(dt)))
        speed_values[setting].append(float(np.median(speed)))

        if setting not in {"TM_FP", "OG_FP"}:
            continue
        v = frame["v_grf"].to_numpy(dtype=float)
        ap = frame["ap_grf"].to_numpy(dtype=float)
        contact = v > 0.0
        blocks = contiguous_blocks(contact)
        force_stats[f"contact_blocks_{blocks}"] += 1
        if blocks != 1 and len(block_examples) < 50:
            starts = np.flatnonzero(contact & np.r_[True, ~contact[:-1]])
            ends = np.flatnonzero(contact & np.r_[~contact[1:], True])
            block_examples.append({
                "path": str(path.relative_to(ROOT)),
                "n_rows": len(frame),
                "blocks": [[int(a), int(b), int(b - a + 1)] for a, b in zip(starts, ends)],
            })
        idx = np.flatnonzero(contact)
        if not len(idx):
            force_stats["no_contact"] += 1
            continue
        ic = int(idx[0])
        last = int(idx[-1])
        to = last + 1 if last + 1 < len(frame) else None
        stance_samples.append(len(idx))
        pre_pad.append(ic)
        post_pad.append(len(frame) - 1 - last)
        if to is None:
            force_stats["no_post_to_frame"] += 1
        seg = ap[ic : last + 1]
        if np.any(seg < 0):
            force_stats["has_negative_ap"] += 1
        if np.any(seg > 0):
            force_stats["has_positive_ap"] += 1
        minimum = int(np.argmin(seg))
        candidates = [j for j in range(max(1, minimum + 1), len(seg)) if seg[j - 1] < 0 <= seg[j]]
        crossing_count_after_min.append(len(candidates))
        if candidates:
            j = candidates[0]
            force_stats["usable_crossing"] += 1
            crossing_pct.append(100.0 * j / max(1, len(seg) - 1))
        else:
            force_stats["no_usable_crossing"] += 1
            if len(examples) < 20:
                examples.append({"path": str(path.relative_to(ROOT)), "ap_min": float(seg.min()), "ap_max": float(seg.max()), "n": len(seg)})

    def summarize(values):
        a = np.asarray(values, dtype=float)
        return {
            "n": int(len(a)),
            "min": float(np.min(a)),
            "q05": float(np.quantile(a, 0.05)),
            "median": float(np.median(a)),
            "q95": float(np.quantile(a, 0.95)),
            "max": float(np.max(a)),
        }

    report = {
        "files": len(files),
        "setting_counts": dict(setting_counts),
        "participants_by_setting": {
            setting: sorted({subject for (s, subject) in subject_counts if s == setting})
            for setting in setting_counts
        },
        "row_counts": {setting: summarize(values) for setting, values in row_counts.items()},
        "dt_seconds": {setting: summarize(values) for setting, values in dt_values.items()},
        "speed_m_s": {setting: summarize(values) for setting, values in speed_values.items()},
        "missing_cells": dict(missing_by_setting),
        "force_stats": dict(force_stats),
        "stance_samples": summarize(stance_samples),
        "pre_pad_frames": summarize(pre_pad),
        "post_pad_frames": summarize(post_pad),
        "propulsion_crossing_pct_stance": summarize(crossing_pct),
        "crossing_count_after_min": dict(Counter(crossing_count_after_min)),
        "no_crossing_examples": examples,
        "multiple_contact_examples": block_examples,
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
