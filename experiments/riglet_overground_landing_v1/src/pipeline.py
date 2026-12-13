from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.signal import find_peaks
from sklearn.ensemble import HistGradientBoostingClassifier
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[3]
EXPERIMENT = ROOT / "experiments/riglet_overground_landing_v1"
PROTOCOL_PATH = EXPERIMENT / "config/protocol.json"
WINDOW_PROTOCOL_PATH = EXPERIMENT / "config/protocol_force_windows.json"
DATA_ROOT = (
    ROOT
    / "data/riglet_2024/overground_extracted/Data_Run_Walk"
)
ARTIFACTS = EXPERIMENT / "artifacts/force_windows_70_15_15"
REPORTS = EXPERIMENT / "reports/force_windows_70_15_15"
SEED = 20261125
SUPERVISED_RADIUS = 15
FEATURE_GROUPS = [
    "LHJC", "LKJC", "LAJC", "LHEE", "LTOE",
    "RHJC", "RKJC", "RAJC", "RHEE", "RTOE",
]
FEATURE_NAMES = [
    f"{group}_{axis}_{kind}"
    for kind in ("position", "velocity")
    for group in FEATURE_GROUPS
    for axis in ("forward", "vertical")
]
CONTEXT_OFFSETS = (-4, -2, 0, 2, 4)


@dataclass
class SequenceRecord:
    subject: str
    session: str
    speed: str
    source: str
    x: np.ndarray
    left_events: np.ndarray
    right_events: np.ndarray


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)


def load_protocol() -> dict:
    base = json.loads(PROTOCOL_PATH.read_text(encoding="utf-8"))
    amendment = json.loads(WINDOW_PROTOCOL_PATH.read_text(encoding="utf-8"))
    if amendment["supervised_radius_samples"] != SUPERVISED_RADIUS:
        raise RuntimeError("Force-window protocol mismatch")
    return {**base, **amendment}


def protocol_hashes() -> dict[str, str]:
    return {path.name: sha256(path) for path in (PROTOCOL_PATH, WINDOW_PROTOCOL_PATH)}


def local_timestamp() -> str:
    return datetime.now(ZoneInfo("Asia/Seoul")).isoformat(timespec="seconds")


def csv_paths(subjects: set[str]) -> list[Path]:
    paths: list[Path] = []
    for subject in sorted(subjects):
        paths.extend(
            sorted(
                (DATA_ROOT / subject).glob(
                    "Session*/Overground_Run/*/Post_Process/*.csv"
                )
            )
        )
    return paths


def read_layout(path: Path) -> tuple[int, int, dict[tuple[str, str], int]]:
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        for row in reader:
            rows.append(row)
            if row and row[0] == "Time":
                break
    header_index = len(rows) - 1
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.reader(handle)
        all_header = []
        for _ in range(header_index + 3):
            all_header.append(next(reader))
    groups = all_header[header_index]
    axes = all_header[header_index + 2]
    mapping: dict[tuple[str, str], int] = {}
    current = ""
    for index, (group, axis) in enumerate(zip(groups, axes)):
        if group:
            current = group
        mapping[(current, axis)] = index
    frame_number = 0
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        for row in csv.reader(handle):
            if row and row[0] == "FrameNumber":
                frame_number = int(float(row[1]))
                break
    return header_index + 3, frame_number, mapping


def required_columns(mapping: dict[tuple[str, str], int]) -> dict[str, int]:
    result = {"time": mapping[("Time", "")]}
    groups = ["PELVISO", *FEATURE_GROUPS]
    for group in groups:
        for axis in ("Y", "Z"):
            key = (group, axis)
            if key not in mapping:
                raise KeyError(f"Missing marker column {group}/{axis}")
            result[f"{group}_{axis}"] = mapping[key]
    for side in ("L", "R"):
        key = (f"{side}GroundReactionForce", "Z")
        if key not in mapping:
            raise KeyError(f"Missing force column {key}")
        result[f"{side}_grf_z"] = mapping[key]
    return result


def interpolate(values: np.ndarray) -> np.ndarray:
    table = pd.DataFrame(values)
    table = table.interpolate(limit_direction="both").ffill().bfill()
    return table.to_numpy(dtype=np.float32)


def force_events(force: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(np.abs(force.astype(float)), nan=0.0)
    peak = float(np.max(values)) if len(values) else 0.0
    if peak < 1.0:
        return np.asarray([], dtype=np.int64)
    threshold = max(0.05 * peak, 0.5)
    contact = values >= threshold
    rising = np.flatnonzero(contact & ~np.r_[False, contact[:-1]])
    accepted = []
    for index in rising:
        if index < 3 or index >= len(values) - 3:
            continue
        if int(contact[index : index + 3].sum()) < 3:
            continue
        if accepted and index - accepted[-1] < 20:
            continue
        accepted.append(int(index))
    return np.asarray(accepted, dtype=np.int64)


def parse_sequence(path: Path) -> SequenceRecord | None:
    try:
        skiprows, frame_number, mapping = read_layout(path)
        selected = required_columns(mapping)
    except (KeyError, ValueError, StopIteration):
        return None
    ordered_items = sorted(selected.items(), key=lambda item: item[1])
    indices = [item[1] for item in ordered_items]
    names = [item[0] for item in ordered_items]
    try:
        table = pd.read_csv(
            path,
            header=None,
            skiprows=skiprows,
            nrows=frame_number,
            usecols=indices,
            engine="c",
        )
    except (ValueError, pd.errors.ParserError):
        return None
    table.columns = names
    table = table.apply(pd.to_numeric, errors="coerce")
    if len(table) < 24:
        return None
    if not np.allclose(np.diff(table["time"]), 0.01, atol=0.0001, rtol=0):
        return None

    pelvis = interpolate(table[["PELVISO_Y", "PELVISO_Z"]].to_numpy())
    marker_parts = []
    for group in FEATURE_GROUPS:
        marker_parts.append(
            interpolate(table[[f"{group}_Y", f"{group}_Z"]].to_numpy())
        )
    marker = np.stack(marker_parts, axis=1)
    if not np.isfinite(marker).all() or not np.isfinite(pelvis).all():
        return None

    pelvis_velocity = np.diff(pelvis[:, 0])
    moving = pelvis_velocity[np.abs(pelvis_velocity) > 1.0]
    direction = 1.0 if len(moving) == 0 or float(np.median(moving)) >= 0 else -1.0
    position = marker - pelvis[:, None, :]
    position[:, :, 0] *= direction

    left_leg = np.linalg.norm(marker[:, 0] - marker[:, 2], axis=1)
    right_leg = np.linalg.norm(marker[:, 5] - marker[:, 7], axis=1)
    scale = float(np.nanmedian(np.r_[left_leg, right_leg]))
    if not np.isfinite(scale) or scale < 300.0:
        return None
    position /= scale
    velocity = np.vstack(
        [np.zeros((1, position.shape[1], 2), dtype=np.float32), np.diff(position, axis=0)]
    )
    x = np.concatenate(
        [position.reshape(len(position), -1), velocity.reshape(len(velocity), -1)],
        axis=1,
    ).astype(np.float32)
    if x.shape[1] != len(FEATURE_NAMES):
        raise RuntimeError("Feature schema mismatch")

    left_events = force_events(table["L_grf_z"].to_numpy())
    right_events = force_events(table["R_grf_z"].to_numpy())
    parts = path.parts
    subject = parts[parts.index("Data_Run_Walk") + 1]
    session = next(value for value in parts if value.startswith("Session"))
    speed = next(value for value in parts if value.startswith("Run_"))
    return SequenceRecord(
        subject=subject,
        session=session,
        speed=speed,
        source=str(path),
        x=x,
        left_events=left_events,
        right_events=right_events,
    )


def load_sequences(subjects: list[str], scope: str) -> tuple[list[SequenceRecord], pd.DataFrame]:
    records: list[SequenceRecord] = []
    rows = []
    paths = csv_paths(set(subjects))
    for index, path in enumerate(paths, start=1):
        record = parse_sequence(path)
        rows.append(
            {
                "scope": scope,
                "source": str(path),
                "parsed": record is not None,
                "frames": 0 if record is None else len(record.x),
                "left_events": 0 if record is None else len(record.left_events),
                "right_events": 0 if record is None else len(record.right_events),
            }
        )
        if record is not None:
            records.append(record)
        if index % 100 == 0:
            print(json.dumps({"scope": scope, "parsed": index, "total": len(paths)}), flush=True)
    return records, pd.DataFrame(rows)


def normalization(records: list[SequenceRecord]) -> tuple[np.ndarray, np.ndarray]:
    all_frames = np.concatenate([record.x for record in records], axis=0)
    mean = all_frames.mean(axis=0, keepdims=True).astype(np.float32)
    std = np.clip(all_frames.std(axis=0, keepdims=True), 1e-4, None).astype(np.float32)
    return mean, std


def normalized(records: list[SequenceRecord], mean: np.ndarray, std: np.ndarray) -> list[SequenceRecord]:
    return [
        SequenceRecord(
            subject=record.subject,
            session=record.session,
            speed=record.speed,
            source=record.source,
            x=((record.x - mean) / std).astype(np.float32),
            left_events=record.left_events,
            right_events=record.right_events,
        )
        for record in records
    ]


def context_features(x: np.ndarray) -> np.ndarray:
    indices = np.arange(len(x))
    parts = [x[np.clip(indices + offset, 0, len(x) - 1)] for offset in CONTEXT_OFFSETS]
    return np.concatenate(parts, axis=1)


def frame_labels(length: int, events: np.ndarray, radius: int = 1) -> np.ndarray:
    labels = np.zeros(length, dtype=np.int8)
    for event in events:
        labels[max(0, event - radius) : min(length, event + radius + 1)] = 1
    return labels


def side_events(record: SequenceRecord, side: int) -> np.ndarray:
    return (record.left_events, record.right_events)[side]


def supervised_mask(length: int, events: np.ndarray) -> np.ndarray:
    return frame_labels(length, events, radius=SUPERVISED_RADIUS).astype(bool)


def require_force_coverage(records: list[SequenceRecord], subjects: list[str], scope: str) -> None:
    labeled = {record.subject for record in records if len(record.left_events) or len(record.right_events)}
    missing = set(subjects) - labeled
    if missing:
        raise RuntimeError(f"{scope} participants without force-confirmed events: {sorted(missing)}")


def fit_hist(records: list[SequenceRecord]) -> dict:
    x_parts = [context_features(record.x) for record in records]
    models = []
    for side in (0, 1):
        masks = [supervised_mask(len(record.x), side_events(record, side)) for record in records]
        x = np.concatenate([features[mask] for features, mask in zip(x_parts, masks)])
        y = np.concatenate(
            [frame_labels(len(record.x), side_events(record, side))[mask]
             for record, mask in zip(records, masks)]
        )
        weights = np.where(y == 1, 20.0, 1.0)
        model = HistGradientBoostingClassifier(
            learning_rate=0.07,
            max_iter=130,
            max_leaf_nodes=15,
            min_samples_leaf=30,
            l2_regularization=2.0,
            random_state=SEED,
            early_stopping=False,
        )
        model.fit(x, y, sample_weight=weights)
        models.append(model)
    return {"models": models}


def predict_hist(bundle: dict, records: list[SequenceRecord]) -> list[np.ndarray]:
    predictions = []
    for record in records:
        x = context_features(record.x)
        probability = np.column_stack(
            [model.predict_proba(x)[:, 1] for model in bundle["models"]]
        )
        predictions.append(probability.astype(np.float32))
    return predictions


class ResidualBlock(nn.Module):
    def __init__(self, channels: int, dilation: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(4, channels),
            nn.GELU(),
            nn.Dropout(0.10),
        )

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        return values + self.network(values)


class LandingTCN(nn.Module):
    def __init__(self, input_features: int, channels: int = 48):
        super().__init__()
        self.input_projection = nn.Conv1d(input_features, channels, 1)
        self.temporal = nn.Sequential(
            ResidualBlock(channels, 1),
            ResidualBlock(channels, 2),
            ResidualBlock(channels, 4),
            ResidualBlock(channels, 8),
        )
        self.head = nn.Conv1d(channels, 2, 1)

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        hidden = self.input_projection(values.transpose(1, 2))
        return self.head(self.temporal(hidden))


def pad_records(records: list[SequenceRecord]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    max_length = max(len(record.x) for record in records)
    x = np.zeros((len(records), max_length, len(FEATURE_NAMES)), dtype=np.float32)
    target = np.zeros((len(records), 2, max_length), dtype=np.float32)
    mask = np.zeros_like(target)
    sample = np.arange(max_length)
    sigma = 1.5
    for row, record in enumerate(records):
        length = len(record.x)
        x[row, :length] = record.x
        for side, events in enumerate((record.left_events, record.right_events)):
            mask[row, side, :length] = supervised_mask(length, events)
            for event in events:
                target[row, side] = np.maximum(
                    target[row, side],
                    np.exp(-0.5 * ((sample - int(event)) / sigma) ** 2),
                )
        target[row, :, length:] = 0.0
    return x, target, mask


def fit_tcn(records: list[SequenceRecord], epochs: int = 24) -> LandingTCN:
    seed_everything(SEED)
    records = [record for record in records if len(record.left_events) or len(record.right_events)]
    x, target, mask = pad_records(records)
    dataset = TensorDataset(
        torch.tensor(x), torch.tensor(target), torch.tensor(mask)
    )
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(SEED),
    )
    model = LandingTCN(len(FEATURE_NAMES))
    optimizer = torch.optim.AdamW(model.parameters(), lr=8e-4, weight_decay=4e-3)
    positive_weight = torch.tensor([18.0, 18.0]).view(1, 2, 1)
    for epoch in range(epochs):
        model.train()
        losses = []
        for batch_x, batch_target, batch_mask in loader:
            logits = model(batch_x)
            loss_raw = nn.functional.binary_cross_entropy_with_logits(
                logits,
                batch_target,
                reduction="none",
                pos_weight=positive_weight,
            )
            loss = (loss_raw * batch_mask).sum() / batch_mask.sum()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            losses.append(float(loss.detach()))
        if epoch in {0, 5, 11, 17, epochs - 1}:
            print(json.dumps({"epoch": epoch + 1, "loss": float(np.mean(losses))}), flush=True)
    return model.eval()


def predict_tcn(model: nn.Module, records: list[SequenceRecord]) -> list[np.ndarray]:
    predictions = []
    model.eval()
    with torch.no_grad():
        for record in records:
            logits = model(torch.tensor(record.x[None], dtype=torch.float32))
            probability = torch.sigmoid(logits)[0].transpose(0, 1).numpy()
            predictions.append(probability.astype(np.float32))
    return predictions


def predicted_events(probability: np.ndarray, threshold: float, distance: int) -> tuple[np.ndarray, np.ndarray]:
    output = []
    for side in range(2):
        peaks, _ = find_peaks(
            probability[:, side],
            height=threshold,
            distance=distance,
            prominence=0.01,
        )
        peaks = peaks[(peaks >= 3) & (peaks < len(probability) - 3)]
        output.append(peaks.astype(np.int64))
    return output[0], output[1]


def match_events(truth: np.ndarray, prediction: np.ndarray, tolerance: int) -> tuple[int, int, int, list[int]]:
    candidates = []
    for truth_index, truth_value in enumerate(truth):
        for prediction_index, prediction_value in enumerate(prediction):
            error = abs(int(prediction_value) - int(truth_value))
            if error <= tolerance:
                candidates.append((error, truth_index, prediction_index))
    used_truth: set[int] = set()
    used_prediction: set[int] = set()
    errors = []
    for error, truth_index, prediction_index in sorted(candidates):
        if truth_index in used_truth or prediction_index in used_prediction:
            continue
        used_truth.add(truth_index)
        used_prediction.add(prediction_index)
        errors.append(error)
    tp = len(errors)
    return tp, len(prediction) - tp, len(truth) - tp, errors


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else (2.0 * tp) / denominator


def evaluate(
    records: list[SequenceRecord],
    probabilities: list[np.ndarray],
    threshold: float,
    distance: int,
    tolerance: int,
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rows = []
    for record, probability in zip(records, probabilities):
        pred_left, pred_right = predicted_events(probability, threshold, distance)
        for side, truth, prediction in (
            ("left", record.left_events, pred_left),
            ("right", record.right_events, pred_right),
        ):
            if not len(truth):
                continue
            inside = supervised_mask(len(probability), truth)[prediction]
            scored_prediction = prediction[inside]
            tp, fp, fn, errors = match_events(truth, scored_prediction, tolerance)
            rows.append(
                {
                    "subject": record.subject,
                    "session": record.session,
                    "speed": record.speed,
                    "source": record.source,
                    "side": side,
                    "truth_events": len(truth),
                    "predicted_events": len(scored_prediction),
                    "unscored_predictions": int((~inside).sum()),
                    "tp": tp,
                    "fp": fp,
                    "fn": fn,
                    "absolute_error_samples": json.dumps(errors),
                }
            )
    table = pd.DataFrame(rows)
    pooled_tp = int(table.tp.sum())
    pooled_fp = int(table.fp.sum())
    pooled_fn = int(table.fn.sum())
    subject_metrics = []
    for subject, group in table.groupby("subject"):
        tp, fp, fn = int(group.tp.sum()), int(group.fp.sum()), int(group.fn.sum())
        subject_metrics.append(
            {
                "subject": subject,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "f1": f1_from_counts(tp, fp, fn),
                "recall": tp / max(1, tp + fn),
            }
        )
    subject_table = pd.DataFrame(subject_metrics)
    all_errors = []
    for value in table.absolute_error_samples:
        all_errors.extend(json.loads(value))
    metrics = {
        "tolerance_samples": tolerance,
        "tolerance_ms": tolerance * 10,
        "threshold": threshold,
        "minimum_peak_distance_samples": distance,
        "truth_events": pooled_tp + pooled_fn,
        "predicted_events": pooled_tp + pooled_fp,
        "tp": pooled_tp,
        "fp": pooled_fp,
        "fn": pooled_fn,
        "pooled_f1": f1_from_counts(pooled_tp, pooled_fp, pooled_fn),
        "pooled_precision": pooled_tp / max(1, pooled_tp + pooled_fp),
        "pooled_recall": pooled_tp / max(1, pooled_tp + pooled_fn),
        "participant_macro_f1": float(subject_table.f1.mean()),
        "participant_min_f1": float(subject_table.f1.min()),
        "matched_mae_ms": None if not all_errors else float(np.mean(all_errors) * 10.0),
    }
    return metrics, subject_table, table


def tune(
    records: list[SequenceRecord], probabilities: list[np.ndarray]
) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    rows = []
    participant_tables = []
    for threshold in np.linspace(0.10, 0.90, 17):
        for distance in (15, 20, 25, 30):
            metrics, participants, _ = evaluate(
                records, probabilities, float(threshold), distance, tolerance=2
            )
            rows.append(metrics)
            participants = participants.copy()
            participants["threshold"] = threshold
            participants["distance"] = distance
            participant_tables.append(participants)
    grid = pd.DataFrame(rows).sort_values(
        ["participant_macro_f1", "pooled_f1", "matched_mae_ms"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    best = grid.iloc[0].to_dict()
    selected_participants = pd.concat(participant_tables, ignore_index=True)
    selected_participants = selected_participants[
        np.isclose(selected_participants.threshold, best["threshold"])
        & (selected_participants.distance == int(best["minimum_peak_distance_samples"]))
    ]
    return best, grid, selected_participants


def training_inventory(records: list[SequenceRecord], split: str) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "split": split,
                "subject": record.subject,
                "session": record.session,
                "speed": record.speed,
                "frames": len(record.x),
                "left_events": len(record.left_events),
                "right_events": len(record.right_events),
                "source": record.source,
            }
            for record in records
        ]
    )


def train() -> None:
    torch.set_num_threads(4)
    protocol = load_protocol()
    train_subjects = list(protocol["train_subjects"])
    validation_subjects = list(protocol["validation_subjects"])
    test_subjects = set(protocol["test_subjects"])
    if set(train_subjects) & set(validation_subjects) or (
        set(train_subjects) | set(validation_subjects)
    ) & test_subjects:
        raise RuntimeError("Participant split overlap")
    if (ARTIFACTS / "MODEL_FREEZE.json").exists():
        raise RuntimeError("A frozen run already exists in this output directory")

    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    REPORTS.mkdir(parents=True, exist_ok=True)
    train_records, train_parse = load_sequences(train_subjects, "train")
    validation_records, validation_parse = load_sequences(validation_subjects, "validation")
    if any(record.subject in test_subjects for record in train_records + validation_records):
        raise RuntimeError("Test participant accessed before freeze")
    parse_report = pd.concat([train_parse, validation_parse], ignore_index=True)
    parse_report.to_csv(REPORTS / "train_validation_parse_audit.csv", index=False)
    inventory = pd.concat(
        [training_inventory(train_records, "train"), training_inventory(validation_records, "validation")],
        ignore_index=True,
    )
    inventory.to_csv(REPORTS / "train_validation_inventory.csv", index=False)
    require_force_coverage(train_records, train_subjects, "train")
    require_force_coverage(validation_records, validation_subjects, "validation")

    mean, std = normalization(train_records)
    train_normalized = normalized(train_records, mean, std)
    validation_normalized = normalized(validation_records, mean, std)

    print(json.dumps({"stage": "fit_hist", "files": len(train_records)}), flush=True)
    hist = fit_hist(train_normalized)
    hist_path = ARTIFACTS / "hist_gradient_boosting.joblib"
    joblib.dump(
        {
            "kind": "hist_gradient_boosting",
            "models": hist["models"],
            "mean": mean,
            "std": std,
            "feature_names": FEATURE_NAMES,
            "context_offsets": CONTEXT_OFFSETS,
            "train_subjects": train_subjects,
        },
        hist_path,
        compress=3,
    )
    hist_probability = predict_hist(hist, validation_normalized)
    hist_best, hist_grid, hist_participants = tune(validation_normalized, hist_probability)
    hist_grid.to_csv(REPORTS / "validation_hist_threshold_grid.csv", index=False)
    hist_participants.to_csv(REPORTS / "validation_hist_by_participant.csv", index=False)

    print(json.dumps({"stage": "fit_tcn", "files": len(train_records)}), flush=True)
    tcn = fit_tcn(train_normalized)
    tcn_path = ARTIFACTS / "temporal_tcn.pt"
    torch.save(
        {
            "kind": "temporal_tcn",
            "model_state_dict": tcn.state_dict(),
            "input_features": len(FEATURE_NAMES),
            "mean": torch.tensor(mean),
            "std": torch.tensor(std),
            "feature_names": FEATURE_NAMES,
            "train_subjects": train_subjects,
        },
        tcn_path,
    )
    tcn_probability = predict_tcn(tcn, validation_normalized)
    tcn_best, tcn_grid, tcn_participants = tune(validation_normalized, tcn_probability)
    tcn_grid.to_csv(REPORTS / "validation_tcn_threshold_grid.csv", index=False)
    tcn_participants.to_csv(REPORTS / "validation_tcn_by_participant.csv", index=False)

    candidates = pd.DataFrame(
        [
            {"candidate": "hist_gradient_boosting", **hist_best},
            {"candidate": "temporal_tcn", **tcn_best},
        ]
    ).sort_values(
        ["participant_macro_f1", "pooled_f1", "matched_mae_ms"],
        ascending=[False, False, True],
    ).reset_index(drop=True)
    candidates.to_csv(REPORTS / "validation_candidate_summary.csv", index=False)
    selected = str(candidates.iloc[0].candidate)
    selected_path = hist_path if selected == "hist_gradient_boosting" else tcn_path
    freeze = {
        "status": "FROZEN_BEFORE_TEST_ACCESS",
        "created_kst": local_timestamp(),
        "selected_candidate": selected,
        "selected_artifact": str(selected_path),
        "selected_artifact_sha256": sha256(selected_path),
        "selected_threshold": float(candidates.iloc[0].threshold),
        "selected_minimum_peak_distance_samples": int(candidates.iloc[0].minimum_peak_distance_samples),
        "selection_metric": "participant_macro_validation_f1_at_20ms",
        "validation_metrics": json.loads(candidates.to_json(orient="records")),
        "train_subjects": train_subjects,
        "validation_subjects": validation_subjects,
        "locked_test_subjects": sorted(test_subjects),
        "train_files": len(train_records),
        "validation_files": len(validation_records),
        "test_access_before_freeze": False,
        "protocol_sha256": protocol_hashes(),
        "pipeline_sha256": sha256(Path(__file__)),
        "evaluation_scope": protocol["evaluation_scope"],
        "test_prohibition": protocol["test_policy"],
    }
    (ARTIFACTS / "MODEL_FREEZE.json").write_text(
        json.dumps(freeze, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(freeze, ensure_ascii=False, indent=2), flush=True)


def load_selected(freeze: dict, records: list[SequenceRecord]) -> list[np.ndarray]:
    selected = freeze["selected_candidate"]
    if selected == "hist_gradient_boosting":
        bundle = joblib.load(freeze["selected_artifact"])
        prepared = normalized(records, bundle["mean"], bundle["std"])
        return predict_hist(bundle, prepared)
    bundle = torch.load(freeze["selected_artifact"], map_location="cpu", weights_only=False)
    model = LandingTCN(int(bundle["input_features"]))
    model.load_state_dict(bundle["model_state_dict"])
    prepared = normalized(
        records,
        bundle["mean"].numpy(),
        bundle["std"].numpy(),
    )
    return predict_tcn(model.eval(), prepared)


def test() -> None:
    torch.set_num_threads(4)
    protocol = load_protocol()
    report_path = REPORTS / "LOCKED_TEST_REPORT.json"
    if report_path.exists():
        raise RuntimeError("The locked test was already scored; read the saved report")
    freeze_path = ARTIFACTS / "MODEL_FREEZE.json"
    if not freeze_path.exists():
        raise RuntimeError("Model must be frozen before test data are opened")
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    if freeze.get("status") != "FROZEN_BEFORE_TEST_ACCESS":
        raise RuntimeError("Invalid freeze status")
    test_subjects = list(protocol["test_subjects"])
    if sorted(test_subjects) != sorted(freeze["locked_test_subjects"]):
        raise RuntimeError("Test subject set changed after freeze")
    if freeze["protocol_sha256"] != protocol_hashes() or freeze["pipeline_sha256"] != sha256(Path(__file__)):
        raise RuntimeError("Protocol or pipeline changed after freeze")
    if sha256(Path(freeze["selected_artifact"])) != freeze["selected_artifact_sha256"]:
        raise RuntimeError("Artifact changed after freeze")
    test_records, parse_audit = load_sequences(test_subjects, "test_locked")
    require_force_coverage(test_records, test_subjects, "test")
    parse_audit.to_csv(REPORTS / "locked_test_parse_audit.csv", index=False)
    training_inventory(test_records, "test_locked").to_csv(
        REPORTS / "locked_test_inventory.csv", index=False
    )
    probability = load_selected(freeze, test_records)
    threshold = float(freeze["selected_threshold"])
    distance = int(freeze["selected_minimum_peak_distance_samples"])
    tolerance_reports = {}
    participant_tables = []
    tolerances_ms = sorted([protocol["primary_tolerance_ms"], *protocol["secondary_tolerances_ms"]])
    for tolerance_ms in tolerances_ms:
        metrics, participants, events = evaluate(
            test_records, probability, threshold, distance, tolerance=tolerance_ms // 10
        )
        tolerance_reports[f"{tolerance_ms}ms"] = metrics
        participants["tolerance_ms"] = tolerance_ms
        participant_tables.append(participants)
        if tolerance_ms == protocol["primary_tolerance_ms"]:
            events.to_csv(REPORTS / "locked_test_event_matches_20ms.csv", index=False)
    pd.concat(participant_tables, ignore_index=True).to_csv(
        REPORTS / "locked_test_by_participant.csv", index=False
    )
    report = {
        "status": "LOCKED_TEST_COMPLETE_NO_REFIT",
        "evaluated_kst": local_timestamp(),
        "selected_candidate": freeze["selected_candidate"],
        "artifact_sha256_verified": True,
        "test_subjects": test_subjects,
        "test_files": len(test_records),
        "threshold_frozen_from_validation": threshold,
        "minimum_peak_distance_frozen_from_validation": distance,
        "metrics": tolerance_reports,
        "primary_20ms": tolerance_reports["20ms"],
        "evaluation_scope": protocol["evaluation_scope"],
        "training_or_tuning_on_test": False,
        "scope_warning": (
            "This is marker-domain external training/evaluation. RGB markerless-video "
            "performance requires a separate pose-adapter validation."
        ),
    }
    report_path.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "test"))
    args = parser.parse_args()
    if args.command == "train":
        train()
    else:
        test()


if __name__ == "__main__":
    main()
