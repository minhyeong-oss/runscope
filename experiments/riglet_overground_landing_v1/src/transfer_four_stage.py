from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

import pipeline as riglet

for experiment in ("boundary_regression_v1", "temporal_tcn_v1", "hybrid_v1"):
    sys.path.insert(0, str(riglet.ROOT / "experiments" / experiment / "src"))

import evaluate_hybrid as hybrid
import prepare_sequences as sequence
import train_boundary_regression as boundary
import train_tcn as tcn


ARTIFACTS = riglet.EXPERIMENT / "artifacts/transfer_four_stage_70_15_15"
REPORTS = riglet.EXPERIMENT / "reports/transfer_four_stage_70_15_15"
TCN_BASE = tcn.EXPERIMENT / "artifacts/temporal_tcn_v1.pt"
RIDGE_BASE = boundary.EXPERIMENT / "artifacts/boundary_regression_v1.joblib"
HYBRID_BASE = riglet.ROOT / "experiments/hybrid_v1/artifacts/hybrid_v1.json"
MARKERS = {"hip": "HJC", "knee": "KJC", "ankle": "AJC", "heel": "HEE", "foot_index": "TOE", "shoulder": "SJC"}


@dataclass
class Stride:
    subject: str
    trial: str
    side: str
    features: dict[str, float]
    x: np.ndarray
    sample_times: np.ndarray
    targets: np.ndarray
    scorable_times: np.ndarray
    previous_off: float
    start_time: float


def frame_labels(times: np.ndarray, targets: np.ndarray) -> np.ndarray:
    ic, propulsion, toe_off, _ = targets
    edges = np.array([ic, ic + 0.030, propulsion, toe_off])
    return np.array([4, 1, 2, 3, 4])[np.searchsorted(edges, times + 1e-8, side="right")]


def read_trial(path: Path) -> tuple[pd.DataFrame, dict, np.ndarray, dict]:
    skip, count, layout = riglet.read_layout(path)
    groups = ["PELVISO", *(side + marker for side in "LR" for marker in MARKERS.values()),
              "LGroundReactionForce", "RGroundReactionForce"]
    cols = {("Time", ""): layout[("Time", "")]}
    cols.update({(group, axis): layout[(group, axis)] for group in groups for axis in "YZ"})
    table = pd.read_csv(path, header=None, skiprows=skip, nrows=count, usecols=list(cols.values()))
    table = table.apply(pd.to_numeric, errors="coerce")
    time = table[cols[("Time", "")]].to_numpy()
    if len(time) < 24 or not np.allclose(np.diff(time), 0.01, atol=0.0001, rtol=0):
        raise ValueError("Unexpected marker sample times")
    pose = pd.DataFrame({"fps": np.full(len(time), 100.0)})
    grf = {}
    for side in ("left", "right"):
        for name, marker in MARKERS.items():
            for axis, camera_axis, sign in (("Y", "x", 1), ("Z", "y", -1)):
                values = table[cols[(side[0].upper() + marker, axis)]]
                pose[f"{side}_{name}_{camera_axis}"] = sign * values
            if name in ("heel", "foot_index"):
                pose[f"{side}_{name}_visibility"] = pose[[f"{side}_{name}_x", f"{side}_{name}_y"]].notna().all(axis=1).astype(float)
        grf[side] = tuple(table[cols[(f"{side[0].upper()}GroundReactionForce", axis)]].to_numpy() for axis in "YZ")
    if pose.isna().all().any():
        raise ValueError("Missing complete marker channel")
    pelvis = table[cols[("PELVISO", "Y")]].interpolate(limit_direction="both").to_numpy()
    travel_speed = float(np.median(np.diff(pelvis)) / 10.0)
    if not np.isfinite(travel_speed) or abs(travel_speed) < 0.5:
        raise ValueError("Invalid travel speed")
    # The original feature functions read nose_x only to resolve travel sign.
    pose["nose_x"] = (pose.left_hip_x + pose.right_hip_x) / 2 + np.sign(travel_speed)
    pose.attrs["travel_speed"] = travel_speed
    with path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.reader(handle)
        header = [next(reader) for _ in range(skip - 3)]
    events = {row[0]: np.array([float(value) for value in row[1:] if value])
              for row in header if row and row[0].endswith(("_Foot_Strike", "_Foot_Off"))}
    return pose, grf, time, events


def load_strides(subjects: list[str], names: list[str], scope: str) -> tuple[list[Stride], dict]:
    rows = []
    audit = dict(trials=0, parsed_trials=0, force_contacts=0, reference_strides=0, matched_strides=0)
    for index, path in enumerate(riglet.csv_paths(set(subjects)), start=1):
        audit["trials"] += 1
        try:
            pose, grf, time, events = read_trial(path)
        except (KeyError, ValueError, StopIteration, pd.errors.ParserError):
            continue
        audit["parsed_trials"] += 1
        subject = path.relative_to(riglet.DATA_ROOT).parts[0]
        speed = pose.attrs["travel_speed"]
        for side in ("left", "right"):
            ap, vertical = grf[side]
            force_contacts = riglet.force_events(vertical)
            audit["force_contacts"] += len(force_contacts)
            if not len(force_contacts):
                continue
            peaks, _, direction = boundary.detect_contacts(pose, side)
            signals, _ = sequence.trial_features(pose, side)
            following = events.get(side.title() + "_Foot_Strike", np.empty(0))
            prior_off = events.get(side.title() + "_Foot_Off", np.empty(0))
            ap = ap * np.sign(speed)
            vertical = np.abs(np.nan_to_num(vertical))
            contact = vertical >= max(0.05 * np.max(vertical), 0.5)
            for ic in force_contacts:
                release = np.flatnonzero(~contact[ic:])
                if not len(release) or release[0] < 8:
                    continue
                toe_off = ic + release[0]
                crossings = np.flatnonzero((ap[ic+3:toe_off-2] < 0) & (ap[ic+4:toe_off-1] >= 0)) + ic + 4
                next_candidates = following[(following > time[toe_off]) & (following <= time[-1])]
                if not len(crossings) or not len(next_candidates):
                    continue
                next_contact = float(next_candidates[0])
                audit["reference_strides"] += 1
                reference = np.array([time[ic], time[crossings[0]], time[toe_off], next_contact])
                pairs = [(int(a), int(b)) for a, b in zip(peaks[:-1], peaks[1:])
                         if abs(time[a] - time[ic]) <= 0.15 and abs(time[b] - next_contact) <= 0.15
                         and 0.45 <= time[b] - time[a] <= 1.20 and a >= 12]
                if not pairs:
                    continue
                start, end = min(pairs, key=lambda ab: abs(time[ab[0]] - time[ic]) + abs(time[ab[1]] - next_contact))
                offsets = reference - time[start]
                positions = np.linspace(start - 12, end, 64)
                samples = np.interp(positions, np.arange(len(time)), time) - time[start]
                x = np.column_stack([sequence.resample(signals[name], positions) for name in names]).astype(np.float32)
                native = time[start-12:end+1] - time[start]
                # Report current-stride phase F1 on the interval that the candidate
                # covers, using force first and the annotated next contact as its limit.
                native = native[(native >= offsets[0] - 1e-8) & (native < offsets[3] - 1e-8)]
                prev = prior_off[prior_off < time[ic]]
                features = boundary.sample_features(pose, start, end, side, direction, abs(speed))
                rows.append(Stride(subject, str(path.relative_to(riglet.DATA_ROOT)), side, features, x,
                                   samples, offsets, native, float(prev[-1] - time[start]) if len(prev) else offsets[0],
                                   float(time[start])))
                audit["matched_strides"] += 1
        if index % 200 == 0:
            print(scope, index, audit, flush=True)
    if set(subjects) != {row.subject for row in rows}:
        raise RuntimeError(f"Missing matched strides from {scope} participants")
    print(scope, audit, flush=True)
    return rows, audit


def arrays(rows: list[Stride], base: dict) -> tuple[np.ndarray, np.ndarray]:
    raw = np.stack([row.x for row in rows])
    mean, std = (base[key].numpy() for key in ("normalization_mean", "normalization_std"))
    x = (raw - mean) / std
    y = []
    for row in rows:
        labels = frame_labels(row.sample_times, row.targets)
        valid = (row.sample_times >= row.previous_off) & (row.sample_times < row.targets[3])
        y.append(np.where(valid, labels - 1, -1))
    return x, np.stack(y)


def finetune(model: nn.Module, x: np.ndarray, y: np.ndarray) -> None:
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-3)
    loss_fn = nn.CrossEntropyLoss(tcn.class_weights(y[y >= 0] + 1), ignore_index=-1, label_smoothing=0.02)
    data = TensorDataset(torch.from_numpy(x), torch.from_numpy(y).long())
    loader = DataLoader(data, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(riglet.SEED))
    model.train()
    for epoch in range(18):
        for features, targets in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(features).reshape(-1, 4), targets.reshape(-1))
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
        if epoch in (0, 5, 11, 17):
            print(f"TCN epoch {epoch + 1}/18  loss {float(loss.detach()):.4f}", flush=True)
    model.eval()


def predict(rows: list[Stride], x: np.ndarray, model: nn.Module, ridge, feature_names: list[str], weights: np.ndarray) -> dict:
    table = pd.DataFrame([row.features for row in rows])
    offsets = boundary.constrain(ridge.predict(table[feature_names].to_numpy()))
    ridge_labels = np.stack([frame_labels(row.sample_times, prediction) for row, prediction in zip(rows, offsets)])
    with torch.no_grad():
        tcn_logits = model(torch.from_numpy(x)).numpy()
    return {"ridge": ridge_labels,
            "tcn": np.stack([tcn.monotonic_decode(item) for item in tcn_logits]),
            "hybrid": hybrid.decoded_hybrid(hybrid.softmax(tcn_logits), hybrid.boundary_probabilities(table, offsets, 64), weights)}


def score(rows: list[Stride], prediction: np.ndarray) -> dict:
    by_subject = {}
    all_truth, all_prediction = [], []
    for subject in sorted({row.subject for row in rows}):
        truth, labels = [], []
        for row, predicted in zip(rows, prediction):
            if row.subject != subject:
                continue
            index = np.abs(row.scorable_times[:, None] - row.sample_times).argmin(axis=1)
            truth.extend(frame_labels(row.scorable_times, row.targets))
            labels.extend(predicted[index])
        scores = f1_score(truth, labels, labels=[1, 2, 3, 4], average=None, zero_division=0)
        by_subject[subject] = {**dict(zip(boundary.STAGES.values(), scores.tolist())), "macro_f1": float(scores.mean())}
        all_truth.extend(truth)
        all_prediction.extend(labels)
    metrics = {key: float(np.mean([result[key] for result in by_subject.values()])) for key in next(iter(by_subject.values()))}
    return {"participant_macro": metrics, "pooled": tcn.metrics(np.array(all_truth), np.array(all_prediction)),
            "by_participant": by_subject, "scored_frames_at_100hz": len(all_truth)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("train", "test"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    tcn.seed_everything(riglet.SEED)
    protocol = riglet.load_protocol()
    split = [protocol[f"{name}_subjects"] for name in ("train", "validation", "test")]
    if sum(map(len, split)) != len(set().union(*split)):
        raise RuntimeError("Participant overlap")
    REPORTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    freeze_path = ARTIFACTS / "FREEZE.json"
    local_model_path = ARTIFACTS / "riglet_tcn.pt"
    local_ridge_path = ARTIFACTS / "riglet_ridge.joblib"
    test_path = REPORTS / "LOCKED_TEST_REPORT.json"
    parents = {path.name: riglet.sha256(path) for path in (TCN_BASE, RIDGE_BASE, HYBRID_BASE)}
    base = torch.load(TCN_BASE, map_location="cpu", weights_only=True)
    original_ridge = joblib.load(RIDGE_BASE)
    weights = np.array(json.loads(HYBRID_BASE.read_text())["classwise_tcn_weights"])
    model = tcn.RunScopeTCN(base["input_features"])
    names = base["feature_names"]
    feature_names = original_ridge["feature_names"]
    model.load_state_dict(base["model_state_dict"])
    model.eval()
    if args.command == "train":
        if freeze_path.exists():
            raise RuntimeError("Run already frozen")
        train, train_audit = load_strides(split[0], names, "train")
        valid, valid_audit = load_strides(split[1], names, "validation")
        x_train, y_train = arrays(train, base)
        x_valid, _ = arrays(valid, base)
        baseline = predict(valid, x_valid, model, original_ridge["model"], feature_names, weights)
        ridge = boundary.make_model("ridge")
        ridge.fit(pd.DataFrame([r.features for r in train])[feature_names].to_numpy(), np.stack([r.targets for r in train]))
        finetune(model, x_train, y_train)
        validation = {name: score(valid, labels) for name, labels in predict(valid, x_valid, model, ridge, feature_names, weights).items()}
        selected = max(validation, key=lambda name: validation[name]["participant_macro"]["macro_f1"])
        torch.save(model.state_dict(), local_model_path)
        joblib.dump(ridge, local_ridge_path)
        freeze = {"selected": selected, "split": split, "source_models": parents,
                  "protocol": riglet.protocol_hashes(), "code": riglet.sha256(Path(__file__)),
                  "artifacts": [riglet.sha256(p) for p in (local_model_path, local_ridge_path)],
                  "train_audit": train_audit, "validation_audit": valid_audit,
                  "validation": validation, "frozen_twente_validation": {k: score(valid, v) for k, v in baseline.items()}}
        freeze_path.write_text(json.dumps(freeze, indent=2))
        print("Validation", {k: v["participant_macro"] for k,v in validation.items()}, "selected", selected, flush=True)
    else:
        if test_path.exists():
            raise RuntimeError("Locked test was already scored")
        freeze = json.loads(freeze_path.read_text())
        if (freeze["split"] != split or freeze["source_models"] != parents
                or freeze["protocol"] != riglet.protocol_hashes() or freeze["code"] != riglet.sha256(Path(__file__))
                or freeze["artifacts"] != [riglet.sha256(p) for p in (local_model_path, local_ridge_path)]):
            raise RuntimeError("Frozen artifacts or protocol changed")
        test, audit = load_strides(split[2], names, "test")
        x, _ = arrays(test, base)
        model.load_state_dict(torch.load(local_model_path, map_location="cpu", weights_only=True))
        all_labels = predict(test, x, model, joblib.load(local_ridge_path), feature_names, weights)
        selected = freeze["selected"]
        metrics = score(test, all_labels[selected])
        examples = []
        for row, labels in zip(test, all_labels[selected]):
            sample_times = row.sample_times + row.start_time
            examples.append({"trial": row.trial, "side": row.side, "sample_times_s": sample_times.tolist(),
                             "predicted_phases": labels.tolist(), "force_reference_s": (row.targets + row.start_time).tolist()})
        (REPORTS / "locked_test_strides.json").write_text(json.dumps(examples))
        report = {"selected": selected, "test_audit": audit, "metrics": metrics,
                  "scope": "100 Hz sagittal markers, matched strides on covered native frames; recovery ends at an author marker-derived next contact. Test participants were used in the earlier Riglet Landing report and are withheld from transfer fitting and model selection."}
        test_path.write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
