from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch
from scipy.io import loadmat
from scipy.optimize import linear_sum_assignment

from transfer_four_stage import HYBRID_BASE, RIDGE_BASE, TCN_BASE, boundary, hybrid, riglet, sequence, tcn


REPORTS = riglet.EXPERIMENT / "reports/twente_historical_transfer_v1"
ARTIFACTS = riglet.EXPERIMENT / "artifacts/transfer_four_stage_70_15_15"
AUDIT = riglet.ROOT / "experiments/landing_failure_audit_v1/reports/force_event_failure_audit.csv"
sys.path.insert(0, str(riglet.ROOT / "experiments/landing_event_v3/src"))
import evaluate_historical_test as historical


MODELS = ("twente_tcn", "riglet_tcn", "twente_hybrid", "riglet_tcn_in_twente_hybrid")
KEYS = ["subject", "run", "side"]


def prepare_candidates(base: dict) -> tuple[pd.DataFrame, np.ndarray, dict[tuple[str, int], np.ndarray]]:
    rows, inputs, trial_times = [], [], {}
    for subject, run in historical.TRIALS:
        path = historical.POSE_ROOT / f"{subject}_run{run}_side_10s_to_22s_mediapipe.csv"
        pose = pd.read_csv(path)
        fps = float(pose.fps.iloc[0])
        source_times = pose.source_time_s.to_numpy()
        trial_times[subject, run] = source_times
        for side in ("left", "right"):
            peaks, _, direction = boundary.detect_contacts(pose, side)
            signals, _ = sequence.trial_features(pose, side)
            if list(signals) != base["feature_names"]:
                raise RuntimeError("TCN feature schema mismatch")
            for start, end in zip(peaks[:-1], peaks[1:]):
                duration = (end - start) / fps
                if not 0.45 <= duration <= 1.20:
                    continue
                positions = np.linspace(max(0, start - 0.12 * fps), end, 64)
                x = np.column_stack([sequence.resample(signals[name], positions) for name in base["feature_names"]])
                if not np.isfinite(x).all():
                    raise RuntimeError(f"Nonfinite pose features in {path.name}")
                features = boundary.sample_features(pose, int(start), int(end), side, direction, historical.SPEEDS[run])
                rows.append({"subject": subject, "run": run, "side": side, "fps": fps, "start": int(start),
                             "start_s": float(source_times[start]), "sample_times": np.interp(positions, np.arange(len(pose)), source_times),
                             **features})
                inputs.append(x)
    return pd.DataFrame(rows), np.stack(inputs).astype(np.float32), trial_times


def infer(candidates: pd.DataFrame, x: np.ndarray, header: dict, transferred: dict) -> dict[str, np.ndarray]:
    ridge = joblib.load(RIDGE_BASE)
    weights = np.array(json.loads(HYBRID_BASE.read_text())["classwise_tcn_weights"])
    boundary_probability = hybrid.boundary_probabilities(candidates, ridge["model"].predict(candidates[ridge["feature_names"]].to_numpy()), 64)
    x = (x - header["normalization_mean"].numpy()) / header["normalization_std"].numpy()
    model = tcn.RunScopeTCN(header["input_features"]).eval()
    predictions = {}
    for standalone, combined, state in ((MODELS[0], MODELS[2], header["model_state_dict"]),
                                        (MODELS[1], MODELS[3], transferred)):
        model.load_state_dict(state)
        with torch.inference_mode():
            logits = model(torch.from_numpy(x)).numpy()
        predictions[standalone] = np.stack([tcn.monotonic_decode(item) for item in logits])
        predictions[combined] = hybrid.decoded_hybrid(hybrid.softmax(logits), boundary_probability, weights)
    return predictions


def score_frames(candidates: pd.DataFrame, predictions: dict, trial_times: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    pairs = pd.read_csv(historical.EXPERIMENT / "artifacts/historical_test_matched_strides.csv")
    candidates = candidates.copy()
    candidates["candidate_id"] = np.arange(len(candidates))
    candidates["key_s"] = candidates.start_s.round(8)
    pairs["key_s"] = pairs.detected_start_source_time_s.round(8)
    pairs = pairs[[*KEYS, "key_s", "sync_offset_s", "target_ic_offset_s"]].merge(
        candidates, on=[*KEYS, "key_s"], how="left", validate="one_to_one"
    )
    if pairs.candidate_id.isna().any():
        raise RuntimeError("Cannot reproduce the frozen Twente comparison candidates")
    rows, matched_onsets = [], []
    for (subject, run), group in pairs.groupby(["subject", "run"]):
        data = loadmat(historical.mat_path(subject, run), simplify_cells=True, variable_names=["Datastr"])["Datastr"]
        rate = float(data["Force"]["FrameRate"])
        mass = float(data["Info"]["subjMass"])
        for side, strides in group.groupby("side"):
            events = boundary.force_strides(data["Force"][side.capitalize() + "ForceData"], rate, mass)
            for row in strides.itertuples(index=False):
                force_ic = row.start_s + row.sync_offset_s + row.target_ic_offset_s
                matching = [event for event in events if abs(event["initial_contact_s"] - force_ic) < 1e-6]
                if len(matching) != 1:
                    raise RuntimeError(f"Force match failed for {subject}/{run}/{side}/{row.start}")
                event = matching[0]
                edges = np.array([event[key] for key in ("initial_contact_s", "landing_end_s", "propulsion_start_s", "toe_off_s", "next_contact_s")])
                edges -= row.sync_offset_s
                native = trial_times[subject, run]
                native = native[(native >= row.sample_times[0] - 1e-8) & (native <= row.sample_times[-1] + 1e-8)
                                & (native >= edges[0] - 1e-8) & (native < edges[-1] - 1e-8)]
                nearest = np.abs(native[:, None] - row.sample_times).argmin(axis=1)
                truth = np.searchsorted(edges, native + 1e-8, side="right")
                for model, labels in predictions.items():
                    phase = labels[int(row.candidate_id)]
                    onset = row.sample_times[np.flatnonzero(phase == 1)[0]]
                    matched_onsets.append({"subject": subject, "run": run, "side": side, "candidate_frame": row.start,
                                           "model": model, "force_ic_video_s": edges[0], "predicted_ic_video_s": onset,
                                           "signed_error_ms": (onset - edges[0]) * 1000})
                    rows.extend({"subject": subject, "run": run, "side": side, "candidate_frame": row.start,
                                 "native_video_time_s": time, "truth": int(y), "prediction": int(p), "model": model}
                                for time, y, p in zip(native, truth, phase[nearest]))
    return pd.DataFrame(rows), pd.DataFrame(matched_onsets)


def score_initial_contact(candidates: pd.DataFrame, predictions: dict) -> pd.DataFrame:
    reference = pd.read_csv(AUDIT).query("split == 'historical_reference'").copy()
    reference["ic_video_s"] = reference.force_initial_contact_s - reference.sync_offset_s
    rows = []
    for model, labels in predictions.items():
        onset_indices = np.argmax(labels == 1, axis=1)
        prediction = candidates.assign(ic_video_s=[t[i] for t, i in zip(candidates.sample_times, onset_indices)])
        for key, truth_group in reference.groupby(KEYS):
            subject, run, side = key
            group = prediction[(prediction.subject == subject) & (prediction.run == run) & (prediction.side == side)]
            fps = float(candidates.loc[(candidates.subject == subject) & (candidates.run == run), "fps"].iloc[0])
            truth = truth_group.ic_video_s.to_numpy()
            pred = group.ic_video_s.to_numpy()
            error = np.abs(pred[:, None] - truth[None, :])
            allowed = error <= 1 / fps + 1e-9
            pred_indices, truth_indices = linear_sum_assignment(np.where(allowed, error, 1000.0))
            matched = allowed[pred_indices, truth_indices]
            n = int(matched.sum())
            rows.append({"subject": subject, "run": run, "side": side, "model": model,
                         "force_events": len(truth), "predicted_events": len(pred), "tp": n,
                         "fp": len(pred) - n, "fn": len(truth) - n,
                         "matched_error_sum_ms": float(error[pred_indices[matched], truth_indices[matched]].sum() * 1000)})
    return pd.DataFrame(rows)


def summarize(frames: pd.DataFrame, onset: pd.DataFrame) -> dict:
    result = {}
    for model in MODELS:
        f = frames[frames.model == model]
        e = onset[onset.model == model]
        tp, fp, fn = (int(e[key].sum()) for key in ("tp", "fp", "fn"))
        stage = tcn.metrics(f.truth.to_numpy(), f.prediction.to_numpy()) if len(f) else None
        result[model] = {"frame_f1": stage, "frames": len(f), "matched_strides": len(f[[*KEYS, "candidate_frame"]].drop_duplicates()),
                         "landing_event": {"f1": riglet.f1_from_counts(tp, fp, fn), "tp": tp, "fp": fp, "fn": fn,
                                           "matched_mae_ms": float(e.matched_error_sum_ms.sum() / tp) if tp else None}}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare frozen TCNs on Twente's historical references")
    parser.parse_args()
    torch.set_num_threads(4)
    freeze = json.loads((ARTIFACTS / "FREEZE.json").read_text())
    transferred_path = ARTIFACTS / "riglet_tcn.pt"
    if any(riglet.sha256(path) != freeze["source_models"][path.name] for path in (TCN_BASE, RIDGE_BASE, HYBRID_BASE)):
        raise RuntimeError("Original model artifact changed")
    if riglet.sha256(transferred_path) != freeze["artifacts"][0]:
        raise RuntimeError("Transfer artifact changed")
    header = torch.load(TCN_BASE, map_location="cpu", weights_only=True)
    transferred = torch.load(transferred_path, map_location="cpu", weights_only=True)
    subjects = {subject for subject, _ in historical.TRIALS}
    if subjects & set(header["development_subjects"]):
        raise RuntimeError("Twente reference participant found in parent TCN training scope")
    candidates, x, trial_times = prepare_candidates(header)
    predictions = infer(candidates, x, header, transferred)
    frames, paired_onsets = score_frames(candidates, predictions, trial_times)
    onset = score_initial_contact(candidates, predictions)
    report = {"historical_twente_reference_only": True, "test_refit_or_tuning": False,
              "protocol": {"frame_f1": "Strict native video frame F1 on the historical matched strides in the predicted time range",
                           "landing_event": "One-to-one matching within one native frame, same foot/trial; all candidate predictions and all 147 eligible audit force events, including zero historical matches",
                           "hybrid": "Same original Twente Ridge and fusion weights in both hybrids; only the TCN branch changes"},
              "overall": summarize(frames, onset), "participants": {}, "trials": {},
              "paired_onset_median_signed_error_ms": paired_onsets.groupby("model").signed_error_ms.median().to_dict()}
    for subject in sorted(subjects):
        report["participants"][subject] = summarize(frames[frames.subject == subject], onset[onset.subject == subject])
    for subject, run in historical.TRIALS:
        report["trials"][f"{subject}_run{run}"] = summarize(frames[(frames.subject == subject) & (frames.run == run)],
                                                          onset[(onset.subject == subject) & (onset.run == run)])
    REPORTS.mkdir(parents=True, exist_ok=True)
    frames.to_csv(REPORTS / "paired_native_frame_predictions.csv", index=False)
    paired_onsets.to_csv(REPORTS / "paired_onset_timing.csv", index=False)
    onset.to_csv(REPORTS / "landing_event_counts_by_trial_and_side.csv", index=False)
    (REPORTS / "TWENTE_TRANSFER_REPORT.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({"overall": report["overall"], "participants": report["participants"]}, indent=2))


if __name__ == "__main__":
    main()
