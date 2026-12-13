"""Native-clock v2: a timing-rule initial contact plus frozen Hybrid v1 phase labels."""
import argparse
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/hybrid_v1/src'))
sys.path.insert(0, str(ROOT / 'experiments/temporal_tcn_v1/src'))
import evaluate_hybrid as hybrid
import prepare_sequences as seq


def landing_time(times, stride_duration):
    # The timing rule starts landing at offset zero on the nominal model grid.
    # Actual grid timestamps can differ at a clipped window edge.
    nominal = np.linspace(-seq.PRE_WINDOW_S, stride_duration, len(times))
    return float(times[np.searchsorted(nominal, 0.0)])


def predict(pose, speed, assets):
    clock = pose.source_time_s.to_numpy()
    fps = float(pose.fps.iloc[0])
    if (not np.isfinite(speed) or speed <= 0 or not np.isfinite(fps) or fps <= 0
            or not pose.fps.eq(fps).all() or len(clock) < 9 or not np.isfinite(clock).all()
            or not np.all(np.diff(clock) > 0)):
        raise ValueError('A positive speed and a monotonic, constant-rate native pose clock are required.')
    config = json.loads((hybrid.EXPERIMENT / 'artifacts/hybrid_v1.json').read_text())
    def component(folder, key):
        item = config[key]
        path = assets / 'experiments' / folder / 'artifacts' / Path(item['path']).name
        if hybrid.sha256(path) != item['sha256']:
            raise ValueError(f'Frozen component hash mismatch: {path.name}')
        return path

    reg = joblib.load(component('boundary_regression_v1', 'boundary_component'))
    ck = torch.load(component('temporal_tcn_v1', 'tcn_component'), map_location='cpu', weights_only=True)
    model = hybrid.tcn.RunScopeTCN(ck['input_features']).eval()
    model.load_state_dict(ck['model_state_dict'])
    rows, inputs, windows = [], [], []
    for side in ('left', 'right'):
        peaks, _, direction = hybrid.br.detect_contacts(pose, side)
        signals, _ = seq.trial_features(pose, side)
        if list(signals) != list(ck['feature_names']):
            raise ValueError('TCN feature order mismatch')
        for start, end in zip(peaks, peaks[1:]):
            duration = (end - start) / fps
            if not .45 <= duration <= 1.20:
                continue
            positions = np.linspace(max(0, start - seq.PRE_WINDOW_S * fps), end, ck['sequence_length'])
            grid = seq.resample(clock, positions)
            inputs.append(np.column_stack([seq.resample(signal, positions) for signal in signals.values()]))
            rows.append(hybrid.br.sample_features(pose, start, end, side, direction, speed))
            windows.append(dict(side=side, candidate_index=int(start), grid_s=grid.tolist(),
                                landing_event_s=landing_time(grid, duration)))
    if not rows:
        return []
    table = pd.DataFrame(rows)
    bounds = reg['model'].predict(table[reg['feature_names']].to_numpy())
    ridge = hybrid.boundary_probabilities(table, bounds, ck['sequence_length'])
    x = torch.tensor(np.array(inputs), dtype=torch.float32)
    with torch.inference_mode():
        logits = model((x - ck['normalization_mean']) / ck['normalization_std'])
    labels = hybrid.decoded_hybrid(hybrid.softmax(logits.numpy()), ridge, np.array(config['classwise_tcn_weights']))
    for window, phase in zip(windows, labels, strict=True):
        window['hybrid_phase_labels'] = phase.tolist()
    return sorted(windows, key=lambda w: w['landing_event_s'])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pose', type=Path, help='Single native-rate MediaPipe pose CSV with fps and source_time_s')
    parser.add_argument('--speed-kmh', type=float, required=True)
    parser.add_argument('--assets', type=Path, default=ROOT, help='Local repository containing frozen model artifacts')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = predict(pd.read_csv(args.pose), args.speed_kmh / 3.6, args.assets)
    args.output.write_text(json.dumps({'model': 'native_hybrid_v2', 'strides': result}, allow_nan=False))
