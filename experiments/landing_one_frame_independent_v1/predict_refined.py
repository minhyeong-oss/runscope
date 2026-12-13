"""Run the read-only native v2 on one pose CSV and attach an experimental landing event."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from refine import landing_shift


def predict_refined(pose, speed, assets, v2_dir):
    sys.path.insert(0, str(v2_dir.resolve()))
    from predict import hybrid, seq, predict
    strides = predict(pose, speed, assets)
    if not strides:
        return []
    ck = torch.load(assets/'experiments/temporal_tcn_v1/artifacts/temporal_tcn_v1.pt',
                    map_location='cpu', weights_only=True)
    tcn = hybrid.tcn.RunScopeTCN(ck['input_features']).eval()
    tcn.load_state_dict(ck['model_state_dict'])
    clock = pose.source_time_s.to_numpy()
    fps = float(pose.fps.iloc[0])
    if not np.allclose(np.diff(clock), 1/fps, rtol=1e-4, atol=1e-6):
        raise ValueError('The one-frame correction requires a uniform native time axis.')
    signals = {side: seq.trial_features(pose, side)[0] for side in ('left','right')}
    names = list(ck['feature_names'])
    for stride in strides:
        grid = np.asarray(stride['grid_s'])
        side = signals[stride['side']]
        x = np.column_stack([np.interp(grid, clock, side[name]) for name in names]).astype('float32')
        with torch.inference_mode():
            logits = tcn((torch.from_numpy(x[None]) - ck['normalization_mean']) / ck['normalization_std'])
        labels = hybrid.tcn.monotonic_decode(logits[0].numpy())
        event = stride['landing_event_s']
        shift, reason = landing_shift(grid, x, names, labels, event, fps)
        stride.update(refined_landing_event_s=event+shift/fps, shift_native_frames=shift, decision=reason)
    return strides


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('pose', type=Path)
    parser.add_argument('--v2-dir', type=Path, required=True)
    parser.add_argument('--assets', type=Path, required=True)
    parser.add_argument('--speed-kmh', type=float, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args=parser.parse_args()
    strides=predict_refined(pd.read_csv(args.pose), args.speed_kmh/3.6, args.assets, args.v2_dir)
    with args.output.open('x') as dest:
        json.dump(dict(model='landing_one_frame_independent_v1', strides=strides),dest,allow_nan=False)
