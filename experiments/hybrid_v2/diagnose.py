"""Two independent interventions on matched development strides. No model fitting."""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from predict import hybrid, landing_time, seq


def video_shift(grid, x, feature_names, contact_probability, event, frame_s):
    # Only change time if BOTH foot landmarks show strongest downward deceleration
    # at the same candidate preferred by the saved out-of-fold landing classifier.
    candidates = event + np.arange(-1, 2) * frame_s
    sample = candidates[:, None] + np.arange(-1, 2) * frame_s
    if sample.min() < grid[0] or sample.max() > grid[-1]:
        return 0
    votes = []
    for joint, quality in [('heel', 'heel'), ('foot_index', 'toe')]:
        vis = np.interp(sample.ravel(), grid, x[:, feature_names.index(f'tracked_{quality}_visibility')])
        y = np.interp(sample.ravel(), grid, x[:, feature_names.index(f'tracked_{joint}_y')]).reshape(3, 3)
        if not np.isfinite(vis).all() or vis.min() < .5:
            return 0
        votes.append(2 * y[:, 1] - y[:, 0] - y[:, 2])
    votes.append(np.interp(candidates, grid, contact_probability))
    if any(not np.isfinite(v).all() or np.sum(v == v.max()) != 1 for v in votes):
        return 0
    winners = [np.argmax(v) for v in votes]
    return int(winners[0] - 1) if len(set(winners)) == 1 else 0


def diagnostics(root):
    exp = root / 'experiments'
    data = np.load(exp / 'temporal_tcn_v1/artifacts/development_sequences_64.npz')
    comp = np.load(exp / 'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
    folds = pd.read_csv(exp / 'hybrid_v1/reports/development_meta_loso_cv.csv').set_index('held_out_subject')
    rows = pd.read_csv(exp / 'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[data['source_rows']]
    assert len(rows) == 460 and set(rows.subject) == set(hybrid.SUBJECTS)
    for key, col in [('subjects', 'subject'), ('sides', 'side'), ('runs', 'run')]:
        assert np.array_equal(data[key], rows[col])
    assert np.array_equal(comp['subjects'], rows.subject) and np.array_equal(comp['truth'], data['y'])
    labels = np.empty_like(data['y'])
    for subject in hybrid.SUBJECTS:
        mask = rows.subject.eq(subject).to_numpy()
        weights = hybrid.CONFIGS[folds.at[subject, 'selected_meta_config']]
        labels[mask] = hybrid.decoded_hybrid(comp['tcn'][mask], comp['boundary'][mask], weights)
    events, frames = [], []
    clocks = {}
    for i, r in enumerate(rows.itertuples()):
        key = (r.subject, r.run)
        if key not in clocks:
            pose = pd.read_csv(exp / f'boundary_regression_v1/artifacts/raw_pose/{r.subject}_run{r.run}_side_10s_to_22s_mediapipe.csv',
                               usecols=['source_time_s', 'fps'])
            assert pose.fps.eq(33).all() and np.allclose(np.diff(pose.source_time_s), 1 / 33)
            clocks[key] = pose.source_time_s.to_numpy()
        clock = clocks[key]
        start, duration = r.detected_start_source_time_s, r.detected_stride_duration_s
        grid = np.linspace(max(clock[0], start - .12), min(clock[-1], start + duration), 64)
        event = landing_time(grid, duration)
        shift = video_shift(grid, data['x'][i], list(data['feature_names']), comp['tcn'][i, :, 0], event, 1 / 33)
        phase = labels[i]
        ridge = hybrid.tcn.monotonic_decode(np.log(np.clip(comp['boundary'][i], 1e-8, 1)))
        ridge_bp = np.flatnonzero(ridge == 3)[0]
        ridge_edge = (grid[ridge_bp - 1] + grid[ridge_bp]) / 2

        # Scoring starts here. Force boundaries are used by the oracle arms only.
        ic = start + r.target_ic_offset_s
        cuts = [ic, ic + .030, start + r.target_propulsion_offset_s, start + r.target_recovery_offset_s,
                start + r.target_next_ic_offset_s]
        err = event - ic
        oracle_err = min(abs(err + k / 33) for k in (-1, 0, 1))
        tol = 1 / 33 + 1e-9
        hit = abs(err) <= tol
        corrected = abs(err + shift / 33) <= tol
        v1_hit = abs(grid[np.flatnonzero(phase == 1)[0]] - ic) <= tol
        events.append((r.subject, r.Index, err * 1000, shift, hit, corrected, oracle_err <= tol, v1_hit))
        native = clock[(clock >= grid[0] - 1e-8) & (clock <= grid[-1] + 1e-8)
                       & (clock >= cuts[0] - 1e-8) & (clock < cuts[-1] - 1e-8)]
        truth = np.searchsorted(cuts, native + 1e-8, side='right')
        pred = phase[np.abs(native[:, None] - grid).argmin(axis=1)]
        pair = np.isin(pred, [2, 3])
        def replace_bp(edge):
            return np.where(pair, np.where(native < edge - 1e-8, 2, 3), pred)
        frames.append(pd.DataFrame(dict(subject=r.subject, truth=truth, base=pred,
                                        oracle=replace_bp(cuts[2]), ridge=replace_bp(ridge_edge))))
    e = pd.DataFrame(events, columns=['subject','row','error_ms','shift','hit','video','oracle','v1'])
    f = pd.concat(frames, ignore_index=True)
    summary = []
    for s in [*hybrid.SUBJECTS, 'pooled']:
        g = e if s == 'pooled' else e[e.subject == s]
        z = f if s == 'pooled' else f[f.subject == s]
        row = dict(subject=s, n=len(g), base_hits=g.hit.sum(), video_hits=g.video.sum(), moved=g['shift'].ne(0).sum(),
                   gained=(~g.hit & g.video).sum(), lost=(g.hit & ~g.video).sum(), oracle_hits=g.oracle.sum())
        for k in ('base', 'ridge', 'oracle'):
            b,p,r = f1_score(z.truth, z[k], labels=[2,3,4], average=None)
            row.update({k+'_brake':b, k+'_push':p, k+'_mixed':(g.hit.mean()+b+p+r)/4})
            if k == 'base':
                row['v1_hits'] = g.v1.sum()
                row['v1_mixed'] = (g.v1.mean()+b+p+r)/4
                row['recovery'] = r
                row['video_mixed'] = (g.video.mean()+b+p+r)/4
                row['landing_oracle_mixed'] = (g.oracle.mean()+b+p+r)/4
        summary.append(row)
    return e, pd.DataFrame(summary)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True, help='Local research checkout with development archives')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    _, summary = diagnostics(args.root)
    summary.to_csv(args.output, index=False)
    print(summary.round(4).to_string(index=False))
