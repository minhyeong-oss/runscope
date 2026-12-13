"""Train video-only stride phase boundaries on paired full-stride and landing pose windows."""
from itertools import combinations, product
from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.kernel_ridge import KernelRidge

OUT = Path(__file__).resolve().parent
EXP = OUT.parent
SUBJECTS = ['Subj05','Subj06','Subj07','Subj08','Subj09','Subj10','Subj12']
MODELS = ['ridge', 'rbf', 'blend']
PADDING = [0., .009, .018]
PHASES = ['landing', 'braking', 'propulsion', 'recovery']


def features(stride, local, duration):
    def block(window):
        return window.reshape(len(window), 16, 4, 26).mean(axis=2).reshape(len(window), -1)
    return np.column_stack([block(local), block(stride), duration])


def estimator(kind, width):
    reg = Ridge(alpha=1000.) if kind == 'ridge' else KernelRidge(alpha=.15, kernel='rbf', gamma=1/width)
    return make_pipeline(StandardScaler(), reg)


def fit(x, targets):
    center = targets.mean(axis=0)
    return {kind: estimator(kind, x.shape[1]).fit(x, targets - center) for kind in MODELS[:2]}, center


def predict(bundle, x):
    models, center = bundle
    out = {name: model.predict(x) + center for name, model in models.items()}
    out['blend'] = (out['ridge'] + out['rbf']) / 2
    return out


def decode(bounds, times, padding):
    ic, prop, recovery = bounds.T[:, :, None]
    return np.where(times < ic-padding, 4, np.where(times < ic+.03+padding, 1,
                    np.where(times < prop, 2, np.where(times < recovery, 3, 4))))


def phase_f1(y, p):
    matrix = np.bincount((4*(y-1)+p-1).ravel(), minlength=16).reshape(4, 4)
    return 2*matrix.diagonal() / np.maximum(1, matrix.sum(0)+matrix.sum(1))


def infer(checkpoint, stride, local, duration, times):
    """Aligned 64x26 pose windows, seconds relative to stride candidate, in training channel order."""
    x = features(stride, local, duration)
    kind, padding = checkpoint['config']
    return decode(predict(checkpoint['models'], x)[kind], times, padding)


def main():
    full = np.load(EXP/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
    local = np.load(EXP/'landing_event_v3/artifacts/landing_event_development_v3.npz')
    df = pd.read_csv(EXP/'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[full['source_rows']].reset_index(drop=True)
    groups, y = full['subjects'], full['y']
    assert sorted(set(groups)) == SUBJECTS and len(y) == 460
    for key in ['subjects','runs','sides','feature_names']:
        assert np.array_equal(full[key], local[key])
    targets = df[['target_ic_offset_s','target_propulsion_offset_s','target_recovery_offset_s']].to_numpy()
    assert np.allclose(targets[:,0],local['target_ic_offset_s'])
    duration = df.detected_stride_duration_s.to_numpy()
    times = np.empty(y.shape)
    for (sub, run), group in df.groupby(['subject','run']):
        pose = pd.read_csv(EXP/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv', usecols=['source_time_s'])
        clock = pose.source_time_s.to_numpy()
        idx = group.index
        start = group.detected_start_source_time_s.to_numpy()
        pos = np.arange(len(clock))
        grid = np.linspace(np.interp(start-.12, clock, pos), np.interp(start+duration[idx],clock,pos),64).T
        times[idx] = np.interp(grid,pos,clock)-start[:,None]
    assert np.array_equal(decode(targets,times,0), y)
    x = features(full['x'],local['x'], duration)
    configs = list(product(MODELS, PADDING))
    scores = {}
    predictions = {}
    for n in [1,2]:
        for excluded in combinations(SUBJECTS,n):
            train = ~np.isin(groups, excluded)
            model = fit(x[train],targets[train])
            for person in excluded:
                idx = groups == person
                bounds = predict(model,x[idx])
                for config in configs:
                    pred = decode(bounds[config[0]],times[idx],config[1])
                    scores[excluded,person,config] = phase_f1(y[idx],pred).mean()
                    if n == 1:
                        predictions[person,config] = pred
    def select(outer=None):
        people = [s for s in SUBJECTS if s != outer]
        return max(configs,key=lambda c: np.mean([scores[tuple(sorted([s,outer])) if outer else (s,),s,c] for s in people]))
    rows = []
    oof = np.empty_like(y)
    for sub in SUBJECTS:
        c = select(sub)
        idx = groups == sub
        oof[idx] = predictions[sub,c]
        f = phase_f1(y[idx],oof[idx])
        rows.append(dict(subject=sub,n=int(idx.sum()),model=c[0],padding_ms=1000*c[1],macro_f1=f.mean(),**dict(zip(PHASES,f))))
    report = pd.DataFrame(rows)
    baseline = pd.read_csv(EXP/'hybrid_v1/reports/development_meta_loso_cv.csv').set_index('held_out_subject').reindex(SUBJECTS)
    assert np.array_equal(report.n,baseline.validation_sequences)
    report['baseline_macro_f1'] = baseline.macro_f1.to_numpy()
    report['delta'] = report.macro_f1-report.baseline_macro_f1
    report.to_csv(OUT/'development_loso.csv',index=False)
    final_config = select()
    checkpoint = dict(config=final_config, models=fit(x, targets), feature_names=full['feature_names'].tolist())
    joblib.dump(checkpoint,OUT/'four_phase.joblib')
    replay = infer(joblib.load(OUT/'four_phase.joblib'),full['x'][:2],local['x'][:2],duration[:2],times[:2])
    assert replay.shape == (2,64) and np.isin(replay,[1,2,3,4]).all()
    np.savez_compressed(OUT/'development_oof.npz',predicted=oof,subjects=groups,source_rows=full['source_rows'])
    cols = ['macro_f1',*PHASES]
    print(report.to_string(index=False))
    print(json.dumps(dict(new=report[cols].mean().to_dict(),baseline=baseline[cols].mean().to_dict(),final_config=final_config),indent=2))

if __name__ == '__main__':
    main()
