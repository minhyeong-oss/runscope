"""Fixed fusion with Hybrid v1. Only the local contact regressor is newly fitted."""
import importlib.util
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import Ridge
from train import EXP, OUT, PHASES, SUBJECTS, phase_f1

spec = importlib.util.spec_from_file_location('hybrid',EXP/'hybrid_v1/src/evaluate_hybrid.py')
hybrid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hybrid)


def project(local):
    return local[:,::4,:].reshape(len(local),-1)


def fuse(base, time, estimated_ic, half_width=.024):
    result = base.copy()
    for i, seq in enumerate(base):
        land = np.flatnonzero(seq == 1)
        prop = np.flatnonzero(seq == 3)[0]
        # Center of the 30 ms label corresponds to IC + 15 ms.
        center = (time[i,land].mean() + estimated_ic[i] + .015)/2
        lo = np.clip(np.searchsorted(time[i],center-half_width),1,prop-2)
        hi = np.clip(np.searchsorted(time[i],center+half_width),lo+1,prop-1)
        result[i,:lo],result[i,lo:hi],result[i,hi:prop] = 4,1,2
    return result


def new_model():
    return make_pipeline(StandardScaler(), Ridge(alpha=1000.))


def apply(checkpoint, base, time, local):
    return fuse(base,time,checkpoint.predict(project(local)))


def main():
    seq = np.load(EXP/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
    local = np.load(EXP/'landing_event_v3/artifacts/landing_event_development_v3.npz')
    components = np.load(EXP/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
    df = pd.read_csv(EXP/'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[seq['source_rows']].reset_index(drop=True)
    groups,y = seq['subjects'],seq['y']
    assert sorted(set(groups)) == SUBJECTS and np.array_equal(y,components['truth'])
    assert np.array_equal(groups, components['subjects'])
    for key in ['subjects','runs','sides','feature_names']:
        assert np.array_equal(seq[key],local[key])
    target = local['target_ic_offset_s']
    assert np.allclose(target,df.target_ic_offset_s)
    base = hybrid.decoded_hybrid(components['tcn'],components['boundary'],hybrid.CONFIGS['tcn_landing_equal_others'])
    times = np.empty(y.shape)
    for (sub,run),group in df.groupby(['subject','run']):
        clock = pd.read_csv(EXP/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s.to_numpy()
        start = group.detected_start_source_time_s.to_numpy()
        pos = np.arange(len(clock))
        grid = np.linspace(np.interp(start-.12,clock,pos),np.interp(start+group.detected_stride_duration_s,clock,pos),64).T
        times[group.index] = np.interp(grid,pos,clock)-start[:,None]
    rows = []
    predicted = np.empty_like(y)
    for subject in SUBJECTS:
        idx = groups == subject
        model = new_model().fit(project(local['x'][~idx]), target[~idx])
        predicted[idx] = apply(model,base[idx],times[idx],local['x'][idx])
        orig_center = np.array([t[s == 1].mean() for s,t in zip(base[idx], times[idx])])
        width_only = fuse(base[idx],times[idx],orig_center-.015)
        center_only = fuse(base[idx],times[idx],model.predict(project(local['x'][idx])),half_width=.015)
        old, score = phase_f1(y[idx],base[idx]), phase_f1(y[idx],predicted[idx])
        rows.append(dict(subject=subject,n=int(idx.sum()),baseline=old.mean(),macro_f1=score.mean(),
                         delta=score.mean()-old.mean(),width_only=phase_f1(y[idx],width_only).mean(),center_only=phase_f1(y[idx],center_only).mean(),**dict(zip(PHASES,score))))
    report = pd.DataFrame(rows)
    archived = pd.read_csv(EXP/'hybrid_v1/reports/development_meta_loso_cv.csv').set_index('held_out_subject')
    assert np.allclose(report.baseline,archived.loc[SUBJECTS].macro_f1)
    report.to_csv(OUT/'fusion_loso.csv',index=False)
    np.savez_compressed(OUT/'fusion_development_oof.npz',predicted=predicted,subjects=groups,source_rows=seq['source_rows'])
    final = new_model().fit(project(local['x']), target)
    joblib.dump(final,OUT/'fusion_contact.joblib')
    assert np.array_equal(apply(final,base[:3],times[:3],local['x'][:3]),
                          apply(joblib.load(OUT/'fusion_contact.joblib'),base[:3],times[:3],local['x'][:3]))
    print(report.to_string(index=False))
    print(report[['macro_f1',*PHASES]].mean())

if __name__ == '__main__':
    main()
