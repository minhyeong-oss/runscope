"""Learn a local movement basis from training-runner video and classify four phases with Twente labels."""
from pathlib import Path
import sys
import json
import joblib
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from sklearn.decomposition import PCA
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import f1_score

OUT = Path(__file__).resolve().parent
EXP = OUT.parent
STUDY = EXP.parent/'work/landing_blind_study_v2/private/landing_drive_20261203'
sys.path.insert(0,str(EXP/'temporal_tcn_v1/src'))
from train_tcn import monotonic_decode, SUBJECTS

STAGES = ['landing','braking','propulsion','recovery']
LAGS = np.array([-.10,-.05,0.,.05,.10])
CHANNELS = [0,1,2,3,4,5,6,7]


def windows(t, coords, centers):
    query = centers[:,None]+LAGS
    return np.stack([np.interp(query,t,joint) for joint in coords.T],axis=-1)


def drive_patterns():
    clips = json.loads((STUDY/'runner_split_v1.json').read_text())['splits']['train']['clips']
    samples, counts = [], []
    for clip in clips:
        tracks = np.load(STUDY/'training_pose_30hz_v1'/(Path(clip['file']).stem+'.npz'))
        t,p = tracks['t'],tracks['pose']
        hip = p[:,[23,24],:2].mean(1)
        shoulder = p[:,[11,12],:2].mean(1)
        torso = np.linalg.norm(hip-shoulder,axis=1)
        direction = np.sign(np.nanmedian(p[:,0,0]-hip[:,0]))
        kept = 0
        for joints in ([29,31,27,25],[30,32,28,26]):
            valid = (torso>.03) & (p[:,joints,2].min(axis=1)>.5) & (direction!=0)
            indices = np.where(valid)[0]
            for seg in np.split(indices,np.where((np.diff(indices)>1)|(np.diff(t[indices])>.07))[0]+1):
                if len(seg)<8:
                    continue
                centers = np.arange(t[seg[0]]+.1,t[seg[-1]]-.1,.0667)
                if not len(centers):
                    continue
                coords = (p[seg][:,joints,:2]-hip[seg,None,:])/torso[seg,None,None]
                coords[:,:,0] *= direction
                samples.append(windows(t[seg],coords.reshape(len(seg),8),centers))
                kept += len(centers)
        counts.append(kept)
    return np.concatenate(samples), counts


def flatten_motion(w):
    return (w-w[:,2:3]).reshape(len(w),-1)


def features(basis, sequence, times, duration):
    rows = []
    for x,t,d in zip(sequence,times,duration):
        w = windows(t,x[:,CHANNELS],t)
        z = basis.transform(flatten_motion(w))
        rows.append(np.column_stack([t,t/(d+.12),np.full(len(t),d),x[:,CHANNELS],z]))
    return np.stack(rows)


def predict_phase(bundle, base, sequence, times, duration):
    feats = features(bundle['basis'],sequence,times,duration)
    return decode(bundle['classifier'], feats, base)


def decode(model, feats, base):
    probs = model.predict_proba(feats.reshape(-1,feats.shape[-1])).reshape(*base.shape,4)
    prior = gaussian_filter1d(np.eye(4)[base-1],sigma=1.6,axis=1,mode='nearest')
    emissions = .60*prior+.40*probs
    return np.stack([monotonic_decode(np.log(np.maximum(row,1e-8))) for row in emissions])


def fit(x,y):
    return HistGradientBoostingClassifier(max_iter=72,max_leaf_nodes=15,min_samples_leaf=50,
                  l2_regularization=5,early_stopping=False,random_state=42).fit(x.reshape(-1,x.shape[-1]),y.ravel())


def main():
    motions, counts = drive_patterns()
    print('Video motion windows:',len(motions),'contributing clips:',np.count_nonzero(counts),flush=True)
    basis = make_pipeline(StandardScaler(), PCA(n_components=12,svd_solver='full')).fit(flatten_motion(motions))
    seq = np.load(EXP/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
    prev = np.load(EXP/'four_phase_dual_window_v1/fusion_development_oof.npz')
    assert np.array_equal(prev['source_rows'],seq['source_rows']) and np.array_equal(prev['subjects'],seq['subjects'])
    y,group,base = seq['y'],seq['subjects'],prev['predicted']
    assert sorted(set(group)) == SUBJECTS
    df = pd.read_csv(EXP/'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[seq['source_rows']].reset_index(drop=True)
    assert np.array_equal(df.subject,group)
    d = df.detected_stride_duration_s.to_numpy()
    times = np.empty(y.shape)
    for (sub,run),rows in df.groupby(['subject','run']):
        t = pd.read_csv(EXP/f'boundary_regression_v1/artifacts/raw_pose/{sub}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s.to_numpy()
        first = rows.detected_start_source_time_s.to_numpy()
        pos = np.arange(len(t))
        grid = np.linspace(np.interp(first-.12,t,pos),np.interp(first+d[rows.index],t,pos),64).T
        times[rows.index] = np.interp(grid,pos,t)-first[:,None]
    feats = features(basis,seq['x'],times,d)
    rows = []
    preds = np.empty_like(y)
    for s in SUBJECTS:
        idx = group==s
        model = fit(feats[~idx],y[~idx])
        preds[idx] = decode(model,feats[idx],base[idx])
        # Same classifier and decoder, with the movement basis fitted only on
        # the six Twente training subjects. This isolates the basis data source.
        source_motion = np.concatenate([windows(t,x[:,CHANNELS],t[::2]) for x,t in zip(seq['x'][~idx],times[~idx])])
        source_basis = make_pipeline(StandardScaler(), PCA(n_components=12,svd_solver='full')).fit(flatten_motion(source_motion))
        control_feats = features(source_basis,seq['x'],times,d)
        control = decode(fit(control_feats[~idx],y[~idx]),control_feats[idx],base[idx])
        for name,p in [('existing',base[idx]),('twente_only_control',control),('drive',preds[idx])]:
            score = f1_score(y[idx].ravel(),p.ravel(),labels=[1,2,3,4],average=None)
            rows.append(dict(subject=s,model=name,n=int(idx.sum()),macro=score.mean(),**dict(zip(STAGES,score))))
    report = pd.DataFrame(rows)
    report.to_csv(OUT/'development_scores.csv',index=False)
    np.savez_compressed(OUT/'development_predictions.npz',predicted=preds,source_rows=seq['source_rows'])
    artifact = dict(basis=basis,classifier=fit(feats,y),feature_names=seq['feature_names'].tolist(),
                    base_dependency='four_phase_dual_window_v1/contact_fusion',training_clips=len(counts),windows=len(motions))
    joblib.dump(artifact,OUT/'phase_adapter.joblib')
    assert np.array_equal(predict_phase(joblib.load(OUT/'phase_adapter.joblib'),base[:2],seq['x'][:2],times[:2],d[:2]),decode(artifact['classifier'],feats[:2],base[:2]))
    print(report.groupby('model')[['macro',*STAGES]].mean().to_string())
    print('windows per clip',counts,flush=True)

if __name__ == '__main__':
    main()
