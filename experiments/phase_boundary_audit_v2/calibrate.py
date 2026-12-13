"""Rebuild each frozen architecture on its six training runners for a training-only intercept."""
from pathlib import Path
import sys, joblib
import numpy as np
import pandas as pd
import torch
O=Path(__file__).resolve().parent
E=O.parent
sys.path.insert(0,str(E/'four_phase_dual_window_v1'))
from contact_fusion import hybrid as h, new_model, project
torch.set_num_threads(4)
seq=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')
loc=np.load(E/'landing_event_v3/artifacts/landing_event_development_v3.npz')
components=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
x,y,s=seq['x'],seq['y'],seq['subjects']
assert sorted(set(s))==h.SUBJECTS and np.array_equal(seq['runs'],loc['runs']) and np.array_equal(s,loc['subjects'])
df=pd.read_csv(h.BOUNDARY_DIR/'artifacts/development_matched_strides.csv').iloc[seq['source_rows']].reset_index(drop=True)
cols=joblib.load(h.BOUNDARY_DIR/'artifacts/boundary_regression_v1.joblib')['feature_names']
times=np.empty(y.shape)
for (person,run),g in df.groupby(['subject','run']):
    clk=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{person}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s.to_numpy()
    a=g.detected_start_source_time_s.to_numpy();pos=np.arange(len(clk))
    ticks=np.linspace(np.interp(a-.12,clk,pos),np.interp(a+g.detected_stride_duration_s,clk,pos),64).T
    times[g.index]=np.interp(ticks,pos,clk)-a[:,None]
def onset(base,local,model,t):
    return (np.array([grid[row==1].mean() for grid,row in zip(t,base)])+model.predict(project(local))+.015)/2-.015
weights=h.CONFIGS['tcn_landing_equal_others']
ic=np.empty(len(s)); correction=ic.copy()
for fold,person in enumerate(h.SUBJECTS):
    tr=s!=person;va=~tr
    ridge=h.br.make_model('ridge').fit(df.loc[tr,cols].to_numpy(),df.loc[tr,h.br.TARGETS].to_numpy())
    bp=h.boundary_probabilities(df[tr],ridge.predict(df.loc[tr,cols].to_numpy()),64)
    z,_,_,_=h.tcn.normalize(x[tr],x[tr])
    net=h.tcn.train_model(z,y[tr],h.tcn.SEED+fold)
    with torch.no_grad():probs=h.softmax(net(torch.tensor(z)).numpy())
    base=h.decoded_hybrid(probs,bp,weights)
    model=new_model().fit(project(loc['x'][tr]),loc['target_ic_offset_s'][tr])
    raw=onset(base,loc['x'][tr],model,times[tr])
    correction[va]=np.median(loc['target_ic_offset_s'][tr]-raw)
    saved=h.decoded_hybrid(components['tcn'][va],components['boundary'][va],weights)
    ic[va]=onset(saved,loc['x'][va],model,times[va])
    print(person,correction[va][0]*1000,flush=True)
np.savez(O/'fold_offsets.npz',onset=ic,correction=correction,times=times,subjects=s)
