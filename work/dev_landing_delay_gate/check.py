from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
e=out.parents[1]/'experiments'
sys.path.insert(0,str(e/'hybrid_v1/src'))
import evaluate_hybrid as h
art=h.BOUNDARY_DIR/'artifacts'
seq=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')
comp=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
cols=['subject','run','side','detected_start_source_time_s','detected_stride_duration_s']
m=pd.read_csv(art/'development_matched_strides.csv',usecols=cols).iloc[seq['source_rows']].copy()
assert set(m.subject)==set(h.SUBJECTS) and len(m)==460
assert np.array_equal(m.subject,comp['subjects']) and np.array_equal(m.subject,seq['subjects']) and np.array_equal(m.run,seq['runs']) and np.array_equal(m.side,seq['sides'])
m['index_oof']=np.arange(len(m))
fold=pd.read_csv(h.EXPERIMENT/'reports/development_meta_loso_cv.csv',usecols=['held_out_subject','selected_meta_config']).set_index('held_out_subject')
def first(labels):
    assert (labels==1).any()
    return int(np.argmax(labels==1))
rows=[]
for (s,run),g in m.groupby(['subject','run']):
    pose=pd.read_csv(art/f'raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']+[f'{side}_{j}_y' for side in ('left','right') for j in ('heel','foot_index')])
    clk=pose.source_time_s.to_numpy()
    assert np.allclose(np.diff(clk),1/33)
    for r in g.itertuples():
        i=r.index_oof
        p=comp['tcn'][i]; b=comp['boundary'][i]
        ri,ti=[first(h.tcn.monotonic_decode(np.log(np.clip(c,1e-8,1)))) for c in (b,p)]
        hi=first(h.decoded_hybrid(p[None],b[None],h.CONFIGS[fold.loc[s,'selected_meta_config']])[0])
        grid=np.linspace(max(clk[0],r.detected_start_source_time_s-.12),min(clk[-1],r.detected_start_source_time_s+r.detected_stride_duration_s),64)
        rt,tt,ht=grid[[ri,ti,hi]]
        lower=pose[[f'{r.side}_heel_y',f'{r.side}_foot_index_y']].to_numpy().max(axis=1)
        def decel(t):
            v=np.interp(t+np.array([-1,0,1])/33,clk,lower,left=np.nan,right=np.nan)
            return 2*v[1]-v[0]-v[2]
        a,z=decel(rt),decel(tt)
        usable=np.isfinite([a,z]).all()
        gate=ht>rt and tt>rt and p[ti,0]>p[ri,0] and usable and z>max(0,a)
        rows.append(dict(subject=s,source_row=r.Index,run=run,side=r.side,usable=usable,delay=gate,R=rt,H=ht,T=tt,G=ht if gate else rt,U=max(ht,rt)))
d=pd.DataFrame(rows)
d.to_csv(out/'decisions_before_scoring.csv',index=False)
# Force contact enters only after all decisions have been written.
truth=pd.read_csv(art/'development_matched_strides.csv',usecols=['detected_start_source_time_s','target_ic_offset_s']).sum(axis=1)
for col in 'RHTGU':
    d[col+'err']=(d[col]-truth.loc[d.source_row].to_numpy())*1000
    d[col+'hit']=d[col+'err'].abs()<=1000/33+1e-9
prev=pd.read_csv(e/'development_landing_signed_v1/per_stride.csv').pivot(index='source_row',columns='model',values='error_ms').loc[d.source_row]
for col,model in [('R','Ridge'),('T','TCN'),('H','Hybrid')]:assert np.allclose(d[col+'err'],prev[model],atol=1e-4)
d['gain']=~d.Rhit & d.Ghit
d['loss']=d.Rhit & ~d.Ghit
d['can_gain']=~d.Rhit & d.Uhit
d['can_lose']=d.Rhit & ~d.Uhit
d.to_csv(out/'scored.csv',index=False)
s=d.groupby('subject').agg(n=('delay','size'),moved=('delay','sum'),recover=('gain','sum'),hurt=('loss','sum'),opportunity=('can_gain','sum'),risk=('can_lose','sum'),ridge=('Rhit','sum'),gate=('Ghit','sum'),always_late=('Uhit','sum'),hybrid=('Hhit','sum'))
print(s);print(s.sum());print('unusable',sum(~d.usable))
for sub,side in [('Subj05','right'),('Subj10','left'),('Subj12','right')]:
 g=d[(d.subject==sub)&(d.side==side)&(d.Rhit!=d.Hhit)&(d.Hhit==(sub=='Subj12'))]; print(sub,len(g),g.delay.sum(),g.Ghit.sum())
s.to_csv(out/'summary.csv')
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,(ax,bx)=plt.subplots(1,2,figsize=(12,5.7),layout='constrained')
x=np.arange(len(s))
for c,off,color,label in [('recover',-.16,'#19785e','새로 적중'),('hurt',.16,'#ae4d32','기존 적중을 잃음')]:
 bars=ax.bar(x+off,s[c],width=.3,color=color,label=label);ax.bar_label(bars,padding=2)
ax.set(ylabel='보폭 수',title='영상 규칙으로 Ridge를 늦춘 결과',ylim=(0,max(s.recover.max(),s.hurt.max())+2));ax.legend()
for c,marker,label in [('ridge','o','Ridge 유지'),('gate','D','영상 규칙'),('always_late','^','모든 지연 허용'),('hybrid','x','기존 하이브리드')]:
 bx.plot(x,100*s[c]/s.n,marker=marker,label=label)
bx.set(ylabel='±1프레임 적중률 (%)',title='같은 보폭에서 네 선택 방식 비교',ylim=(0,105));bx.legend(fontsize=8)
for a in (ax,bx):a.set_xticks(x,[f'{i[-2:]}\n({v})' for i,v in s.n.items()]);a.set_xlabel('참가자 (힘판과 연결된 보폭 수)')
fig.savefig(out/'participants.png',dpi=155)
