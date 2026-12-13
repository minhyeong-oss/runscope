from pathlib import Path
import sys
import numpy as np
import pandas as pd
out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
sys.path.insert(0,str(exp/'hybrid_v1/src'))
import evaluate_hybrid as h
d=pd.read_csv(out/'prescore.csv').set_index('source_row')
seq=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')
p=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=d.loc[seq['source_rows']].reset_index()
assert set(d.subject)==set(h.SUBJECTS) and np.array_equal(d.subject,p['subjects']) and np.array_equal(d.subject,seq['subjects'])
fold=pd.read_csv(h.EXPERIMENT/'reports/development_meta_loso_cv.csv').set_index('held_out_subject')
base=np.zeros((len(d),64),dtype=int)
for s in h.SUBJECTS:
    mask=d.subject.eq(s)
    base[mask]=h.decoded_hybrid(p['tcn'][mask],p['boundary'][mask],h.CONFIGS[fold.loc[s,'selected_meta_config']])
gate=pd.read_csv(out/'five_gate_prescore.csv').set_index('source_row').loc[d.source_row]
assert len(d)==460 and gate.five.sum()==255 and d.neighbors.sum()==332
assert np.array_equal(gate.subject,d.subject) and np.array_equal(gate.side,d.side) and np.array_equal(gate.run,d.run)
d['five_gate']=gate.candidate.to_numpy()
assert np.allclose(d.five_gate,np.where(gate.five,d.rhythm,d.H))
modes=['H','rhythm','five_gate']
pred={m:base.copy() for m in modes}
for (s,r),g in d.groupby(['subject','run']):
    clk=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{r}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s
    for row in g.itertuples():
        i=row.Index; grid=np.linspace(max(clk.iloc[0],row.start-.12),min(clk.iloc[-1],row.start+row.duration),64)
        ids=np.flatnonzero(base[i]==1);end=np.flatnonzero(base[i]==3)[0];width=len(ids)
        assert abs(grid[ids[0]]-row.H)<1e-8
        for m in modes[1:]:
            start=int(np.clip(np.argmin(abs(grid-getattr(row,m))),1,end-width-1))
            pred[m][i,:start]=4;pred[m][i,start:start+width]=1;pred[m][i,start+width:end]=2
assert np.array_equal(pred['five_gate'],np.where(gate.five.to_numpy()[:,None],pred['rhythm'],base))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
target=d[d.neighbors & ~gate.five.to_numpy()].copy()
assert len(target)==77
cols=['heel_x','heel_y','foot_index_x','foot_index_y']
rows=[];curves={}
for (s,run,side),g in target.groupby(['subject','run','side']):
    fields=[f'{side}_{c}' for c in cols]
    pose=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']+fields)
    t=pose.source_time_s.to_numpy()
    for r in g.itertuples():
        grid=np.linspace(max(t[0],r.start-.12),min(t[-1],r.start+r.duration),64)
        prob=p['tcn'][r.Index,:,0]
        v0,v1=np.interp([r.H,r.rhythm],grid,prob)
        axis=(t-r.H)*1000;tr=[]
        vals={}
        for key,field in zip(cols,fields):
            v=pose[field].to_numpy();a,b=np.interp([r.H,r.rhythm],t,v)
            tr.append(100*(v-a));vals[key]=100*(b-a)
        rows.append(dict(source_row=r.source_row,subject=s,run=run,side=side,shift=(r.rhythm-r.H)*1000,prob_change=100*(v1-v0),p0=v0,p1=v1,**vals))
        curves[r.source_row]=(axis,tr,(grid-r.H)*1000,prob)
f=pd.DataFrame(rows).merge(pd.read_csv(out/'neighbors_prescore.csv',usecols=['source_row','before_ms','after_ms']),on='source_row',validate='one_to_one')
f['gap']=abs(f.after_ms-f.before_ms)
f.to_csv(out/'cues77_prescore.csv',index=False)
# Reference phase sequences are read only after all features have been saved.
truth=seq['y']
labels=[]
for r in target.itertuples():
    vals={}
    for k in [1,2]:
        ref=truth[r.Index]==k
        for name in ['H','rhythm']:
            est=pred[name][r.Index]==k
            vals[name+str(k)]=2*np.sum(ref&est)/(ref.sum()+est.sum())
        vals['delta'+str(k)]=vals['rhythm'+str(k)]-vals['H'+str(k)]
    labels.append(dict(source_row=r.source_row,**vals))
f=f.merge(pd.DataFrame(labels),on='source_row',validate='one_to_one')
f['delta']=(f.delta1+f.delta2)/2
f['outcome']=np.select([f.delta>1e-10,f.delta< -1e-10],['도움','악화'],default='동일')
f.to_csv(out/'cues77_scored.csv',index=False)
focus=[338,341,343,354,372]
for label,g in [('all',f),('remainder',f[~f.source_row.isin(focus)])]:
 print(label,g.groupby('outcome')[['gap','heel_x','foot_index_x','prob_change']].agg(['size','min','median','max']).round(1).to_string())
print('stage counts',np.sign(f[['delta1','delta2']]).apply(pd.Series.value_counts).fillna(0))
print(f[f.source_row.isin(focus)][['source_row','before_ms','after_ms','heel_x','foot_index_x','prob_change','delta1','delta2','outcome']].round(3).to_string(index=False))
print('missing',f.heel_x.isna().sum())
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(5,4,figsize=(15,9),layout='constrained')
for n,ax in zip(focus,axes):
 r=f[f.source_row==n].iloc[0];ts,tr,grid,prob=curves[n]
 ax[0].barh([1,0],[r.before_ms,r.after_ms],color=['#446284','#728f77'])
 ax[0].set(yticks=[1,0],yticklabels=['앞','뒤'],xlim=(0,1100),ylabel=f'{r.subject[-2:]} #{n} · {r.outcome}')
 for j in [0,1]:
    for idx,c in [(j,'#276c9b'),(j+2,'#bb6536')]:ax[j+1].plot(ts,tr[idx],'.-',color=c,ms=3)
 ax[3].plot(grid,prob,color='#604b83');ax[3].set_ylim(-.02,1.02)
 for a in ax[1:]:a.axvline(0,color='gray',ls=':');a.axvline(r['shift'],color='#158171');a.set_xlim(-100,100)
for a,title in zip(axes[0],['앞·뒤 보폭 간격(ms)','수평 변위(% 너비)','수직 변위(% 높이)','TCN 착지 확률']):a.set_title(title)
fig.suptitle('동일 보폭의 영상 신호 · 파랑 뒤꿈치 / 주황 발끝 · 회색 기존 착지(0 ms) / 초록 리듬 보정')
fig.savefig(out/'cues77_examples.png',dpi=145);plt.close(fig)
fig,axes=plt.subplots(1,4,figsize=(13,4),layout='constrained')
for ax,(key,title) in zip(axes,[('gap','앞뒤 간격 차이 절댓값 (ms)'),('heel_x','뒤꿈치 수평 이동 (% 너비)'),('foot_index_x','발끝 수평 이동 (% 너비)'),('prob_change','TCN 착지 확률 변화 (%p)')]):
 for j,(k,c) in enumerate([('도움','#16806c'),('악화','#b64c32'),('동일','#657486')]):
    a=f[f.outcome==k].sort_values('source_row');v=a[key].dropna()
    ax.scatter(j+np.linspace(-.12,.12,len(v)),v,s=14,alpha=.65,color=c)
    ax.plot([j-.18,j+.18],[v.median()]*2,color='black')
 ax.set(xticks=[0,1,2],xticklabels=['도움','악화','동일'],title=title)
fig.suptitle('77보폭 · 점은 각 보폭, 검은 선은 중앙값')
fig.savefig(out/'cues77_groups.png',dpi=150)
plt.close(fig)
fig,axes=plt.subplots(3,4,figsize=(14,8),sharey='col',sharex='col',layout='constrained')
clock=np.arange(-100,101,5)
for group,ax in zip(['도움','악화','동일'],axes):
    subset=f[f.outcome==group]
    ax[0].scatter(subset.before_ms,subset.after_ms,s=16,color='#446284')
    ax[0].set_ylabel(f'{group} ({len(subset)}보폭)\n뒤 간격 (ms)')
    ax[0].axline((650,650),slope=1,ls=':',color='gray')
    for col,indices in enumerate([[0,2],[1,3],[4]],start=1):
        for idx,color in zip(indices,['#276c9b','#bb6536'] if col<3 else ['#604b83']):
            arr=[]
            for n in subset.source_row:
                ts,tr,grid,prob=curves[n]
                x,y=(ts,tr[idx]) if idx<4 else (grid,prob)
                arr.append(np.interp(clock,x,y,left=np.nan,right=np.nan))
            ax[col].plot(clock,np.array(arr).T,color=color,alpha=.09)
            ax[col].plot(clock,np.nanmedian(arr,axis=0),color=color,lw=2)
        ax[col].axvline(0,color='gray',ls=':')
for a,title in zip(axes[0],['앞·뒤 같은 발 보폭 간격','수평 변위 (% 너비)','수직 변위 (% 높이)','TCN 착지 확률']):a.set_title(title)
for a in axes[-1,1:]:a.set_xlabel('기존 착지 기준 시간 (ms)')
axes[-1,0].set_xlabel('앞 간격 (ms)')
fig.suptitle('개발군 77보폭의 시간 곡선 · 가는 선은 각 보폭, 굵은 선은 중앙값 · 파랑 뒤꿈치 / 주황 발끝')
fig.savefig(out/'cues77_all_curves.png',dpi=145)
