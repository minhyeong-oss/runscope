from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
sys.path.insert(0,str(exp/'hybrid_v1/src'))
import evaluate_hybrid as h
index=np.load(h.TCN_DIR/'artifacts/development_sequences_64.npz')['source_rows']
bundle=np.load(h.EXPERIMENT/'artifacts/development_oof_component_probabilities.npz')
d=pd.read_csv(out/'prescore.csv').set_index('source_row').loc[index].reset_index()
assert set(d.subject)=={'Subj'+x for x in ['05','06','07','08','09','10','12']} and np.array_equal(d.subject,bundle['subjects'])
ids=set(pd.read_csv(out/'cues77_prescore.csv').source_row)
tcn=bundle['tcn']
rows=[]
for (s,run),trial in d.groupby(['subject','run']):
    if ids.isdisjoint(trial.source_row):continue
    pose=pd.read_csv(h.BOUNDARY_DIR/f'artifacts/raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv')
    cap=cv2.VideoCapture(str(out.parents[1]/f'data/twente_rgb/side_running/Videos_anonymized/{s}/run_{run}_side_anonymized.avi'))
    scale=np.array([cap.get(3),cap.get(4)]);cap.release();assert min(scale)>0
    t=pose.source_time_s.to_numpy()
    for side,g in trial.groupby('side'):
        g=g.sort_values('H')
        for j,target in enumerate(g.source_row):
            if target not in ids:continue
            assert 0<j<len(g)-1
            for loc,r in zip(['prev','cur','next'],g.iloc[j-1:j+2].itertuples()):
                a=np.argmin(abs(t-r.H))
                z=pose.iloc[max(0,a-2):a+3]
                def coords(leg,joint):
                    return z[[f'{leg}_{joint}_x',f'{leg}_{joint}_y']].to_numpy()*scale
                def norm(v):return np.linalg.norm(v,axis=-1)
                heel=coords(side,'heel');toe=coords(side,'foot_index')
                other='right' if side=='left' else 'left'
                def mid(leg):return (coords(leg,'heel')+coords(leg,'foot_index'))/2
                footlen=norm(heel-toe)
                # Closeness is large when the two projected feet overlap in the camera.
                close=1/(1+norm(mid(other)-mid(side))/np.maximum(footlen,1))
                shin=norm(coords(side,'knee')-coords(side,'ankle'))
                jump=abs(np.diff(shin))/np.maximum((shin[:-1]+shin[1:])/2,1)
                v=z[[f'{side}_{joint}_visibility' for joint in ['ankle','heel','foot_index']]].to_numpy()
                grid=np.linspace(max(t[0],r.start-.12),min(t[-1],r.start+r.duration),64)
                def stat(x,fn):return fn(x[np.isfinite(x)]) if np.isfinite(x).any() else np.nan
                rows.append(dict(target=target,subject=s,run=run,side=side,location=loc,source_row=r.source_row,
                    overlap=stat(close,np.max),visibility_loss=1-stat(v,np.mean),jump=stat(jump,np.max),
                    low_p=1-np.interp(r.H,grid,tcn[r.Index,:,0]),missing=1-np.isfinite(footlen).sum()/5))
f=pd.DataFrame(rows)
assert len(f)==231 and len(ids)==77
f.to_csv(out/'triplet77_video.csv',index=False)
# Freeze all scores before looking up the reference. Contrast current with the worse neighbour.
features=['overlap','visibility_loss','jump','low_p']
w={k:f.pivot(index='target',columns='location',values=k) for k in features}
diff=pd.DataFrame({k:a.cur-a[['prev','next']].max(axis=1,skipna=False) for k,a in w.items()})
diff['combined']=sum(diff[k].rank(pct=True) for k in features)/4
diff.to_csv(out/'triplet77_contrasts.csv')
scores=pd.read_csv(out.parent/'dev_shift_direction/swap_fallback/scored.csv',usecols=['source_row','Herr'])
sc=f.merge(scores,on='source_row',validate='many_to_one')
err=sc.pivot(index='target',columns='location',values='Herr').abs()
margin=err.cur-err[['prev','next']].max(axis=1)
assert (margin.abs()>1e-8).all()
cls=margin.gt(0);win=err.idxmax(axis=1)
print('largest',win.value_counts().to_dict(),'near ties within frame',sum(abs(margin)<=1000/33),'missing',diff.isna().sum().to_dict(),'missing windows',sum(f.missing>0))
print('unique',f.source_row.nunique())
def auc(y,x):
    valid=x.notna()
    return roc_auc_score(y[valid],x[valid]) if y[valid].nunique()==2 else np.nan
sub=f[f.location=='cur'].set_index('target').subject
summary=[]
for sid,ix in [('전체',cls.index)]+list(sub.groupby(sub).groups.items()):
    vals={k:auc(cls.loc[ix],diff.loc[ix,k]) for k in diff}
    summary.append(dict(subject=sid,n=len(ix),current=int(cls.loc[ix].sum()),**vals))
sm=pd.DataFrame(summary);print(sm.round(3).to_string(index=False))
sm.to_csv(out/'triplet77_auc.csv',index=False)
print(diff.loc[[338,372]].round(3))
print('unique winners',sum(err.max(axis=1)<=1000/33))
sc.to_csv(out/'triplet77_final_score.csv',index=False)
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(2,4,figsize=(14,7),layout='constrained')
colors=['#14797a','#b85840']
for col,(k,title) in enumerate(zip(features,['양발 겹침 근접도','발 관절 가시성 저하','정강이 길이 급변','TCN 착지 확률 저하 (1−p)'])):
    a=w[k][['prev','cur','next']]
    for row,mask in enumerate([cls,~cls]):
        b=a[mask];ax[row,col].plot(b.T.to_numpy(),color=colors[row],alpha=.13,lw=1)
        ax[row,col].plot(b.median().to_numpy(),'o-',color=colors[row],lw=3)
        ax[row,col].set_xticks([0,1,2],['앞','현재','뒤'])
        ax[row,col].set_ylim(-.04,max(.1,float(a.max().max())*1.05))
        if row==0:ax[row,col].set_title(title)
        if col==0:ax[row,col].set_ylabel(('현재 오차 최대' if row==0 else '이웃 오차 최대')+f' ({len(b)}건)')
fig.suptitle('같은 발 연속 세 착지 · 가는 선은 각 사례, 굵은 선은 중앙값')
fig.savefig(out/'triplet77_signals.png',dpi=155);plt.close(fig)
fig,ax=plt.subplots(figsize=(10,5),layout='constrained')
names=['양발 근접','가시성 저하','관절선 급변','TCN 확률 저하','4개 결합']
for j,k in enumerate(diff):
    for idx,mask in enumerate([cls,~cls]):
        v=diff.loc[mask,k].dropna()
        # Plot percentiles to put different feature units on a shared axis.
        ranks=diff[k].rank(pct=True).loc[v.index]
        color=colors[idx];x=j+(-.16 if idx==0 else .16)
        ax.scatter(x+np.linspace(-.09,.09,len(v)),ranks,color=color,alpha=.55,s=15,label=['현재 오차 최대','이웃 오차 최대'][idx] if j==0 else None)
        ax.plot([x-.1,x+.1],[ranks.median()]*2,c='black')
ax.set_xticks(range(5),[f'{n}\nAUC {sm.iloc[0][k]:.2f}' for n,k in zip(names,diff)])
ax.set(ylabel='현재가 이웃보다 의심스러운 정도 (77건 내 순위)',title='현재와 두 이웃 중 더 의심스러운 쪽 비교 · 각 점은 한 사례')
ax.legend(loc='upper center',bbox_to_anchor=(.5,-.15),ncol=2)
fig.savefig(out/'triplet77_discrimination.png',dpi=155)
