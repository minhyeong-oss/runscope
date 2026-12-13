"""Compare saved development runs. No estimator fitting and no held-out test inputs."""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from sklearn.metrics import f1_score

out=Path(__file__).resolve().parent
app=out.parent
exp=app.parents[1]/'experiments'
sys.path.insert(0,str(exp/'hybrid_v1/src'))
import evaluate_hybrid as h
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
prob=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
idx=seq['source_rows']
df=pd.read_csv(exp/'boundary_regression_v1/artifacts/development_matched_strides.csv').iloc[idx].reset_index(drop=True)
fold=pd.read_csv(exp/'hybrid_v1/reports/development_meta_loso_cv.csv').set_index('held_out_subject')
arch=pd.read_csv(exp/'four_phase_dual_window_v1/five_baselines_development_loso.csv')
old=pd.read_csv(exp/'development_landing_signed_v1/per_stride.csv').set_index(['model','source_row'])
frames=pd.read_csv(app/'native_frames.csv.gz').query('rate==33').groupby('row')
assert len(df)==460 and set(df.subject)==set(h.SUBJECTS) and np.array_equal(seq['y'],prob['truth'])
assert np.array_equal(df.subject,prob['subjects']) and np.array_equal(df.run,seq['runs']) and np.array_equal(df.side,seq['sides'])
dec=lambda pp: np.stack([h.tcn.monotonic_decode(np.log(np.clip(x,1e-8,1))) for x in pp])
paths={'Ridge':dec(prob['boundary']),'TCN':dec(prob['tcn'])}
for name in ['Timing','Hybrid']:paths[name]=np.empty_like(seq['y'])
for sub in h.SUBJECTS:
    test=(df.subject==sub).to_numpy(); tab=df[test]
    # Frozen time rule: IC offset is zero. Other boundaries use training-fold speed medians.
    paths['Timing'][test]=dec(h.boundary_probabilities(tab,h.br.baseline_predict(df[~test],tab),64))
    paths['Hybrid'][test]=h.decoded_hybrid(prob['tcn'][test],prob['boundary'][test],h.CONFIGS[fold.loc[sub,'selected_meta_config']])
results=[]
for model,labels in paths.items():
    records=[]
    for i,r in enumerate(df.itertuples()):
        a=r.detected_start_source_time_s-10
        grid=np.linspace(max(0,a-.12),min(395/33,a+r.detected_stride_duration_s),64)
        onset=grid[np.flatnonzero(labels[i]==1)[0]]
        gt=a+r.target_ic_offset_s
        assert abs((onset-gt)*1000-old.at[(model,idx[i]),'error_ms'])<1e-6
        screen=np.rint(onset*33)/33
        f=frames.get_group(idx[i])
        pred=labels[i][np.abs((f.frame.to_numpy()[:,None]-1)/33-grid).argmin(axis=1)]
        records.append((r.subject,abs(screen-gt)<=1/33+1e-9,f.truth.to_numpy(),pred))
    for sub in [*h.SUBJECTS,'합산']:
        g=[r for r in records if sub=='합산' or sub==r[0]]
        hit=sum(r[1] for r in g); n=len(g)
        stages=f1_score(np.concatenate([r[2] for r in g]),np.concatenate([r[3] for r in g]),labels=[1,2,3,4],average=None)
        # Exactly one prediction per fixed reference stride. Each miss gives one FP and one FN.
        results.append([model,sub,n,hit,n-hit,n-hit,hit/n,*stages[1:],np.mean([hit/n,*stages[1:]])])
names=['model','subject','n','TP','FP','FN','landing','braking','propulsion','recovery','mixed']
scores=pd.DataFrame(results,columns=names)
new=pd.read_csv(out/'scores.csv').query('scope==460 and output=="screen"').copy()
new['model']='App '+new.rate.astype(str);new['n']=new.TP+new.FN
new=new.rename(columns={'landing_event_f1':'landing','제동':'braking','추진':'propulsion','회복':'recovery'})
scores=pd.concat([scores,new[names]],ignore_index=True)
scores.to_csv(out/'baseline_comparison.csv',index=False)
base_names=['timing','ridge','random_forest','extra_trees','tcn']
strict=arch[arch.model.isin(base_names)].groupby('model').macro_f1.mean()
strict.loc['Hybrid']=fold.macro_f1.mean()
print(scores.query('subject=="합산"').round(4).to_string(index=False));print(strict.round(4))
plt.rcParams['font.family']=FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
fig,axes=plt.subplots(1,2,figsize=(13.5,5.5),layout='constrained')
ordered=['Timing','Ridge','TCN','Hybrid','App 33','App 30']
labels=['시간 규칙','Ridge','TCN','하이브리드','앱 33 Hz','앱 30 Hz']
z=scores.query('subject=="합산"').set_index('model').loc[ordered]
for ax,col,title in zip(axes,['landing','mixed'],['화면 착지 이벤트 F1 · ±30.3 ms','4단계 혼합 평균']):
    y=np.array([0,1,2,3,4.8,5.8])
    bars=ax.barh(y,z[col],color=['#91aabb']*3+['#166b67','#b86226','#b86226'],height=.62)
    ax.bar_label(bars,fmt='%.4f',padding=3)
    ax.set(yticks=y,yticklabels=labels,xlim=(0,1.03),ylim=(6.5,-.6),title=title)
    ax.axhline(4,color='#999',lw=.8);ax.axvline(.85,color='#69757c',ls=':',lw=1);ax.grid(axis='x',alpha=.12)
fig.suptitle('Twente 개발 460보폭 | 위 4행은 참가자 제외 검증 · 아래 2행은 학습 참가자의 앱 출력',fontsize=14)
fig.savefig(out/'baseline_event_comparison.png',dpi=165);plt.close(fig)
fig,ax=plt.subplots(figsize=(9.2,4.6),layout='constrained')
v=strict.reindex([*base_names,'Hybrid']);bars=ax.barh(range(6),v,color=['#91aabb']*5+['#166b67'])
ax.set(yticks=range(6),yticklabels=['시간 규칙','Ridge','Random Forest','Extra Trees','TCN','하이브리드'],xlim=(0,1),title='다섯 베이스라인과 하이브리드 | 참가자 제외 검증 · 기존 프레임 Macro F1')
ax.invert_yaxis();ax.bar_label(bars,fmt='%.4f',padding=4);ax.set_xlabel('보폭당 64시점 · 7명 동일 가중 · 착지 허용 오차 미적용')
fig.savefig(out/'five_baseline_strict.png',dpi=165);plt.close(fig)
