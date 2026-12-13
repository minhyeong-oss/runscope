from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
source=exp/'development_landing_signed_v1'
art=exp/'boundary_regression_v1/artifacts'
old=pd.read_csv(out.parent/'landing_visual_review_29/cases.csv').set_index('key')
meta=pd.read_csv(art/'development_matched_strides.csv').rename_axis('source_row').reset_index()
errors=pd.read_csv(source/'per_stride.csv').pivot(index=['subject','source_row'],columns='model',values='error_ms').reset_index()
rows=errors.merge(meta,on=['subject','source_row'],validate='one_to_one')
assert len(rows)==460 and len(old)==29
limit=1000/33
records=[]
for (subject,run,side),prev in old.groupby(['subject','run','side']):
    assert (subject,side) in [('Subj05','right'),('Subj10','left'),('Subj12','right')]
    pose=pd.read_csv(art/f'raw_pose/{subject}_run{run}_side_10s_to_22s_mediapipe.csv')
    clk=pose.source_time_s.to_numpy()
    for r in rows.query('subject==@subject and run==@run and side==@side').itertuples():
        key=f'{subject}_{run}_{r.source_row}'
        case=key in prev.index
        if not case and max(abs(r.Ridge),abs(r.Hybrid))>limit+1e-9: continue
        mid=np.argmin(abs(clk-r.detected_start_source_time_s-r.target_ic_offset_s))
        assert mid>=6 and mid+6<len(clk)
        ids=np.arange(mid-6,mid+7)
        x=np.stack([pose.loc[ids,[f'{leg}_{j}_x' for j in ('knee','ankle','heel','foot_index')]].to_numpy() for leg in ('left','right')],axis=1)
        finite_frame=np.isfinite(x).all(axis=(1,2))
        valid=int((finite_frame[1:] & finite_frame[:-1]).sum())
        direct=abs(np.diff(x,axis=0)).mean(axis=(1,2))
        swapped=abs(x[1:,::-1]-x[:-1]).mean(axis=(1,2))
        jump=((direct>.03)&(swapped<.65*direct)).any()
        if case:
            assert jump==prev.loc[key,'swap_screen'] and np.isclose(r.TCN,prev.loc[key,'TCN'])
        records.append(dict(subject=subject,run=run,side=side,source_row=r.source_row,group='case' if case else 'control',valid_pairs=valid,jump=int(jump),TCN=r.TCN,Ridge=r.Ridge,Hybrid=r.Hybrid))
d=pd.DataFrame(records)
d.to_csv(out/'strides.csv',index=False)
stats=d.groupby(['subject','run','group']).agg(n=('jump','size'),jumps=('jump','sum'),median_ms=('TCN','median'))
print(stats.round(1).to_string())
print(d.groupby(['subject','group']).agg(n=('jump','size'),jumps=('jump','sum'),median=('TCN','median')).round(1))
assert (d.group=='case').sum()==29
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists(): plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(1,2,figsize=(12,7),layout='constrained',sharey=True)
colors={'case':'#ae492a','control':'#207886'}
labels=[];ys=[]
for i,((s,run),grp) in enumerate(d.groupby(['subject','run'])):
    ys.append(i);labels.append(f'{s[-2:]} {"왼발" if s=="Subj10" else "오른발"} · run{run}')
    for k,off in [('case',-.15),('control',.15)]:
        g=grp[grp.group==k];y=i+off
        if g.empty:
            axes[0].text(2,y,'대조 없음',va='center',fontsize=8);continue
        val=g.jump.mean()*100
        axes[0].barh(y,val,height=.21,color=colors[k])
        axes[0].text(val+1.5,y,f'{g.jump.sum()}/{len(g)}',va='center',fontsize=9)
        axes[1].scatter(g.TCN,y+np.linspace(-.055,.055,len(g)),s=15,alpha=.42,color=colors[k])
        axes[1].plot(g.TCN.median(),y,marker='D',ms=6,color=colors[k])
axes[0].set(xlim=(-2,122),xticks=[0,25,50,75,100],xlabel='경고가 발생한 보폭 (%)',title='관절선 튐 경고 · 건수 / 보폭')
axes[0].set_yticks(ys,labels);axes[0].invert_yaxis()
axes[1].axvspan(-limit,limit,color='#888888',alpha=.09);axes[1].axvline(0,color='#444444',lw=1)
axes[1].set(title='TCN 착지 오차 · 점은 보폭, ◆는 중앙값',xlabel='힘판보다 빠름 ← ms → 늦음')
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=colors['case'],label='이전 불일치 사례'),Patch(color=colors['control'],label='두 모델 모두 적중한 대조군')],loc='outside lower center',ncol=2)
fig.suptitle('같은 참가자·발·시험 안에서 비교')
fig.savefig(out/'comparison.png',dpi=160)
