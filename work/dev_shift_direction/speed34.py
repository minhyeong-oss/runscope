from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

out=Path(__file__).resolve().parent
exp=out.parents[1]/'experiments'
art=exp/'boundary_regression_v1/artifacts'
keys=['source_row','subject','run','side']
d=pd.read_csv(out/'matched_early_prescore.csv').merge(pd.read_csv(out/'directions_prescore.csv',usecols=keys+['R','H']),on=keys,validate='one_to_one')
assert len(d)==34 and set(d.subject)=={'Subj07','Subj10'} and np.allclose(d.advance,1000*(d.R-d.H)) and (d.advance>0).all()
for field,src in [('heel_speed','heel_x'),('toe_speed','foot_index_x')]:
    d[field]=d[src]*1000/d.advance
seq=np.load(exp/'temporal_tcn_v1/artifacts/development_sequences_64.npz')
comp=np.load(exp/'hybrid_v1/artifacts/development_oof_component_probabilities.npz')
meta=pd.read_csv(art/'development_matched_strides.csv',usecols=['detected_start_source_time_s','detected_stride_duration_s'])
curves={}
for (s,run),g in d.groupby(['subject','run']):
    clk=pd.read_csv(art/f'raw_pose/{s}_run{run}_side_10s_to_22s_mediapipe.csv',usecols=['source_time_s']).source_time_s.to_numpy()
    for r in g.itertuples():
        i=np.flatnonzero(seq['source_rows']==r.source_row).item()
        assert seq['subjects'][i]==comp['subjects'][i]==s and seq['runs'][i]==run and seq['sides'][i]==r.side
        m=meta.iloc[r.source_row]; t=m.detected_start_source_time_s
        grid=np.linspace(max(clk[0],t-.12),min(clk[-1],t+m.detected_stride_duration_s),64)
        p=comp['tcn'][i,:,0]
        assert np.allclose(np.interp([r.H,r.R],grid,p),[r.ph,r.pr])
        curves[r.source_row]=((grid-r.R)*1000,p)
d.to_csv(out/'speed34_prescore.csv',index=False)
score=pd.read_csv(out/'matched_early_roster.csv',usecols=keys+['group'])
d=d.merge(score,on=keys,validate='one_to_one')
assert d.group.value_counts().to_dict()==dict(both=17,gain=10,neither=4,loss=3)
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
colors=dict(both='#2b74a8',gain='#b14821',loss='#b14821',neither='#795a92')
names=dict(both='둘 다 적중',gain='복구',loss='손실',neither='둘 다 실패')
for s,g in d.groupby('subject'):
    strata=list(g.groupby(['run','side']))
    fig,axes=plt.subplots(len(strata),2,figsize=(12,len(strata)*2.9+1.2),layout='constrained',height_ratios=[max(5,len(a)) for _,a in strata])
    for ax,((run,side),part) in zip(axes,strata):
        a,b=ax
        part=part.assign(control=part.group.isin(['both','neither'])).sort_values(['control','group','source_row'])
        for y,r in enumerate(part.itertuples()):
            c=colors[r.group]
            if np.isfinite(r.heel_speed) and np.isfinite(r.toe_speed):
                a.plot([r.heel_speed,r.toe_speed],[y,y],lw=1,color=c)
                a.scatter(r.heel_speed,y,facecolors='white',edgecolors=c,s=45)
                a.scatter(r.toe_speed,y,marker='x',color=c,s=35)
            else:a.text(0,y,'속도 판독 불가',fontsize=8)
            x,p=curves[r.source_row]
            b.plot(x,p,color=c,alpha=.78,ls='--' if r.group=='neither' else '-',lw=1.4)
            b.scatter(-r.advance,r.ph,color=c,s=15)
        a.axvline(0,color='#777',ls=':');b.axvline(0,color='#777',ls=':')
        a.set(yticks=np.arange(len(part)),yticklabels=[f'{names[r.group]} #{r.source_row}' for r in part.itertuples()],ylim=(len(part)-.4,-.6),xlabel='수평 평균속도 (영상 너비 %/초)',title=f'run{run} · '+('왼발' if side=='left' else '오른발'))
        a.tick_params(labelsize=8)
        b.set(xlim=(-120,75),ylim=(-.03,1.03),xlabel='Ridge 기준 시간 (ms)',ylabel='TCN 착지 확률')
    fig.suptitle(s[-2:]+'번 · ○ 뒤꿈치 / × 발끝   |   곡선 위 점은 하이브리드 시점\n주황: '+('복구' if s=='Subj07' else '손실')+'   파랑: 둘 다 적중   보라 점선: 둘 다 실패')
    fig.savefig(out/f'speed34_{s[-2:]}.png',dpi=145);plt.close(fig)
print(d.groupby(['subject','run','side','group'])[['heel_speed','toe_speed','ph','pr']].agg(['min','max']).round(2).to_string())
print(d.query("subject=='Subj10'")[['source_row','group','advance','heel_speed','toe_speed','ph','pr']].round(3).to_string(index=False))
