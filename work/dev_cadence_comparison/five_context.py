from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
d=pd.read_csv(out/'prescore.csv').sort_values(['subject','run','side','start'])
assert len(d)==460 and set(d.subject)=={'Subj'+s for s in ('05','06','07','08','09','10','12')}
d['offset_ms']=(d.H-d.start)*1000
rows=[]
for _,g in d.groupby(['subject','run','side']):
    g=g.reset_index(drop=True)
    for j,r in g.iterrows():
        if not r.neighbors:continue
        w=g.iloc[max(0,j-2):j+3]
        before=j>=2 and abs(g.start[j-2]+g.duration[j-2]-g.start[j-1])<=1/33+1e-9
        after=j+2<len(g) and abs(g.start[j+1]+g.duration[j+1]-g.start[j+2])<=1/33+1e-9
        a,b=g.iloc[j-1],g.iloc[j+1]
        anchor=(b.start-2*r.start+a.start)*1000/4
        shift=(r.rhythm-r.H)*1000
        row=dict(source_row=r.source_row,subject=r.subject,run=r.run,side=r.side,outer_before=before,outer_after=after,anchor=anchor,shift=shift,pose_model=shift-anchor)
        if before and after:
            ref=(g.offset_ms[j-2]+g.offset_ms[j+2])/2
            cur=-(r.offset_ms-ref)/2; near=(a.offset_ms+b.offset_ms-2*ref)/4
            assert np.isclose(shift,anchor+cur+near)
            alt=w.loc[w.index!=j,'offset_ms'].median()
            alt_terms=[anchor,-(r.offset_ms-alt)/2,(a.offset_ms+b.offset_ms-2*alt)/4]
            row['alternative']=['영상 후보','현재 시점','양옆 시점'][np.argmax(np.abs(alt_terms))]
            row.update(current=cur,neighbor=near,dominant=['영상 후보','현재 시점','양옆 시점'][np.argmax(np.abs([anchor,cur,near]))])
        rows.append(row)
f=pd.DataFrame(rows);assert len(f)==332
f.to_csv(out/'five_context_prescore.csv',index=False)
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
q=d[d.source_row.between(350,355)]
assert q.subject.eq('Subj10').all() and q.side.eq('left').all() and np.allclose(q.start.to_numpy()[1:],(q.start+q.duration).to_numpy()[:-1])
fig,ax=plt.subplots(2,1,figsize=(9,6),layout='constrained')
xx=q.source_row.to_numpy()
for c,name,marker in [('start','영상 후보','o'),('H','하이브리드','s')]:
    ax[0].plot(xx[1:]-.5,np.diff(q[c])*1000,marker=marker,label=name)
ax[0].set(xticks=xx[1:]-.5,xticklabels=[f'{a}→{b}' for a,b in zip(xx[:-1],xx[1:])],ylabel='간격 (ms)',title='10번 run63 왼발 · 연속 관측 구간');ax[0].legend()
ax[1].axhline(0,color='#777',lw=.8);ax[1].bar(xx,q.offset_ms,color='#31779a')
ax[1].set(xticks=xx,xlabel='보폭 ID',ylabel='하이브리드 - 영상 후보 (ms)')
fig.savefig(out/'five_context_10.png',dpi=160);plt.close(fig)
# Only now attach the archived outcome groups.
lab=pd.read_csv(out/'neighbors30_scored.csv',usecols=['source_row','result'])
q=f.merge(lab,on='source_row',validate='one_to_one');assert len(q)==30
q.to_csv(out/'five_context_scored.csv',index=False)
print(q.groupby(['result','dominant'],dropna=False).size());print(f.query('source_row in [352,353,354]').round(1).to_string(index=False))
print(q.groupby('result')[['anchor','pose_model']].agg(lambda x:x.abs().median()))
fig,axes=plt.subplots(1,2,figsize=(12,11),layout='constrained',sharey=True)
q=q.sort_values(['result','subject','source_row'])
y=np.arange(len(q))
for ax,fields in zip(axes,[['anchor','pose_model'],['current','neighbor']]):
    for c,m,color,name in [('anchor','o','#34769b','영상 후보 간격'),('pose_model','x','#9c522b','모델 시점 차이 합'),('current','o','#197761','현재 시점'),('neighbor','x','#914c86','양옆 시점')]:
        if c in fields:ax.scatter(q[c],y,marker=m,color=color,label=name)
    ax.axvline(0,color='#888',lw=.8);ax.legend(loc='lower right',fontsize=8);ax.set_xlabel('보정 이동량에 기여한 값 (ms) · 양수는 늦춤')
for j,row in enumerate(q.itertuples()):
    if pd.isna(row.current):axes[1].text(0,j,'5보폭 미확보',ha='center',va='center',fontsize=7,backgroundcolor='white')
axes[0].set(yticks=y,yticklabels=[f'{r.result} {r.subject[-2:]} {r.side[0].upper()} #{r.source_row}' for r in q.itertuples()],title='전체 30건 · 영상 후보와 모델 시점 분해')
axes[0].invert_yaxis();axes[1].set_title('연속 5보폭 · 모델 시점 기여분 분해')
fig.savefig(out/'five_context_30.png',dpi=155)
