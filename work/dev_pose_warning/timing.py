from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
keys=['subject','run','side','source_row']
flags=pd.read_csv(out/'stride_flags_before_scoring.csv').query("subject in ['Subj10','Subj12'] and status=='warning'")
pred=pd.read_csv(out.parent/'dev_landing_delay_gate/no_decel_prescore.csv',usecols=keys+['R','H'])
d=flags.merge(pred,on=keys,validate='one_to_one')
windows=pd.read_csv(out/'video_intervals.csv')
events=[]
for r in d.itertuples():
    lo,hi=sorted((r.R,r.H))
    for w in windows[(windows.subject==r.subject)&(windows.run==r.run)].itertuples():
        clock=np.linspace(w.start_video_s,w.end_video_s,w.flagged_transitions+1)
        for f in range(max(w.start_frame_0,r.start_frame_0),min(w.end_frame_0,r.end_frame_0)):
            j=f-w.start_frame_0
            a,b=clock[j:j+2]; t=(a+b)/2
            def loc(v):
                if v<lo-1e-9:return 'before'
                if v>hi+1e-9:return 'after'
                return 'between' if hi-lo>1e-9 else 'same'
            events.append(dict(source_row=r.source_row,frame=f,offset=(t-r.R)*1000,bin=loc(t),ambiguous=loc(a)!=loc(b),left=(a-r.R)*1000,right=(b-r.R)*1000))
ev=pd.DataFrame(events)
assert ev.groupby('source_row').size().sort_index().equals(d.set_index('source_row').flagged_pairs.sort_index())
ev.to_csv(out/'timing_prescore.csv',index=False)
cats=['before','between','after']
tim=ev.groupby('source_row').bin.agg(lambda v:'+'.join(c for c in cats+['same'] if c in set(v)))
d=d.join(tim,on='source_row')
# Attach force-based hit flags only after video-time assignments are fixed.
s=pd.read_csv(out/'scored.csv',usecols=keys+['R','H']).rename(columns={'R':'ridge_hit','H':'hybrid_hit'})
d=d.merge(s,on=keys,validate='one_to_one')
d['winner']=np.select([d.ridge_hit&~d.hybrid_hit,d.hybrid_hit&~d.ridge_hit,d.hybrid_hit&d.ridge_hit],['Ridge','Hybrid','both'],default='neither')
d['shift']=(d.H-d.R)*1000
d.to_csv(out/'timing_scored.csv',index=False)
print(pd.crosstab(d.subject,d.winner))
q=d[d.winner.isin(['Ridge','Hybrid'])].sort_values(['subject','winner','run','source_row'])
print(pd.crosstab([q.subject,q.winner],q.bin))
for (s,w),g in q.groupby(['subject','winner']):
    print(s,w,len(g), [(c,sum(g.bin.str.contains(c))) for c in cats], 'earlier/later',sum(g['shift']<0),sum(g['shift']>0),'median shift',g['shift'].median())
    print('boundary any',ev[ev.source_row.isin(g.source_row)].groupby('source_row').ambiguous.any().sum())
font=Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists():plt.rcParams['font.family']=font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus']=False
fig,ax=plt.subplots(2,2,figsize=(14,10),layout='constrained',width_ratios=[1,2.3])
for (subject,g),axes in zip(q.groupby('subject'),ax):
    l,r=axes
    for k,(win,ko,col) in enumerate([('Ridge','Ridge만','#317398'),('Hybrid','하이브리드만','#ae4c32')]):
        data=g[g.winner==win]
        bars=l.bar(np.arange(3)+(-.18 if k==0 else .18),[data.bin.str.contains(c).sum() for c in cats],width=.34,color=col,label=f'{ko} ({len(data)}건)')
        l.bar_label(bars,padding=2)
    l.set(xticks=np.arange(3),xticklabels=['두 시점 전','두 시점 사이','두 시점 후'],ylabel='해당 경고가 있는 보폭 수',title=f'{subject[-2:]}번 · 구간 간 중복 포함');l.legend(fontsize=8)
    l.set_ylim(0,max(4,l.get_ylim()[1]*1.2))
    for y,row in enumerate(g.itertuples()):
        col='#317398' if row.winner=='Ridge' else '#ae4c32'
        r.plot([0,row.shift],[y,y],color=col,lw=3)
        r.scatter(row.shift,y,marker='x',s=32,color=col)
        v=ev[ev.source_row==row.source_row]
        r.hlines(np.full(len(v),y+.19),v.left,v.right,color='#ae9138',lw=2)
        r.scatter(v.offset,np.full(len(v),y+.19),marker='|',s=35,color='#5e4815')
    r.axvline(0,color='#555',ls=':');r.set(yticks=np.arange(len(g)),yticklabels=[f'{x.run} {x.side[0].upper()} #{x.source_row}' for x in g.itertuples()],ylim=(len(g)-.3,-.6),title='0 = Ridge, × = 하이브리드, 황토색 = 경고 프레임 구간',xlabel='Ridge 착지 시점 기준 (ms)')
    r.tick_params(axis='y',labelsize=8)
fig.savefig(out/'warning_timing.png',dpi=145)
