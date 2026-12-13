from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np,pandas as pd
from scipy.signal import savgol_filter,find_peaks
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
dev=['Subj'+s for s in ('05','06','07','08','09','10','12')]
rows=[]
for s in dev:
 for run in (63,81,99):
    pose=pd.read_csv(br.POSE_ROOT/f'{s}_run{run}_side_10s_to_22s_mediapipe.csv')
    get=lambda k:br.interpolate_column(pose,k)
    fps=pose.fps.iloc[0];assert fps==33
    for foot in ('left','right'):
        old,_,direction=br.detect_contacts(pose,foot)
        x=direction*(get(foot+'_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2)
        new,_=find_peaks(savgol_filter(.62*br.robust_z(x),9,2),distance=int(round(.55*fps)),prominence=.35)
        for model,ix in [('base',old),('heel',new)]:
            period=np.diff(ix)/fps
            ix=ix[:-1][(period>=.45)&(period<=1.20)]
            for i in ix:rows.append((s,run,foot,model,i,pose.source_time_s.iloc[i]))
cols=['subject','run','side']
pred=pd.DataFrame(rows,columns=cols+['model','window_index_0based','time'])
pred.to_csv(out/'dev_heelonly_prescore.csv',index=False)
audit=root/'work/landing_blind_study_v2/private/twente_development_tolerance_v1'
truth=pd.read_csv(audit/'private_development_contacts.csv')
excluded=pd.read_csv(audit/'private_excluded_frames.csv')
assert set(truth.subject)==set(dev) and len(truth)==647
pred=pred.merge(excluded[cols[:2]+['window_index_0based']].drop_duplicates().assign(ignore=True),how='left',on=cols[:2]+['window_index_0based'])
pred=pred[pred.ignore.isna()]
rows=[]
for key,g in truth.groupby(cols):
 s,run,foot=key
 candidates=pred[(pred.subject==s)&(pred.run==run)&(pred.side==foot)]
 result={}
 for m in ['base','heel']:
    ts=candidates[candidates.model==m].time.to_numpy()
    err=abs(ts[:,None]-g.video_clock_s.to_numpy())
    ok=err<=1/33+1e-9
    x,y=linear_sum_assignment(np.where(ok,err,10000.))
    result[m]=set(y[ok[x,y]])
    rows_n=len(ts)
    if m=='base':old_n=rows_n
 rows.append([s,run,foot,len(g),old_n,rows_n,len(result['base']),len(result['heel']),len(result['heel']-result['base']),len(result['base']-result['heel'])])
a=pd.DataFrame(rows,columns=cols+['gt','base_n','heel_n','base_tp','heel_tp','gain','loss'])
assert len(a)==42
metrics=a.columns[3:].tolist()
def summary(keys):
 b=a.groupby(keys)[metrics].sum() if keys else a[metrics].sum().to_frame().T
 for m in ['base','heel']:b[m+'_f1']=2*b[m+'_tp']/(b['gt']+b[m+'_n'])
 return b
per=summary(['subject','side']);total=summary([]);print(per.round(3));print(total.round(4).to_string(index=False))
ref=pd.read_csv(audit/'a_by_subject_and_foot.csv').query('frames==1').set_index(['subject','side']).reindex(per.index)
assert np.array_equal(per.base_tp,ref.tp) and np.array_equal(per.base_n,ref.pred)
per.to_csv(out/'dev_heelonly_byfoot.csv')
fig,axs=plt.subplots(2,2,figsize=(11,7),sharex=True,layout='constrained')
plt.rcParams['axes.unicode_minus']=False
font=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc')
for c,side in enumerate(['left','right']):
 b=per.xs(side,level='side');x=np.arange(len(b))
 ax=axs[0,c];ax.bar(x-.18,b.base_f1,width=.36,color='#878f98',label='기존 후보');ax.bar(x+.18,b.heel_f1,width=.36,color='#167b7c',label='전방 단독');ax.set_ylim(0,1);ax.set_title(['왼발','오른발'][c],fontproperties=font);ax.set_ylabel('F1');ax.legend(prop=font)
 ax=axs[1,c];ax.bar(x,b.gain,color='#167b7c',label='새로 맞힘');ax.bar(x,-b.loss,color='#bc6844',label='새로 놓침');ax.axhline(0,color='#444',lw=.7);ax.set_ylim(-max(per.loss)-4,max(per.gain)+5)
 for i,(_,v) in enumerate(b.iterrows()):
    ax.text(i,v.gain+.3,str(int(v.gain)),ha='center',fontsize=9);ax.text(i,-v.loss-.3,str(int(v.loss)),ha='center',va='top',fontsize=9)
 ax.set_xticks(x,[s[-2:] for s in b.index]);ax.set_xlabel('참가자',fontproperties=font);ax.legend(prop=font)
fig.suptitle('같은 발 착지 ±1프레임 · 참가자별 F1과 힘판 접지 적중 변화',fontproperties=font)
fig.savefig(out/'dev_heelonly_byfoot.png',dpi=160)
