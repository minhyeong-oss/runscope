from pathlib import Path
import sys
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parents[1]/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
d=pd.read_csv(out/'s05_candidate_prescore.csv')
assert set(d.id)=={15,69,81}
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axs=plt.subplots(2,3,figsize=(12,6),layout='constrained',sharey='row')
rows=[]
for ax,r in zip(axs.T,d.itertuples()):
 assert r.subject=='Subj05' and r.side=='right' and r.run in (63,99)
 pose=pd.read_csv(br.POSE_ROOT/f'Subj05_run{r.run}_side_10s_to_22s_mediapipe.csv')
 t=pose.source_time_s.to_numpy();v=np.argmin(abs(t-r.visual));c=np.argmin(abs(t-r.start))
 peaks,original,sgn=br.detect_contacts(pose,'right')
 assert c in peaks and np.isclose(t[v],r.visual) and np.isclose(t[c],r.start)
 get=lambda k:br.interpolate_column(pose,k)
 raw=np.stack([.62*br.robust_z(sgn*(get('right_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2)),.25*br.robust_z(get('right_heel_y')-get('right_hip_y')),.13*br.robust_z(get('right_foot_index_y')-get('right_hip_y'))],axis=1)
 sm=savgol_filter(raw,9,2,axis=0);assert np.allclose(sm.sum(axis=1),original)
 offset=np.arange(-3,5)
 ax[0].plot(offset,raw.sum(axis=1)[v+offset],'o--',color='#a9a9a9',label='평활 전 총점')
 ax[0].plot(offset,original[v+offset],'o-',color='#276b90',label='후보 총점')
 ax[0].scatter(c-v,original[c],s=90,facecolor='none',edgecolor='#b23b21',linewidths=2,zorder=5,label='선택')
 ax[0].set(title=f'#{r.id} · run{r.run}',xlabel='영상 첫 접촉 기준 프레임 (0)')
 delta=sm[v+1]-sm[v]
 ax[1].bar(range(4),[*delta,delta.sum()],color=['#367a9c','#e19852','#57926f','#555065'])
 ax[1].axhline(0,color='gray',lw=.8);ax[1].set_xticks(range(4),['뒤꿈치 전방','뒤꿈치 높이¹','발끝 높이¹','합계'],rotation=18)
 for i in [v,v+1]:
    rows.append(dict(id=r.id,frame=int(pose.source_frame_index.iloc[i])+1,selected=i==c,heel_x=sm[i,0],heel_y=sm[i,1],toe_y=sm[i,2],total=original[i],raw=raw[i].sum(),candidate=t[c],visual=t[v]))
 print(r.id,'raw change',raw[v+1]-raw[v],'smooth',delta)
axs[0,0].set_ylabel('후보 점수');axs[1,0].set_ylabel('다음 프레임 − 첫 접촉')
axs[0,0].legend(fontsize=8);fig.suptitle('첫 접촉과 다음 프레임의 후보 점수 · ¹ 엉덩이 기준 아래 방향이 양수')
fig.savefig(out/'s05_candidate_components.png',dpi=155)
a=pd.DataFrame(rows);a.to_csv(out/'s05_components_prescore.csv',index=False)
print(a.round(4).to_string(index=False))
ref=pd.read_csv(out/'s05_ridge_scored.csv',usecols=['id','force'])
a=a.merge(ref,on='id',validate='many_to_one');print(((a.candidate-a.force)*1000).to_list())
