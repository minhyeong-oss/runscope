from pathlib import Path
import sys
import cv2
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
from scipy.optimize import linear_sum_assignment
out=Path(__file__).resolve().parent
root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
subjects=['Subj'+x for x in ['05','06','07','08','09','10','12']]
models=['base','continuous','recheck']
sides=['left','right']
pred=[];logs=[];assignments=[]
for sub in subjects:
 for run in [63,81,99]:
    p=pd.read_csv(br.POSE_ROOT/f'{sub}_run{run}_side_10s_to_22s_mediapipe.csv')
    cap=cv2.VideoCapture(str(root/f'data/twente_rgb/side_running/Videos_anonymized/{sub}/run_{run}_side_anonymized.avi'))
    wh=np.array([cap.get(3),cap.get(4)])
    raw=np.stack([p[[f'{s}_{j}_{a}' for j in ['ankle','heel','foot_index','knee'] for a in 'xy']].to_numpy().reshape(len(p),4,2)*wh for s in sides],axis=1)
    valid=np.isfinite(raw).all(axis=(1,2,3))
    pts=pd.DataFrame(raw.reshape(len(p),-1)).interpolate(limit_direction='both').to_numpy().reshape(raw.shape)
    feet=pts[:,:,:3];center=feet[:,:,1:].mean(axis=2)
    dist=np.linalg.norm(center[:,0]-center[:,1],axis=1)
    crossings=find_peaks(-dist,distance=6)[0];opens=find_peaks(dist,distance=6)[0]
    opens=[x for x in opens if x>=1 and x+1<len(p) and valid[x-1:x+2].all()]
    assert len(opens)
    anchor=opens[0]; toggles=np.zeros(len(p),bool)
    for c in crossings:
        if c<5 or c+5>=len(p):continue
        l,r=c-2,c+2
        va=(feet[l]-feet[l-2])/2;vb=(feet[r+2]-feet[r])/2
        def cost(b,v):
            move=b-feet[l]
            return sum(np.linalg.norm(move-4*velocity,axis=-1).sum() for velocity in (va,v))
        toggles[c+1]=cost(feet[r,::-1],vb[::-1])<cost(feet[r],vb)
    cont=np.cumsum(toggles)%2
    cont^=cont[anchor].item()
    # Color descriptors of shoe and lower shin; comparison against the initial separated feet.
    desc={};needed=set(int(z) for x in opens for z in [x-1,x,x+1])
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(p.source_frame_index.iloc[0]))
    for i in range(len(p)):
        ok,img=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==p.source_frame_index.iloc[i]+1
        if i not in needed:continue
        features=[]
        for ankle,heel,toe,knee in pts[i]:
            parts=[]
            for start,end in [(heel,toe),(ankle,.65*ankle+.35*knee)]:
                loc=(start+end)/2
                radius=max(2,int(np.linalg.norm(end-start)*.20))
                x,y=np.rint(loc).astype(int)
                x=int(np.clip(x,radius,img.shape[1]-radius-1));y=int(np.clip(y,radius,img.shape[0]-radius-1))
                patch=cv2.cvtColor(img[y-radius:y+radius+1,x-radius:x+radius+1],cv2.COLOR_BGR2LAB)
                hist=[np.histogram(ch,bins=12,range=(0,256))[0] for ch in cv2.split(patch)]
                parts.append(np.sqrt(np.array(hist)/patch[:,:,0].size))
            features.append(parts)
        desc[i]=np.array(features)
    cap.release()
    def look(i):return np.mean([desc[j] for j in [i-1,i,i+1]],axis=0)
    template=look(anchor); correction=0; re=cont.copy()
    for i in range(anchor,len(p)):
        if i in opens:
            v=look(i)
            a,b=[np.linalg.norm(template-q) for q in (v,v[::-1])]
            if a!=b:correction=int(b<a)^int(cont[i])
        re[i]=cont[i]^correction
    assignments.append(pd.DataFrame(dict(subject=sub,run=run,frame=p.source_frame_index+1,continuous=cont,recheck=re)))
    logs.append((sub,run,int(p.source_frame_index.iloc[anchor]+1),len(opens),sum(cont!=re)))
    for name,mask in zip(models,[np.zeros(len(p),bool),cont.astype(bool),re.astype(bool)]):
        q=p.copy()
        for j in ['knee','ankle','heel','foot_index']:
            for a in ['x','y','z','visibility']:
                cols=[f'{s}_{j}_{a}' for s in sides]
                q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
        for s in sides:
            peaks=br.detect_contacts(q,s)[0];period=np.diff(peaks)/33
            for i in peaks[:-1][(.45<=period)&(period<=1.20)]:
                pred.append([sub,run,s,name,i,p.source_time_s.iloc[i]])
p=pd.DataFrame(pred,columns=['subject','run','side','model','window_index_0based','time'])
p.to_csv(out/'dev_bilateral_recheck_prescore.csv',index=False)
pd.DataFrame(logs,columns=['subject','run','anchor_frame','separated_windows','frames_different']).to_csv(out/'dev_bilateral_recheck_log.csv',index=False)
pd.concat(assignments).to_csv(out/"dev_bilateral_assignments.csv",index=False)
# Final scoring with the existing development reference and exclusion list.
audit=root/'work/landing_blind_study_v2/private/twente_development_tolerance_v1'
gt=pd.read_csv(audit/'private_development_contacts.csv')
ex=pd.read_csv(audit/'private_excluded_frames.csv')
keys=['subject','run','window_index_0based']
p=p.merge(ex[keys].drop_duplicates().assign(ignore=True),on=keys,how='left')
p=p[p.ignore.isna()]
rows=[]
for (sub,run,side),g in gt.groupby(['subject','run','side']):
    hits={};miss={};counts={}
    for name in models:
        times=p.query('subject==@sub and run==@run and side==@side and model==@name').time.to_numpy()
        counts[name]=len(times)
        err=abs(times[:,None]-g.video_clock_s.to_numpy()[None,:])
        for limit in [1/33,.140]:
            ok=err<=limit+1e-9
            i,j=linear_sum_assignment(np.where(ok,err,10000))
            matched=set(j[ok[i,j]])
            if limit==1/33:hits[name]=matched
            else:miss[name]=len(g)-len(matched)
    for name in models:
        rows.append([sub,run,side,name,len(g),counts[name],len(hits[name]),len(hits[name]-hits['base']),len(hits['base']-hits[name]),miss[name],len(hits[name]-hits['continuous']),len(hits['continuous']-hits[name])])
a=pd.DataFrame(rows,columns='subject run side model gt pred hit gain loss missing gain_vs_cont loss_vs_cont'.split())
metrics=list(a.columns[4:])
def agg(keys):
    b=a.groupby(keys)[metrics].sum()
    b['f1']=2*b.hit/(b['gt']+b.pred)
    return b
b=agg(['subject','side','model'])
ref=pd.read_csv(audit/'a_by_subject_and_foot.csv').query('frames==1').set_index(['subject','side'])
base=b.xs('base',level='model');assert base.hit.equals(ref.tp.reindex(base.index)) and base.pred.equals(ref.pred.reindex(base.index))
b.to_csv(out/'dev_bilateral_recheck_byfoot.csv')
print(agg(['model']).to_string());print(agg(['side','model']).to_string())
print(b.xs('recheck',level='model')[['gain','loss','missing']])
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(2,4,figsize=(16,7.5),sharey='row',layout='constrained')
for row,side in enumerate(sides):
 for col,(m,title) in enumerate(zip(['hit','gain','loss','missing'],['±1프레임 적중','기존 대비 새로 맞힘','기존 대비 새로 놓침','±140 ms 후보 누락'])):
    ax=axs[row,col]
    for j,(model,color,label) in enumerate(zip(models,['#84818c','#d17535','#147675'],['기존','연속 보정','재확인 보정'])):
        z=b.xs((side,model),level=('side','model')).reindex(subjects)
        ax.barh(np.arange(7)+(j-1)*.25,z[m],.24,label=label,color=color)
    ax.set(yticks=np.arange(7),yticklabels=[sub[-2:]+'번' for sub in subjects],xlabel='접지 수',title=('왼발' if row==0 else '오른발')+' · '+title)
 axs[row,0].invert_yaxis()
fig.legend(*axs[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=3)
fig.savefig(out/'dev_bilateral_recheck.png',dpi=155)
