from pathlib import Path
import sys
import numpy as np,pandas as pd,cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.signal import savgol_filter
from PIL import Image,ImageDraw
out=Path(__file__).resolve().parent;root=out.parents[1]
sys.path.insert(0,str(root/'experiments/boundary_regression_v1/src'))
import train_boundary_regression as br
sub='Subj08';run=99
p=pd.read_csv(br.POSE_ROOT/'Subj08_run99_side_10s_to_22s_mediapipe.csv')
f=p.source_frame_index.to_numpy()+1
cont=pd.read_csv(out/'dev_bilateral_assignments.csv').query("subject=='Subj08' and run==99").continuous.to_numpy(bool)
v=pd.read_csv(out/'multi_open_votes.csv').query("subject=='Subj08' and run==99")
at=np.searchsorted(v.frame,f,'right')-1;k=at.clip(min=0)
gap=(v.swap-v.keep).to_numpy()[k]
mask=(at>=0)&(abs(gap)>=17)&((gap>0)^cont[np.searchsorted(f,v.frame)][k]^cont)
q=p.copy()
for j in ['knee','ankle','heel','foot_index']:
 for a in ['x','y','z','visibility']:
    cols=[f'{s}_{j}_{a}' for s in ['left','right']]
    q.loc[mask,cols]=p.loc[mask,cols[::-1]].to_numpy()
def components(p):
    peaks,score,d=br.detect_contacts(p,'right')
    get=lambda k:br.interpolate_column(p,k)
    raws=[d*(get('right_heel_x')-(get('left_hip_x')+get('right_hip_x'))/2),get('right_heel_y')-get('right_hip_y'),get('right_foot_index_y')-get('right_hip_y')]
    z=np.array([br.robust_z(a)*w for a,w in zip(raws,[.62,.25,.13])])
    parts=savgol_filter(z,9,2)
    assert np.allclose(score,parts.sum(axis=0))
    return peaks,np.vstack([parts,score]),np.array(raws)
pk0,b,r0=components(p);pk1,c,r1=components(q)
pairs=[(383,386),(426,429),(556,557),(621,623),(644,645)]
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axes=plt.subplots(5,2,figsize=(11,13),layout='constrained')
cap=cv2.VideoCapture(str(root/'data/twente_rgb/side_running/Videos_anonymized/Subj08/run_99_side_anonymized.avi'))
wh=np.array([cap.get(3),cap.get(4)])
offs=np.arange(-5,9)
sheets=[Image.new('RGB',(1050,600),'#192636') for _ in offs]
rows=[];curves=[]
for row,(old,new) in enumerate(pairs):
    i,j=np.searchsorted(f,[old,new]);assert i in pk0 and j in pk1
    ids=i+offs
    for col,(ax,scores,name) in enumerate(zip(axes[row],[b,c],['기존','17표 보정'])):
        for y,label,color in zip(scores,['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','총점'],['#00768a','#ba581c','#7767af','#242424']):
            ax.plot(f[ids],y[ids],'.-',color=color,label=label,lw=2 if label=='총점' else 1)
        ax.set_title(f'{name} · F{old} → F{new}');ax.axvline(old,ls=':',color='#777');ax.axvline(new,ls='--',color='#ac5535')
        ax.scatter(f[j if col else i],scores[-1,j if col else i],s=48,facecolors='none',edgecolors='black',zorder=3)
        if col:
            for n in ids[mask[ids]]:ax.axvspan(f[n]-.5,f[n]+.5,color='#e8bd74',alpha=.22)
    limits=[ax.get_ylim() for ax in axes[row]]
    for ax in axes[row]:ax.set_ylim(min(z[0] for z in limits),max(z[1] for z in limits))
    before=b[:,j]-b[:,i];after=c[:,j]-c[:,i]
    print(old,new,'before',before.round(3),'after',after.round(3),'change',(after-before).round(3),'swap',f[np.arange(i-4,j+5)[mask[i-4:j+5]]])
    for term,x,y in zip(['forward','heel_y','toe_y','total'],before,after): rows.append((old,new,term,x,y,y-x))
    for n in ids: curves.append([old,int(f[n]),mask[n],*b[:,n],*c[:,n]])
    joints=['hip','knee','ankle','heel','foot_index']
    pts=np.stack([p.loc[ids,[f'{s}_{joint}_{a}' for joint in joints for a in 'xy']].to_numpy().reshape(len(ids),5,2)*wh for s in ['left','right']],axis=1)
    lo=np.maximum(0,np.nanmin(pts,axis=(0,1,2))-20).astype(int);hi=np.minimum(wh,np.nanmax(pts,axis=(0,1,2))+20).astype(int)
    cap.set(cv2.CAP_PROP_POS_FRAMES,int(f[ids[0]]-1))
    for h,n in enumerate(ids):
        ok,raw=cap.read();assert ok and round(cap.get(cv2.CAP_PROP_POS_FRAMES))==f[n]
        ims=[]
        for swapped in [False,mask[n]]:
            img=raw.copy()
            for leg,color in [(0,(20,155,230)),(1,(240,245,15))]:
                xy=pts[h,leg].copy()
                if swapped:xy[1:]=pts[h,1-leg,1:]
                for a,z in [(0,1),(1,2),(2,3),(3,4),(4,2)]:
                    seg=xy[[a,z]]
                    if np.isfinite(seg).all():cv2.line(img,*np.rint(seg).astype(int),color,2,cv2.LINE_AA)
            ims.append(img[lo[1]:hi[1],lo[0]:hi[0]])
        im=Image.fromarray(cv2.cvtColor(np.hstack(ims),cv2.COLOR_BGR2RGB));im.thumbnail((345,250))
        x=row%3*350;y=row//3*300
        sheets[h].paste(im,(x,y+40));ImageDraw.Draw(sheets[h]).text((x+4,y+4),f'F{old} -> F{new}  |  F{f[n]}\nBEFORE / AFTER   swap={int(mask[n])}',fill='white')
cap.release()
fig.legend(*axes[0,0].get_legend_handles_labels(),loc='outside upper center',ncol=4)
fig.supxlabel('영상 프레임 · 보정 후 음영은 좌우가 바뀐 입력 프레임')
fig.savefig(out/'s08r99_peak_delay.png',dpi=145)
sheets[0].save(out/'s08r99_peak_delay.gif',save_all=True,append_images=sheets[1:],duration=350,loop=0)
pd.DataFrame(rows,columns=['old','new','term','old_late_minus_early','new_late_minus_early','shift']).to_csv(out/'s08r99_peak_terms.csv',index=False)
pd.DataFrame(curves,columns=['old','frame','swap']+[k+'_'+t for k in ['before','after'] for t in ['forward','heel_y','toe_y','total']]).to_csv(out/'s08r99_peak_frames.csv',index=False)
ref=pd.read_csv(out/'vote_gap_31_cases.csv').query("subject=='Subj08' and run==99 and side=='right'")
assert set(zip(ref.old_frame,ref.new_frame))==set(pairs)
print(ref[['old_frame','new_frame','old_error','new_error']].round(2).to_string(index=False))
