import csv,json,sys
from pathlib import Path
import cv2,joblib,numpy as np,pandas as pd,torch
out=Path(__file__).resolve().parent
study=out.parent
exp=next(p/'experiments' for p in out.parents if (p/'experiments/hybrid_v1').exists())
sys.path[:0]=[str(exp/'four_phase_dual_window_v1'),str(exp/'temporal_tcn_v1/src')]
from contact_fusion import hybrid, apply
from prepare_sequences import trial_features
torch.set_num_threads(2)
hconf=json.loads((exp/'hybrid_v1/artifacts/hybrid_v1.json').read_text())
for component in ['boundary_component','tcn_component']:
    item=hconf[component]
    assert hybrid.sha256(Path(item['path']))==item['sha256']
br=joblib.load(hconf['boundary_component']['path'])
ck=torch.load(hconf['tcn_component']['path'],map_location='cpu',weights_only=False)
tcn=hybrid.tcn.RunScopeTCN(26);tcn.load_state_dict(ck['model_state_dict']);tcn.eval()
contact=joblib.load(exp/'four_phase_dual_window_v1/fusion_contact.joblib')
speed=float(pd.read_csv(exp/'boundary_regression_v1/artifacts/development_matched_strides.csv',usecols=['speed_m_s']).speed_m_s.median())
allrows=[];stats=[];cards=[]
names=['미검출','착지','제동','추진','회복']
for c in json.loads((study/'assisted_30s/manifest.js').read_text()[14:-1]):
    cid=c['id']; ts=np.array(c['pts'])*c['num']/c['den']; frames=np.arange(c['first'],c['last']+1);clock=ts[frames-1]
    cache=np.load(study/'training_pose_30hz_v1'/(cid+'.npz'));t,p=cache['t'],cache['pose']
    table=pd.DataFrame({'fps':np.full(len(t),1/np.median(np.diff(t)))})
    for j,name in {0:'nose',11:'left_shoulder',12:'right_shoulder',23:'left_hip',24:'right_hip',25:'left_knee',26:'right_knee',27:'left_ankle',28:'right_ankle',29:'left_heel',30:'right_heel',31:'left_foot_index',32:'right_foot_index'}.items():
        for k,key in enumerate(['x','y','visibility']):table[name+'_'+key]=p[:,j,k]
    stages={}
    for side in ['left','right']:
        peaks,_,direction=hybrid.br.detect_contacts(table,side);signals,_=trial_features(table,side)
        def sample(grid):
            return np.column_stack([np.interp(grid,t,s) for s in signals.values()])[None,:,:].astype('float32')
        strides=[]
        for a,b in zip(peaks,peaks[1:]):
            start=t[a];duration=t[b]-start
            grid=np.linspace(-.12,duration,64)
            full=sample(start+grid);local=sample(start+np.linspace(-.19,.29,64))
            feats=pd.DataFrame([hybrid.br.sample_features(table,int(a),int(b),side,direction,speed)])
            feats['detected_stride_duration_s']=duration
            bounds=br['model'].predict(feats[br['feature_names']].to_numpy())
            bp=hybrid.boundary_probabilities(feats,bounds,64)
            with torch.inference_mode(): logits=tcn((torch.from_numpy(full)-ck['normalization_mean'])/ck['normalization_std']).numpy()
            base=hybrid.decoded_hybrid(hybrid.softmax(logits),bp,np.array(hconf['classwise_tcn_weights']))
            phases=apply(contact,base,grid[None,:],local)[0]
            changes=np.where(phases[1:]!=phases[:-1])[0];assert list(phases[changes+1])==[1,2,3,4]
            strides.append(start+(grid[changes]+grid[changes+1])/2)
        codes=np.zeros(len(clock),int);count=0
        for n,(events,nxt) in enumerate(zip(strides,strides[1:])):
            edges=np.r_[events,nxt[0]]
            if np.any(np.diff(edges)<=0):continue
            for k in range(4):codes[(clock>=edges[k])&(clock<edges[k+1])]=k+1
            if edges[0]<clock[0] or edges[-1]>clock[-1]:continue
            tiles=[]
            for k in range(4):
                idx=np.where((clock>=edges[k])&(clock<edges[k+1]))[0]
                if not len(idx):break
                ix=idx[len(idx)//2];f=frames[ix]
                im=cv2.imread(str(study/'four_event_reader/frames'/cid/f'{f:05}.jpg'))
                assert im is not None
                h,w=im.shape[:2];points=np.array([[np.interp(clock[ix],t,p[:,j,col]) for col in range(3)] for j in range(33)])
                ids=[11,23,25,27,29,31] if side=='left' else [12,24,26,28,30,32]
                for a,b in list(zip(ids,ids[1:]))+[(ids[3],ids[5])]:
                    pt=points[[a,b]]
                    if np.isfinite(pt).all() and pt[:,2].min()>=.5:
                        u,v=np.rint(pt[:,:2]*[w,h]).astype(int)
                        cv2.line(im,u,v,(255,205,45),5,cv2.LINE_AA);cv2.circle(im,v,6,(255,255,255),-1)
                tile=cv2.resize(im,(270,480));cv2.rectangle(tile,(0,0),(270,34),(33,40,36),-1)
                cv2.putText(tile,f'{["Landing","Braking","Propulsion","Recovery"][k]}   F{f}',(8,23),0,.6,(255,255,255),1,cv2.LINE_AA);tiles.append(tile)
            if len(tiles)==4:
                file=f'{cid}_{side}_{n:02}.jpg';assert cv2.imwrite(str(out/file),np.hstack(tiles))
                cards.append((cid,side,file));count+=1
        stages[side]=codes;stats.append((cid,side,count,int(np.sum(codes>0)),len(codes)))
    for i,f in enumerate(frames):allrows.append((cid,int(f),round(float(clock[i]-ts[0]),6),names[stages['left'][i]],names[stages['right'][i]]))
with (out/'per_frame.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.writer(f);w.writerow(['clip','frame_1based','clip_time_s','left_stage','right_stage']);w.writerows(allrows)
html=['<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>RunScope · 4단계 분석</title><style>body{max-width:1100px;margin:32px auto;padding:0 16px;font:16px/1.6 system-ui;color:#182c26;background:#f8faf8}img{width:100%;height:auto}details{margin:10px 0}summary{cursor:pointer}a{color:#175a4c}</style><h1>러닝 4단계 분석</h1><p>왼쪽부터 착지 · 제동 · 추진 · 회복. F는 클립 원본 프레임 번호이며 하늘색 선은 해당 발 쪽의 추정 관절선입니다. 가시성이 낮은 선은 생략했습니다.</p><p><a href="per_frame.csv">전체 프레임별 좌우 예측 CSV</a></p>']
for cid,side,n,covered,total in stats:
    html.append(f'<h2>{cid} · { {"left":"왼발","right":"오른발"}[side]}</h2><p>완전한 보폭 {n}개 · 단계 표시 {covered}/{total}프레임</p>')
    for i,(_,_,file) in enumerate(c for c in cards if c[:2]==(cid,side)):
        html.append(f'<details {"open" if i==0 else ""}><summary>보폭 {i+1}</summary><img loading="lazy" src="{file}" alt="한 보폭의 착지, 제동, 추진, 회복"></details>')
(out/'index.html').write_text(''.join(html)+'</html>')
print('speed',speed,'frames',len(allrows),'cards',len(cards),stats)
