import zipfile, tempfile, io, re,json
from pathlib import Path
import numpy as np, av, ezc3d, cv2
from PIL import Image, ImageDraw
out=Path(__file__).resolve().parent
tmp=Path('/tmp/rigsessions');tmp.mkdir(exist_ok=True)
train=json.load(open('experiments/riglet_overground_landing_v1/config/protocol.json'))['train_subjects']
z=zipfile.ZipFile('data/riglet_2024/Data_Run_Walk.zip')
def extract(sub,session,extra_trial=None):
 prefix=f'Data_Run_Walk/{sub}/Session{session}/Overground_Run/Run_Comfortable/'
 records=[]
 for path in sorted([x for x in z.namelist() if x.startswith(prefix+'Post_Process/') and x.endswith('.c3d')],key=lambda x:int(re.search(r'(\d+)\.c3d',x)[1])):
  trial=int(re.search(r'(\d+)\.c3d',path)[1])
  with tempfile.NamedTemporaryFile(suffix='.c3d') as f:
   f.write(z.read(path));f.flush();c=ezc3d.c3d(f.name)
  p=c['parameters'];h=c['header']['points']; hz=p['ANALOG']['RATE']['value'][0]
  if 'Force.Fz1' not in p['ANALOG']['LABELS']['value']: continue
  ys=-c['data']['analogs'][0,p['ANALOG']['LABELS']['value'].index('Force.Fz1')]
  edges=np.where((ys[1:]>20)&(ys[:-1]<=20))[0]+1
  good=[k for k in edges if k+80<len(ys) and ys[k:k+80].mean()>100]
  if not good:continue
  k=good[0]; t=h['first_frame']/h['frame_rate']+k/hz
  ix=round(k/hz*h['frame_rate']); pts=c['data']['points']; labels=p['POINT']['LABELS']['value']; foot=[]
  corners=p['FORCE_PLATFORM']['CORNERS']['value'][:,:,0]
  for side in ['L','R']:
   heel=pts[:3,labels.index(side+'HEE'),ix];toe=pts[:3,labels.index(side+'TOE'),ix]
   foot.append(min(heel[2],toe[2]) if np.isfinite(heel).all() and np.isfinite(toe).all() and all(heel!=0) and all(toe!=0) and any(np.all((a[:2]>=corners[:2].min(axis=1)-15)&(a[:2]<=corners[:2].max(axis=1)+15)) for a in [heel,toe]) else np.inf)
  if min(foot)>100 or max(foot)<min(foot)+50:continue
  records.append(dict(trial=trial,side=['L','R'][np.argmin(foot)],force=round(t,5)))
 with av.open(io.BytesIO(z.read(prefix+'Video/Run_Comfortable.avi'))) as v:
  st=v.streams.video[0];fps=float(st.average_rate); assert fps==50
  # Choose earliest two and latest two eligible trials without inspecting their visual residuals.
  chosen=records[:2]+records[max(2,len(records)-2):]
  if extra_trial is not None:chosen=[row for row in records if row["trial"]==extra_trial]
  wanted=set(i for row in chosen for i in range(round(row['force']*fps)-85,round(row['force']*fps)+86))
  frames={}; sample=[]
  for i,f in enumerate(v.decode(video=0)):
   if i in wanted:
    a=f.to_ndarray(format='bgr24');frames[i]=a
    if i%5==0 and a.mean()>20: sample.append(a)
  if not sample:return dict(sub=sub,session=session,eligible=records,chosen=[])
  bg=np.median(np.array(sample[::max(1,len(sample)//24)]),axis=0).astype('uint8')
  id=f'{sub}_{session}';cv2.imwrite(str(tmp/(id+'.jpg')),bg)
  for row in chosen:
   mid=round(row['force']*fps)
   path=tmp/(id+'_'+str(row['trial'])+'.npz')
   ix=[j for j in range(mid-85,mid+86) if j in frames]
   # jpeg frames, exact indices retained
   np.savez(path,**{str(j):cv2.imencode('.jpg',frames[j],[cv2.IMWRITE_JPEG_QUALITY,91])[1] for j in ix})
 return dict(sub=sub,session=session,eligible=records,chosen=chosen)
if __name__=='__main__':
 rows=json.loads((out/'inventory.json').read_text()) if (out/'inventory.json').exists() else []
 completed={(r['sub'],r['session']) for r in rows}
 for s in train:
  for n in [1,2]:
   if (s,n) in completed:continue
   rows.append(extract(s,n));print(s,n,len(rows[-1]['eligible']),flush=True)
   (out/'inventory.json').write_text(json.dumps(rows,indent=2))
