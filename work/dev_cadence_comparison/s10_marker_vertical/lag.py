from pathlib import Path
import numpy as np,pandas as pd
from scipy.io import loadmat
d=Path(__file__).resolve().parent;root=d.parents[2]
offsets=pd.read_csv(root/'experiments/boundary_regression_v1/artifacts/development_matched_strides.csv',usecols=['subject','run','sync_offset_s']).query('subject=="Subj10" and run==99').sync_offset_s.unique();assert len(offsets)==1
off=offsets[0]; print('sensor = video +',off)
m=loadmat(root/'data/twente_sensor/Subj10/development_extracted/Subj10/Subj10_run_99.mat',variable_names=['Datastr'],simplify_cells=True)['Datastr']['Marker']
raw=m['MarkerData'][list(m['DataLabel']).index('RCAL'),1];mt=np.arange(len(raw))/m['FrameRate'];print('marker',m['units'],m['FrameRate'])
t=pd.read_csv(d.parent/'s10_gap_transfer/trajectory.csv')
def marker(fr,lag=0):
 return np.interp((fr-1-lag)/33+off,mt,raw)
def cor(a,b):
 return np.corrcoef(a,b)[0,1] if len(a)>=3 and np.ptp(a)>0 and np.ptp(b)>0 else np.nan
rows=[]
for c,g in t.groupby('clip'):
 f=g.frame.to_numpy();v=-g.y.to_numpy(float);ok=g.accepted.to_numpy(bool)
 for L in range(-5,6):
  z=marker(f,L);assert np.isfinite(z).all()
  vk=ok[1:]&ok[:-1]
  rows.append([c,L,int(ok.sum()),cor(v[ok],z[ok]),cor(np.diff(v)[vk],np.diff(z)[vk])])
q=pd.DataFrame(rows,columns=['clip','lag','n','height','velocity'])
q.to_csv(d/'lag_locked.csv',index=False)
for c,g in [('other14',q[~q['clip'].isin([475,641,684])]),*[(c,q[q['clip']==c]) for c in [475,641,684]]]:
 s=g.groupby('lag')[['height','velocity']].median();print(c,s.round(3).T.to_string())
print('other peaks',q[~q['clip'].isin([475,641,684])].loc[lambda x:x.groupby('clip').height.idxmax()].lag.value_counts().to_dict())
fr=np.arange(470,698,0.1);pd.DataFrame({'frame':fr,'marker':marker(fr)}).to_csv(d/'marker.csv',index=False)
