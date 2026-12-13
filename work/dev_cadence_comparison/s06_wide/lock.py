import pandas as pd,numpy as np
# Hand-read x of forward tip on toegrid panels (same display scale within and across rows).
tracks={'A':(5,[122,92,67,48,44]),'B':(6,[118,91,60,38,33]),'C':(6,[132,105,76,49,39]),'D':(7,[121,88,61,40,30]),'E':(5,[130,105,78,48,39]),'F':(5,[122,93,65,43,38]),'G':(6,[117,91,61,42,36]),'H':(7,[118,90,64,41,35]),'I':(6,[132,101,73,49,40]),'J':(8,[123,96,65,43,34])}
rows=[]
for c,(i,x) in tracks.items():
 for j,v in enumerate(x):rows.append([c,i+j,v])
pd.DataFrame(rows,columns=['clip','local_frame','toe_x_display_px']).to_csv('toe_marks.csv',index=False)
t=pd.read_csv('key.csv').merge(pd.read_csv('contact.csv'))
for idx,r in t.iterrows():
 i,x=tracks[r['clip']];v=-np.diff(x);t.loc[idx,'slow']=r.start+i+1+np.flatnonzero(np.diff(v)<0)[0]
t.sole+=t.start
t.to_csv('locked.csv',index=False)
