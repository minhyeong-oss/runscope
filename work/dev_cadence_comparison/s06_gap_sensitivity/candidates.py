from pathlib import Path
import numpy as np
import pandas as pd
d=Path(__file__).resolve().parent
source=d.parent/'s06_sole_track'
t=pd.read_csv(source/'trajectory.csv')
rows=[]
for clip,g in t.groupby('clip'):
    g=g.sort_values('frame')
    for threshold in [3,4,5]:
        near=g.accepted & g.gap.le(threshold)
        first=g.loc[near & near.shift(-1,fill_value=False) & g.frame.diff(-1).eq(-1),'frame'].min()
        rows.append((clip,threshold,first))
c=pd.DataFrame(rows,columns=['clip','px','candidate'])
baseline=pd.read_csv(source/'locked.csv').set_index('clip').sort_index()
assert len(baseline)==10 and np.allclose(c.query('px==3').set_index('clip').candidate,baseline.new,equal_nan=True)
c.to_csv(d/'locked_candidates.csv',index=False)
print(c.pivot(index='clip',columns='px',values='candidate'))
