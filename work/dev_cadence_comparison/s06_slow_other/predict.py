from extract import *
# x pixels in grid*.jpg local tiles. None when the advancing toe disappears behind the other shoe.
coords={366:[108,84,65,61],391:[102,77,70,68],415:[110,80,68,63],439:[116,91,75,71],461:None,486:[149,108,83,69],512:[111,83,69,63],537:[106,79,69,64],561:[119,94,73,69],586:[107,80,62,57],608:None,635:[105,80,70,66],657:None,681:None,706:None}
def select(x,n):
 if x is None:return np.nan
 v=-np.diff(x);idx=np.flatnonzero(np.diff(v)<0)
 return n+1+idx[0] if len(idx) else np.nan
rows=[]
for j in pk[1:]:
 n=j+331;x=coords[n];px=pose.right_foot_index_x.to_numpy()[j:j+4];rows.append([n,n+1,select(x,n),select(px,n),*(x or [None]*4)])
pd.DataFrame(rows,columns=['start','fixed','toe','pose_toe','x0','x1','x2','x3']).to_csv(dest/'video_calls.csv',index=False)
