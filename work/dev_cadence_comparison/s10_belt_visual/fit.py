from calibration import *
from scipy.stats import theilslopes
# Image-only clicks on the apparent exterior sole / belt interface; forefoot for rolling late stance.
points=[(375,898,847),(377,879,846),(379,981,847),
(437,875,848),(439,846,847),(441,937,848),
(520,846,845),(522,808,842),(524,894,845),
(583,826,846),(585,798,843),(587,887,846),
(666,887,850),(668,855,849),(670,941,850)]
t=pd.DataFrame(points,columns=['frame','x','y']);t['stride']=np.repeat(starts,3)
def fit(g):
 m=theilslopes(g.y,g.x).slope
 return m,np.median(g.y-m*g.x)
m,b=fit(t);print(m,b,'median abs residual',np.median(abs(t.y-(m*t.x+b))))
t.to_csv(d/'visual_marks.csv',index=False);pd.DataFrame([[m,b]],columns=['slope','intercept']).to_csv(d/'locked_line.csv',index=False)
print('leave one out', [round(fit(t[t.stride!=s])[0],4) for s in starts])
s=Image.new('RGB',(650,5*85),'white')
for i,r in enumerate(t[t.frame.isin([377,439,522,585,668])].itertuples()):
 im=frame(r.frame);cv2.circle(im,(r.x,r.y),5,(0,233,255),1);crop=Image.fromarray(im[801:865,630:1250,::-1]);s.paste(crop,(5,i*85+18));ImageDraw.Draw(s).text((5,i*85),f'F{r.frame}   x={r.x}, y={r.y}',fill='black')
s.save(d/'calibration_points.png')
