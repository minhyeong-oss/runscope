from calibration import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
src=d.parent/'s10_gap_transfer';traj=pd.read_csv(src/'trajectory.csv');old=pd.read_csv(src/'gap.csv');saved=pd.read_csv(src/'locked.csv').query('px==5').set_index('clip')
m,b=pd.read_csv(d/'locked_line.csv').iloc[0]
fig,axes=plt.subplots(3,1,figsize=(9,8.5),layout='constrained');sheet=Image.new('RGB',(4*290,3*108),'white');rows=[]
for i,c in enumerate([475,641,684]):
 t=traj[traj['clip']==c].copy();a=old[old['clip']==c].dropna(subset=['x','belt']);om,ob=np.polyfit(a.x,a.belt,1)
 assert np.allclose(t.gap,om*t.x+ob-t.y);t['newgap']=m*t.x+b-t.y
 ax=axes[i];ax.axhspan(-3,5,color='#ddf1e5')
 for key,color,label in [('gap','#3478b2','기존'),('newgap','#c25822','영상 독립 판독')]:
  p=t[key].where(t.accepted);hit=p.le(5);valid=hit & hit.shift(-1,fill_value=False)&t.frame.diff(-1).eq(-1);f=t.loc[valid,'frame'].min()
  if key=='gap':assert f==saved.loc[c,'candidate']
  ax.plot(t.frame,p,'o-',c=color,label=label);ax.axvline(f,ls=':',c=color) if pd.notna(f) else None
  rows.append([c,key,f]);print(c,key,f,p.round(2).tolist())
 ax.axhline(5,ls='--',lw=.8,color='grey');ax.set(xticks=t.frame,title=f'F{c}',ylabel='간격 (px)');ax.legend(ncol=2)
 print('line',om,om*900+ob,m*900+b,'at old candidate delta',((m-om)*t.loc[t.frame==saved.loc[c,'candidate'],'x']+b-ob).item())
 for j,r in enumerate(t.iloc[[0,2,4,6]].itertuples()):
  im=frame(r.frame);l=r.x-190;h=r.x+100
  for slope,ic,col in [(om,ob,(250,166,0)),(m,b,(20,120,255))]:cv2.line(im,(l,round(slope*l+ic)),(h,round(slope*h+ic)),col,2)
  cv2.circle(im,(r.x,r.y),4,(0,255,255),1)
  tile=Image.fromarray(im[773:861,l:h,::-1]);sheet.paste(tile,(j*290,i*108+19));ImageDraw.Draw(sheet).text((j*290+4,i*108),f'F{r.frame}  old {r.gap:.1f} / new {r.newgap:.1f} px',fill='black')
pd.DataFrame(rows,columns=['clip','line','candidate']).to_csv(d/'locked_candidates.csv',index=False)
fig.supxlabel('원본 프레임 · 세로 점선은 5 px 이하 2프레임 연속의 첫 프레임');fig.savefig(d/'gaps.png',dpi=150);sheet.save(d/'overlay.png')
