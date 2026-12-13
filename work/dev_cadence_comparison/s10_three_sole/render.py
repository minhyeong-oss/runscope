from raw import *
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt,font_manager
mpl.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
mpl.rcParams['axes.unicode_minus']=False
p=pd.read_csv(d/'gaps.csv');edge=pd.read_csv(d/'edge.csv');out=pd.read_csv(d/'locked.csv')
m,b=pd.read_csv(d.parent/'s10_belt_visual/locked_line.csv').iloc[0]
fig,axs=plt.subplots(3,1,figsize=(9,8),layout='constrained')
sheet=Image.new('RGB',(4*285,3*175),'white')
for i,(c,a) in enumerate(p.groupby('clip')):
 ax=axs[i];target=int(out.query('clip==@c and region=="whole"').candidate.iloc[0])
 ax.axhspan(-4,5,color='#ecf4ea');ax.axhline(5,ls=':',color='gray')
 for k,l,col,mk in [('toe','앞코 구역','#266eba','o'),('mid','중족부 구역','#9f4eae','^'),('rear_edge','뒤축 구역 윤곽','#d47b26','v'),('heel','기존 뒤축점','#bc3737','s'),('whole','밑창 전체 최솟값','#222222','x')]:
  ax.plot(a.frame,a[k],label=l,color=col,marker=mk,ls='--' if k=='whole' else '-',lw=1.3,ms=4)
 ax.axvline(target,color='gray',ls=':');ax.set(xticks=a.frame,ylabel='간격 (px)',title=f'F{c}  |  전체 후보 F{target}')
 if i==0:fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncol=5)
 for j,n in enumerate(range(target-1,target+3)):
  r=t[t.frame==n].iloc[0];im=frame(n);ov=im.copy();x=int(r.x)
  cv2.line(ov,(x-210,round(m*(x-210)+b)),(x+70,round(m*(x+70)+b)),(60,175,70),1)
  coords=edge.query('frame==@n')[['x','y']].to_numpy().round().astype('int32')
  for line,color in zip(np.array_split(coords,3),[(245,155,30),(170,60,175),(40,145,240)]):cv2.polylines(ov,[line],False,color,2)
  cv2.circle(ov,(x,int(r.y)),4,(40,40,245),1)
  sheet.paste(Image.fromarray(im[772:850,x-210:x+70,::-1]),(j*285,i*175+17))
  sheet.paste(Image.fromarray(ov[772:850,x-210:x+70,::-1]),(j*285,i*175+96))
  ImageDraw.Draw(sheet).text((j*285+3,i*175+2),f'F{n}'+('   |   candidate' if n==target else ''),fill='black')
sheet.save(d/'overlay.png');fig.supxlabel('원본 프레임');fig.savefig(d/'gaps.png',dpi=155)
# Only after saving candidates and figures: compare to previously saved force event times.
gt=pd.read_csv(d.parent/'s10_gap_transfer/scored.csv',usecols=['clip','px','force']).query('px==5')
s=out.merge(gt[['clip','force']],on='clip',validate='many_to_one');s['error_frames']=s.candidate-s.force;s['hit']=s.error_frames.abs()<=1;s.to_csv(d/'scores.csv',index=False)
print(s.query('region=="whole"').to_string(index=False))
