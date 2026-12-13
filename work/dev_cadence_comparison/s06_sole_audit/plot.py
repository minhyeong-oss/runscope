exec(open('overlay.py').read().split('summary=')[0])
from matplotlib import pyplot as plt,font_manager
plt.rcParams['font.family']=font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name()
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(2,2,figsize=(11,7.5),layout='constrained')
calls=pd.read_csv(old/'auto_locked.csv').set_index('clip')
for ax,(c,base) in zip(axes.flat,[('G',367),('C',562),('D',487),('E',636)]):
 t=g[g['clip']==c];ax.axhspan(-10,3,color='#e7f4ef');ax.axhline(3,color='#76927e',ls=':');ax.axhline(0,color='grey',lw=.6)
 ax.plot(t.frame,t.gap,'o-',color='#33495f')
 for r in t.itertuples():
  if np.isfinite(r.gap):ax.annotate(f'{r.gap:.1f}',(r.frame,r.gap),xytext=(0,7 if r.local%2 else -13),textcoords='offset points',ha='center',fontsize=8)
  else:ax.text(r.frame,18,'윤곽 없음',ha='center',fontsize=8)
 ax.axvline(locked.loc[c,'sole'],color='#008579',ls='--',lw=2)
 auto=calls.loc[c,'auto']
 if pd.notna(auto):ax.axvline(auto,color='#c16d2c',ls=':',lw=2)
 ax.set(xticks=t.frame,ylim=(-14,max(t.gap)+20),title=f'기존 후보 F{base}  |  '+('자동 미검출' if pd.isna(auto) else f'자동 F{int(auto)}'),ylabel='간격 (px)',xlabel='영상 프레임')
fig.suptitle('밑창–벨트 추정 간격   |   초록 파선: 직접 판독   ·   주황 점선: 자동 접촉')
fig.savefig(here/'gap_plot.png',dpi=155)
