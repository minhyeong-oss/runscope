from pathlib import Path
import numpy as np,pandas as pd
from scipy.signal import savgol_coeffs,savgol_filter
from PIL import Image,ImageDraw
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
root=Path(__file__).resolve().parent
out=root/'s10_off_peak_shift';out.mkdir(exist_ok=True)
df=pd.read_csv(root/'s10_four_frame_off/signals.csv').query("side=='right'").set_index('frame')
ref=df.query("mode=='vote'");off=df.query("mode=='off_fixed'")
cols=['forward','heel_y','toe_y']
cal=ref[cols]
raw=(off[cols]-cal.median())/(cal.quantile(.75)-cal.quantile(.25))*[.62,.25,.13]
sm=pd.DataFrame(savgol_filter(raw.values,9,2,axis=0),index=raw.index,columns=cols)
for table,truth in [(raw,'total'),(sm,'smooth')]:
    table['total']=table.sum(axis=1);assert np.allclose(table.total,off[truth])
weights=savgol_coeffs(9,2)
# Difference of two adjacent centered filter outputs using nine adjacent raw-frame increments.
inc=raw.diff().loc[349:357].mul(weights,axis=0)
assert np.allclose(inc.sum(),sm.loc[353]-sm.loc[352])
for name,table in [('raw',raw),('sm',sm),('increments',inc)]:
    table.loc[347:358].to_csv(out/(name+'.csv'));print(name,table.loc[349:357].round(4).to_string())
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
fig,axs=plt.subplots(3,1,figsize=(9,8),layout='constrained')
for ax,t,title in zip(axs,[raw,sm,inc],['평활 전 가중 점수','9프레임 평활 후','F353과 F352의 평활 점수 차이에 기여한 프레임 간 변화']):
    for j,(col,label,c) in enumerate(zip(cols+['total'],['뒤꿈치 전방','뒤꿈치 수직','발끝 수직','총점'],['#007b81','#b45323','#8064ae','#222'])):
        y=t[col].loc[347:358]
        if ax is axs[2]:
            if j<3:ax.bar(y.index+(j-1)*.23,y,width=.23,color=c)
            else:ax.scatter(y.index,y,color=c,s=16)
        else:ax.plot(y.index,y,'.-',color=c,label=label)
    ax.axhline(0,lw=.6,color='gray');ax.set_title(title)
axs[0].legend(ncol=4);axs[-1].set_xlabel('프레임 번호 (아래 그래프는 직전 프레임에서 해당 프레임까지의 변화)')
fig.savefig(out/'curves.png',dpi=155)
gif=Image.open(root/'s10_right_gate/tracking.gif')
frames=[]
for n in range(347,359):
    gif.seek(n-338);src=gif.convert('RGB')
    tile=Image.new('RGB',(540,291),'#172a35');d=ImageDraw.Draw(tile)
    d.text((5,4),f'F{n}    Original / evaluated pose    R cyan, L orange',fill='white')
    for j,k in enumerate([0,1 if 350<=n<=353 else 2]):
        tile.paste(src.crop((270*k,42,270*k+270,260)),(270*j,28))
    d.text((5,252),'forward   heel Y   toe Y   |   sum',fill='white');d.text((5,269),'   '.join(f'{v:+.3f}' for v in raw.loc[n]),fill='white');frames.append(tile)
frames[0].save(out/'motion.gif',save_all=True,append_images=frames[1:],duration=450,loop=0)
gt=pd.read_csv(root/'multi_open_event_scores.csv').query("subject=='Subj10' and run==99 and side=='right'").video_clock_s.to_numpy()
ts=(np.arange(351,354)-1)/33;ref=gt[np.argmin(abs(gt-ts[0]))];print('ms',(1000*(ts-ref)).round(2))
