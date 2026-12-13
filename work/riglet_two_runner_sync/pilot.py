"""Run from the project root. Image reads are single-reviewer estimates (zero-based)."""
from pathlib import Path
import tempfile, zipfile, io
import numpy as np
import matplotlib.pyplot as plt
import av, ezc3d
dst=Path(__file__).resolve().parent
archive=zipfile.ZipFile('data/riglet_2024/Data_Run_Walk.zip')
reads={'RC020':[(2,738,'L'),(4,1389,'R'),(5,1742,'R'),(7,2386,'R')],
       'LF003':[(2,442,'R'),(6,1529,'R'),(12,3874,'R'),(14,4503,'L')]}
fig,axes=plt.subplots(4,4,figsize=(13,8),gridspec_kw={'width_ratios':[1,1,1,1.8]},layout='constrained')
for group,(subject,trials) in enumerate(reads.items()):
    prefix=f'Data_Run_Walk/{subject}/Session1/Overground_Run/Run_Comfortable/'
    video=av.open(io.BytesIO(archive.read(prefix+'Video/Run_Comfortable.avi')))
    fps=float(video.streams.video[0].average_rate)
    calibration=[]
    rows=[]
    for n,(trial,read,side) in enumerate(trials):
        with tempfile.NamedTemporaryFile(suffix='.c3d') as f:
            f.write(archive.read(prefix+f'Post_Process/Run_Comfortable{trial}.c3d')); f.flush()
            c=ezc3d.c3d(f.name)
        p=c['parameters'];labels=p['ANALOG']['LABELS']['value']
        force=-c['data']['analogs'][0,labels.index('Force.Fz1')]
        hz=p['ANALOG']['RATE']['value'][0]; h=c['header']['points']
        sensor=np.arange(len(force))/hz+h['first_frame']/h['frame_rate']
        edges=np.where((force[1:]>20)&(force[:-1]<=20))[0]+1
        sample=next(k for k in edges if force[k:k+80].mean()>100)
        onset=sensor[sample]
        if n<2:
            calibration.append(onset-read/fps)
            print(subject,trial,'calibration ms',round(calibration[-1]*1000,2))
        else:
            offset=np.median(calibration)
            frame=int(np.floor((onset-offset)*fps+0.5))
            print(subject,trial,'offset ms',round(offset*1000,2),'force s',round(onset,3),'mapped F',frame+1,'visual F',read+1,'error ms',round((onset-offset-read/fps)*1000,2))
            rows.append((trial,side,read,frame,sensor-offset,force,onset-offset))
    wanted={k+d for _,_,_,k,*_ in rows for d in [-3,0,3]}
    ims={}
    for i,f in enumerate(video.decode(video=0)):
        if i in wanted:
            assert abs(float(f.pts*f.time_base)-i/fps)<0.0001
            ims[i]=f.to_image()
        if i>=max(wanted):break
    video.close()
    for n,(trial,side,read,frame,time,force,onset) in enumerate(rows):
        axs=axes[group*2+n]
        for ax,d in zip(axs,[-3,0,3]):
            crop=(85,157,337,305) if subject=='RC020' else (0,130,235,260)
            ax.imshow(ims[frame+d].crop(crop));ax.set_axis_off();ax.set_title(f'{subject} / run {trial} / {side}\nF{frame+d+1}   ({d:+d})',fontsize=10)
        ax=axs[-1];ax.axvspan(-60,60,color='#dfebed');x=(time-read/fps)*1000
        ax.plot(x,force,color='#156474');ax.axhline(20,color='#666',ls=':',lw=1)
        ax.axvline(0,color='#262626',ls='--');ax.axvline((onset-read/fps)*1000,color='#c74a16')
        ax.set(xlim=(-100,140),xlabel='ms from visual contact',ylabel='FP1 (N)')
fig.suptitle('Held-out trials  |  force-mapped frame and +/-3 frames\nShading: visual +/-60 ms    /    dashed: visual contact    /    orange: mapped force onset')
fig.savefig(dst/'heldout.png',dpi=145)
