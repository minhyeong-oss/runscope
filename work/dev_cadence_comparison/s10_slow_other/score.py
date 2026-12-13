from extract import pk,xy,dest,out,np,pd
from scipy.optimize import linear_sum_assignment
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
# Hand-read tip of the leading light sole, x in half-resolution displayed crops.
tips=[[92,63,45,39],[86,56,39,31],[80,48,32,27],[115,75,51,40],[115,79,52,42],
      [114,78,51,40],[92,58,39,31],[112,77,51,35],[111,74,51,40],[112,75,48,38],
      [112,79,56,43],[108,73,48,38],[86,53,41,40],[107,65,45,36],[101,66,48,42],
      [95,62,38,27],[68,40,29,27],[87,54,35,30]]
starts=pk+331
records=[]
for peak,pts,n in zip(starts,tips,pk):
    x=int((xy[n][0]-50)/.4)+705+np.array(pts)*2
    if peak==350:x=pd.read_csv(out/'s10_shoeflow/shoe_marks.csv').toe_x.to_numpy()
    vx=-np.diff(x)*33
    ids=np.flatnonzero(np.diff(vx)<0)
    selected=peak+ids[0]+1 if len(ids) else np.nan
    records.append([peak,*x,*vx,selected])
calls=pd.DataFrame(records,columns=['start','x0','x1','x2','x3','v1','v2','v3','call'])
calls.to_csv(dest/'video_calls.csv',index=False)
# Use equal half-stride margins (video only) around the seventeen later examples.
lo=(starts[0]+starts[1])/2;hi=starts[-1]+(starts[-1]-starts[-2])/2
print('window',lo,hi,calls[['start','call']].to_string(index=False))
stored=pd.read_csv(out/'first_shoe_separation_candidates.csv').query("subject=='Subj10' and run==99 and side=='right'")
preds={'base':stored.query("model=='base'").frame.to_numpy(),'vote':stored.query("model=='vote'").frame.to_numpy(),'toe':calls.call.dropna().to_numpy(),'fixed':starts+1}
# Final independent force scoring; use existing exclusion intervals and same valid window for all.
gt=pd.read_csv(out/'multi_open_event_scores.csv').query("subject=='Subj10' and run==99 and side=='right'").video_clock_s.to_numpy()*33+1
gt=gt[(gt>=lo)&(gt<=hi)]
ex=pd.read_csv(out.parent/'landing_blind_study_v2/private/twente_development_tolerance_v1/private_excluded_frames.csv').query("subject=='Subj10' and run==99").window_index_0based.to_numpy()+331
fig,axs=plt.subplots(1,2,figsize=(12,7),gridspec_kw={'width_ratios':[3,1]},layout='constrained')
plt.rcParams.update({'font.family':font_manager.FontProperties(fname='/System/Library/Fonts/AppleSDGothicNeo.ttc').get_name(),'axes.unicode_minus':False})
table=pd.DataFrame({'force_frame':gt})
for j,(key,z) in enumerate(preds.items()):
    z=z[(z>=lo)&(z<=hi)&~np.isin(z,ex)]
    d=z[:,None]-gt
    i,k=linear_sum_assignment(np.where(abs(d)<=1+1e-8,abs(d),10000))
    tp=(abs(d[i,k])<=1+1e-8).sum()
    # Display nearest one-to-one pair within HALF a stride, for signed-error illustration.
    i,k=linear_sum_assignment(np.where(abs(d)<=10,abs(d),10000))
    err=np.full(len(gt),np.nan)
    for a,b in zip(i,k):
        if abs(d[a,b])<=10:err[b]=d[a,b]
    assert np.sum(abs(err)<=1+1e-8)==tp
    table[key+'_frame']=gt+err
    print(key,'TP FP FN F1',tp,len(z)-tp,len(gt)-tp,round(2*tp/(len(z)+len(gt)),3))
    if key!='fixed':
        y=np.arange(len(gt))+(j-1)*.17
        axs[0].scatter(err,y,s=30,label=key,color=['#667085','#896dbc','#008678'][j])
        axs[0].scatter(np.full(np.isnan(err).sum(),11),y[np.isnan(err)],marker='x',color=['#667085','#896dbc','#008678'][j])
    else:
        print('fixed==toe?', np.array_equal(np.sort(z),np.sort(preds['toe'][(preds['toe']>=lo)&(preds['toe']<=hi)&~np.isin(preds['toe'],ex)])))
    axs[1].bar(j,2*tp/(len(z)+len(gt)),color=['#667085','#896dbc','#008678','#bbb'][j])
axs[0].axvspan(-1,1,color='#d7efdf');axs[0].axvline(0,color='grey',lw=.6);axs[0].set(yticks=np.arange(len(gt)),yticklabels=[f'{i+1}   F{n:.1f}' for i,n in enumerate(gt)],xlabel='Prediction minus force contact (frames); x at 11 = unpaired',ylabel='Stride / force time on video frame scale',title='Right-foot landing | +/-1 frame');axs[0].invert_yaxis();axs[0].legend()
axs[1].set(xticks=np.arange(4),xticklabels=['base','vote','toe','fixed +1'],ylim=(0,1.04),title='Event F1');axs[1].tick_params(axis='x',rotation=25)
fig.savefig(dest/'events.png',dpi=155);table.to_csv(dest/'scored.csv',index=False);print(table.round(2).to_string(index=False))
