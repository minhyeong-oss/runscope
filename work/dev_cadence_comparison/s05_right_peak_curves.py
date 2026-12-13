from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out = Path(__file__).resolve().parent
exp = out.parents[1] / "experiments"
idx = np.load(exp / "temporal_tcn_v1/artifacts/development_sequences_64.npz")["source_rows"]
bundle = np.load(exp / "hybrid_v1/artifacts/development_oof_component_probabilities.npz")
d = pd.read_csv(out / "prescore.csv").set_index("source_row").loc[idx].reset_index()
assert np.array_equal(d.subject, bundle["subjects"])
p = pd.read_csv(out / "dev_peak_choice_prescore.csv").query("subject=='Subj05' and side=='right'").copy()
assert len(p)==27
curves = {}
for run, group in p.groupby("run"):
    path = exp / f"boundary_regression_v1/artifacts/raw_pose/Subj05_run{run}_side_10s_to_22s_mediapipe.csv"
    t = pd.read_csv(path, usecols=["source_time_s"]).source_time_s
    for k,v in group.iterrows():
        matches = d[(d.subject==v.subject)&(d.side==v.side)&(d.run==run)&(np.rint(d.start*33)==round(v.old*33))]
        assert len(matches)==1
        r = matches.iloc[0]
        grid = np.linspace(max(t.iloc[0],r.start-.12),min(t.iloc[-1],r.start+r.duration),64)
        y = bundle["tcn"][r.name,:,0]
        win = np.flatnonzero(abs(grid-r.H)<=.15)
        peak = grid[win[np.argmax(y[win])]]
        assert np.isclose(peak,v.peak)
        curves[k] = grid,y
        for key,val in dict(peak_old_ms=(peak-v.old)*1000,peak_early_ms=(peak-v.early)*1000,
                            mid_margin_ms=(peak-(v.old+v.early)/2)*1000,
                            p_old=np.interp(v.old,grid,y,left=np.nan,right=np.nan),
                            p_early=np.interp(v.early,grid,y,left=np.nan,right=np.nan)).items():
            p.loc[k,key]=val
p.to_csv(out/"s05_right_curve_prescore.csv",index=False)
keys=["subject","run","side","i","j"]
scores=pd.read_csv(out/"dev_advance_bias_scored.csv",usecols=keys+["basehit","heelhit"])
s=p.reset_index(names="curve").merge(scores,on=keys,validate="one_to_one")
s["group"]=np.select([s.basehit, s.heelhit],["기존도 적중","전방만 적중"],default="모두 빗나감")
print(s.groupby(["run","group"]).agg(n=("curve","size"),sw=("switch","sum"),peak_old=("peak_old_ms","median"),peak_early=("peak_early_ms","median"),p_old=("p_old","median"),p_early=("p_early","median")).round(3))
print(pd.crosstab(s.basehit,s.heelhit))
print("peak at/after old",sum(s.peak_old_ms>=-1e-7),"peak old median",s.peak_old_ms.median(),"p rise",sum(s.p_old>s.p_early),"available",s.p_early.count())
s.to_csv(out/"s05_right_curve_scored.csv",index=False)
plt.rcParams["font.family"]=font_manager.FontProperties(fname="/System/Library/Fonts/AppleSDGothicNeo.ttc").get_name()
plt.rcParams["axes.unicode_minus"]=False
colors={"전방만 적중":"#aa490e","기존도 적중":"#006f83","모두 빗나감":"#82858c"}
runs=sorted(s.run.unique())
fig,axs=plt.subplots(len(runs),2,figsize=(11,2.8*len(runs)+1),sharex=True,sharey=True,layout="constrained",squeeze=False)
for row,run in enumerate(runs):
    sub=s[s.run==run]
    for ax,anchor,label in zip(axs[row],["early","old"],["전방 피크","기존 후보"]):
        ax.axvline(0,c="black",lw=.8,ls="--")
        for name,c in colors.items():
            g=sub[sub.group==name]
            for r in g.itertuples():
                x,y=curves[r.curve]
                x=(x-getattr(r,anchor))*1000
                ax.plot(x,y,c=c,alpha=.48,lw=1)
                peak=(r.peak-getattr(r,anchor))*1000
                ax.scatter(peak,np.interp(peak,x,y),s=17,color=c,zorder=3)
            ax.plot([],[],color=c,label=f"{name} {len(g)}")
        ax.set(xlim=(-120,150),ylim=(-.02,1.04),title=f"run{run} · {label} = 0 ms",ylabel="TCN 착지 확률")
        ax.legend(fontsize=8,loc="upper right")
for ax in axs[-1]: ax.set_xlabel("후보 기준 시간 (ms)")
fig.suptitle("05번 오른발 27보폭  |  선 하나는 한 보폭, 점은 선택에 사용한 확률 최고점")
fig.savefig(out/"s05_right_curve_compare.png",dpi=160)
