from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

out = Path(__file__).resolve().parent
exp = out.parents[1]/"experiments"
pairs = pd.read_csv(out/"s05_right_curve_prescore.csv").query("run == 99").copy()
assert len(pairs)==11 and set(pairs.subject)=={"Subj05"} and set(pairs.side)=={"right"}
idx = np.load(exp/"temporal_tcn_v1/artifacts/development_sequences_64.npz")["source_rows"]
rows = pd.read_csv(out/"prescore.csv").set_index("source_row").loc[idx].reset_index()
prob = np.load(exp/"hybrid_v1/artifacts/development_oof_component_probabilities.npz")["tcn"]
t = pd.read_csv(exp/"boundary_regression_v1/artifacts/raw_pose/Subj05_run99_side_10s_to_22s_mediapipe.csv",usecols=["source_time_s"]).source_time_s
curves = {}
for k,v in pairs.iterrows():
    match=rows[(rows.subject==v.subject)&(rows.run==99)&(rows.side=="right")&(np.rint(rows.start*33)==round(v.old*33))]
    assert len(match)==1
    r=match.iloc[0]
    grid=np.linspace(max(t.iloc[0],r.start-.12),min(t.iloc[-1],r.start+r.duration),64)
    y=prob[r.name,:,0]
    top=np.abs(grid-v.peak).argmin()
    assert np.isclose(grid[top],v.peak)
    a=top
    while a>0 and y[a-1]<=y[a]:
        a-=1
    curves[v.i]=(grid,y,a)
    pairs.loc[k,"onset_ms"]=(grid[a]-v.early)*1000
    pairs.loc[k,"left_censored"]=int(a==0)
    pairs.loc[k,"delta"]=v.p_old-v.p_early
    pairs.loc[k,"gap_frames"]=round((v.old-v.early)*33)
pairs.to_csv(out/"s05_run99_rise_prescore.csv",index=False)
keys=["subject","run","side","i","j"]
s=pairs.merge(pd.read_csv(out/"dev_advance_bias_scored.csv",usecols=keys+["basehit","heelhit"]),on=keys,validate="one_to_one")
assert len(s)==11 and s.heelhit.all()
s.to_csv(out/"s05_run99_rise_scored.csv",index=False)
print(s[["old","gap_frames","onset_ms","left_censored","delta","basehit"]].round(3).to_string(index=False))
print(s.groupby("basehit")[["onset_ms","delta"]].agg(["median","min","max"]))
plt.rcParams["font.family"]=font_manager.FontProperties(fname="/System/Library/Fonts/AppleSDGothicNeo.ttc").get_name()
plt.rcParams["axes.unicode_minus"]=False
fig,axes=plt.subplots(3,4,figsize=(13,7.6),sharex=True,sharey=True,layout="constrained")
for ax,v in zip(axes.flat,s.sort_values("old").itertuples()):
    grid,y,a=curves[v.i]
    x=(grid-v.early)*1000
    gap=(v.old-v.early)*1000
    c="#077575" if v.basehit else "#ab4617"
    ax.axvspan(0,gap,color="#e3eaf0")
    ax.plot(x,y,c=c)
    ax.scatter([0,gap],[v.p_early,v.p_old],color=c,s=24)
    ax.scatter(x[a],y[a],marker="v",color="black",s=40)
    ax.set(title=f"F{round(v.old*33)+1} → F{round(v.early*33)+1}  ·  "+("둘 다 적중" if v.basehit else "전방만 적중"),xlim=(-110,145),ylim=(-.06,1.08))
    ax.text(.03,.90,f"시작 {x[a]:+.0f} ms   Δ {v.delta:+.3f}",transform=ax.transAxes,fontsize=9)
axes.flat[-1].axis("off")
fig.suptitle("05번 run99 오른발  |  ▼ 최고점으로 이어진 상승 시작  ·  음영 양끝은 전방 후보와 기존 후보")
fig.supxlabel("전방 후보 기준 시간 (ms)")
fig.supylabel("TCN 착지 확률")
fig.savefig(out/"s05_run99_rise.png",dpi=160)
