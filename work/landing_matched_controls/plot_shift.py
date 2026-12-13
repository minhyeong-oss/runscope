from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D

out = Path(__file__).resolve().parent
df = pd.read_csv(out / "strides.csv")
assert len(df) == 60 and not df.source_row.duplicated().any()
assert set(zip(df.subject, df.side)) == {("Subj05","right"),("Subj10","left"),("Subj12","right")}
tol = 1000/33
df["shift"] = df.Hybrid - df.Ridge
rh, hh = df.Ridge.abs() <= tol, df.Hybrid.abs() <= tol
assert ((rh & hh) == df.group.eq("control")).all()
assert ((~rh & hh) == (df.group.eq("case") & df.subject.eq("Subj12"))).all()
assert ((rh & ~hh) == (df.group.eq("case") & ~df.subject.eq("Subj12"))).all()
font = Path('/System/Library/Fonts/AppleSDGothicNeo.ttc')
if font.exists(): plt.rcParams['font.family'] = font_manager.FontProperties(fname=font).get_name()
plt.rcParams['axes.unicode_minus'] = False
for (subject, side), runner in df.groupby(["subject","side"]):
    fig, axes = plt.subplots(1, 2, figsize=(13, 2.2 + .43 * max(runner.group.value_counts())),layout="constrained")
    for ax,(group,g) in zip(axes,runner.groupby("group",sort=True)):
        g = g.sort_values(["run","source_row"])
        y = np.arange(len(g))
        ax.axvspan(-tol,tol,color="#e5f1e8")
        ax.axvline(0,color="#44534f",lw=.9)
        for j,r in enumerate(g.itertuples()):
            ax.annotate("",xy=(r.Hybrid,j),xytext=(r.Ridge,j),arrowprops=dict(arrowstyle="->",color="#687879",lw=1.5,shrinkA=0,shrinkB=0))
            ax.text(1.02,j,f"{r.Ridge:+.1f} → {r.Hybrid:+.1f}  ({r.shift:+.1f})",transform=ax.get_yaxis_transform(),va="center",fontsize=8,clip_on=False)
        ax.scatter(g.Ridge,y,s=45,facecolors="white",edgecolors="#146699",linewidths=1.6,zorder=3)
        ax.scatter(g.Hybrid,y,s=24,marker="x",color="#b23c32",zorder=4)
        ax.set(yticks=y,yticklabels=[f"{r.run} · #{r.source_row}" for r in g.itertuples()],xlim=(-115,85),ylim=(len(g)-.45,-.7),title=("이전 불일치 사례" if group=="case" else "같은 시험 · 둘 다 적중")+f" ({len(g)}보폭)",xlabel="힘판 접지 기준 오차 (ms)")
        ax.tick_params(labelsize=8)
        print(subject,group, 'R/H/delta median',g[['Ridge','Hybrid','shift']].median().round(1).tolist(),'pos/zero/neg',sum(g['shift']>.001),sum(g['shift'].abs()<=.001),sum(g['shift']<-.001),'range R/H',g[['Ridge','Hybrid']].min().tolist(),g[['Ridge','Hybrid']].max().tolist())
        if group=='case': print(g[['run','source_row','Ridge','Hybrid','shift']].round(1).to_string(index=False))
    fig.suptitle(f"{subject[-2:]}번 {'오른발' if side=='right' else '왼발'}   |   ○ Ridge → × 하이브리드   ·   괄호는 이동량(ms)\n음영은 힘판 접지 ±30.3 ms   ·   행 이름은 시험 · 보폭 ID")
    fig.savefig(out/f"ridge_shift_{subject[-2:]}.png",dpi=150)
    plt.close(fig)
