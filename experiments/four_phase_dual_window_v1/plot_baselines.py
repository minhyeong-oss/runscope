"""Render the verified comparison table as a presentation figure."""
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager, colors
import numpy as np

folder = Path(__file__).resolve().parent
for family in ("Apple SD Gothic Neo", "Malgun Gothic", "Noto Sans CJK KR", "NanumGothic"):
    if any(font.name == family for font in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = family
        break
else:
    raise RuntimeError("Install a Korean font such as Noto Sans CJK KR to render the figure.")

rows = []
for line in (folder / "BASELINES.md").read_text().splitlines():
    cells = [cell.strip() for cell in line.strip("|").split("|")]
    if len(cells) == 6 and all(re.fullmatch(r"0\.\d{4}", v) for v in cells[1:]):
        rows.append((cells[0], *map(float, cells[1:])))
assert len(rows) == 6
rows.sort(key=lambda r: r[-1], reverse=True)
names = [r[0] for r in rows]
values = np.array([r[1:] for r in rows])
fig = plt.figure(figsize=(13, 6.5), facecolor="white")
fig.subplots_adjust(left=.16,right=.97,bottom=.17,top=.74,wspace=.14)
bar, heat = fig.subplots(1, 2, gridspec_kw={"width_ratios":[1.12,1]})
fig.text(.055,.925,"RunScope와 5개 기준 모델의 4단계 검출 성능",fontsize=24,weight="bold",color="#162c38")
fig.text(.055,.86,"Twente 개발군 7명  ·  힘판과 연결된 460보폭  ·  참가자별 F1의 평균",fontsize=13,color="#43596a")
y = np.arange(len(names))
bar.barh(y,values[:,-1],height=.54,color=["#007764" if n=="RunScope 제안 모델" else "#91a7ba" for n in names])
bar.set(xlim=(0,1),ylim=(5.5,-.5),yticks=y,yticklabels=names)
bar.axvline(.85,color="#ae5018",linestyle="--",linewidth=1.5)
bar.text(.85,-.5,"목표 0.85",ha="center",va="bottom",color="#96420c",fontsize=10)
for i,v in enumerate(values[:,-1]):
    bar.text(v+.012,i,f"{v:.4f}",va="center",fontsize=12)
bar.set_title("전체 Macro F1",loc="left",pad=22,weight="bold",fontsize=16)
bar.grid(axis="x",color="#e4eaed");bar.set_axisbelow(True)
bar.tick_params(length=0,labelsize=11,pad=6)
for s in bar.spines.values(): s.set_visible(False)
cmap=colors.LinearSegmentedColormap.from_list("phase",["#f2f7fa","#a5d7d1","#006256"])
heat.imshow(values[:,:4],vmin=0,vmax=1,cmap=cmap,aspect="auto")
heat.set(xticks=range(4),xticklabels=["착지","제동","추진","회복"],yticks=[],ylim=(5.5,-.5))
heat.tick_params(length=0,labelsize=12,pad=8)
heat.set_title("단계별 F1",loc="left",pad=22,weight="bold",fontsize=16)
for i,row in enumerate(values):
    for j,v in enumerate(row[:4]):
        heat.text(j,i,f"{v:.4f}",ha="center",va="center",fontsize=13,color="white" if v>=.75 else "#10342f")
for s in heat.spines.values(): s.set_visible(False)
fig.text(.055,.045,"F1 범위 0–1  ·  점수가 높을수록 우수  ·  오른쪽의 진한 색은 높은 단계별 F1을 표시",fontsize=11,color="#43596a")
fig.savefig(folder/"baseline_f1_comparison.png",dpi=165)
