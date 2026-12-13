from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.lines import Line2D


ROOT = Path(".")
DATASET = ROOT / "model_v1/data/runscope_phase_frames_v1.npz"
PREDICTION = ROOT / "model_v1/reports/sample_prediction_stride.csv"
OUTPUT = ROOT / "outputs/RunScope_joint_phase_4stage_AB04.png"
EVENT_ID = "AB04_s1x8_L_001"

PHASES = {
    1: ("1 Landing (0-30 ms)", "#F5C04A"),
    2: ("2 Braking", "#E97A6A"),
    3: ("3 Propulsion", "#54A66F"),
    4: ("4 Recovery", "#5B8FD1"),
}


def first_index(values: np.ndarray, label: int) -> int:
    indices = np.flatnonzero(values == label)
    return int(indices[0]) if len(indices) else len(values)


dataset = np.load(DATASET)
event_index = int(np.flatnonzero(dataset["event_ids"] == EVENT_ID)[0])
sample_index = np.flatnonzero(dataset["sample_event_index"] == event_index)
true_labels = dataset["y"][sample_index].astype(int)
prediction = pd.read_csv(PREDICTION)
pred_labels = prediction["phase_label"].to_numpy(dtype=int)
if len(prediction) != len(sample_index):
    raise RuntimeError("Prediction and source stride lengths do not match")

time_ms = np.arange(len(prediction)) * 10.0
signals = [
    ("Hip flexion", "hip_flexion_deg"),
    ("Knee flexion", "knee_flexion_deg"),
    ("Ankle flexion", "ankle_flexion_deg"),
    ("Pelvis tilt", "pelvis_tilt_deg"),
]

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
})
fig, axes = plt.subplots(4, 1, figsize=(13.2, 9.2), sharex=True, constrained_layout=True)

for ax, (label, column) in zip(axes, signals):
    values = prediction[column].to_numpy(dtype=float)
    for phase in range(1, 5):
        idx = np.flatnonzero(pred_labels == phase)
        if not len(idx):
            continue
        left = time_ms[idx[0]]
        right = time_ms[idx[-1]] + 10.0
        ax.axvspan(left, right, color=PHASES[phase][1], alpha=0.18, linewidth=0)
    ax.plot(time_ms, values, color="#222222", linewidth=2.0)
    for phase in (2, 3, 4):
        true_x = first_index(true_labels, phase) * 10.0
        pred_x = first_index(pred_labels, phase) * 10.0
        ax.axvline(true_x, color="#111111", linestyle="--", linewidth=1.1, alpha=0.8)
        ax.axvline(pred_x, color="#6B2FA0", linestyle="-", linewidth=1.1, alpha=0.9)
    ax.set_ylabel(f"{label}\n(deg)")
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)

axes[0].set_title(
    "Four-stage output from joint-angle lines — AB04 test stride, 1.8 m/s",
    loc="left",
    fontweight="bold",
)
axes[-1].set_xlabel("Time from heel strike (ms)")
axes[-1].set_xlim(0, time_ms[-1] + 10)

phase_handles = [
    Patch(facecolor=color, edgecolor="none", alpha=0.35, label=name)
    for name, color in PHASES.values()
]
boundary_handles = [
    Line2D([0], [0], color="#111111", linestyle="--", label="Force-derived true boundary"),
    Line2D([0], [0], color="#6B2FA0", linestyle="-", label="Model-predicted boundary"),
]
fig.legend(
    handles=phase_handles + boundary_handles,
    loc="outside lower center",
    ncol=6,
    frameon=False,
)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT, dpi=180, bbox_inches="tight", facecolor="white")
plt.close(fig)

summary = []
for phase in range(1, 5):
    idx = np.flatnonzero(pred_labels == phase)
    summary.append({
        "phase": phase,
        "phase_name": PHASES[phase][0],
        "start_ms": int(idx[0] * 10),
        "end_ms": int((idx[-1] + 1) * 10),
        "frames": int(len(idx)),
    })
pd.DataFrame(summary).to_csv(
    ROOT / "model_v1/reports/sample_prediction_phase_ranges.csv",
    index=False,
    encoding="utf-8-sig",
)
print(pd.DataFrame(summary).to_string(index=False))
print(OUTPUT)
