from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


BASE = Path("..")


def node_summary(node):
    if isinstance(node, h5py.Group):
        return {"type": "group", "keys": sorted(node.keys())}
    arr = node[()]
    return {
        "type": "dataset",
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "attrs": {key: str(value) for key, value in node.attrs.items()},
    }


def main():
    out = {}
    with h5py.File(BASE / "Normalized.mat", "r") as h5:
        root = h5["Normalized"]
        participants = sorted(root.keys())
        out["normalized_participants"] = participants
        out["normalized_run_conditions"] = {}
        for participant in participants:
            run = root[participant].get("Run")
            if run is None:
                out["normalized_run_conditions"][participant] = []
                continue
            conditions = []
            for speed in sorted(run.keys()):
                for incline in sorted(run[speed].keys()):
                    group = run[speed][incline]
                    stride_details = np.asarray(group["events"]["StrideDetails"])
                    conditions.append({
                        "speed_key": speed,
                        "incline_key": incline,
                        "stride_details_shape": list(stride_details.shape),
                        "stride_details_first": stride_details[:, : min(5, stride_details.shape[1])].tolist(),
                        "force_shape": list(group["forceplates"]["Force"].shape),
                        "knee_shape": list(group["jointAngles"]["KneeAngles"].shape),
                        "data_types": sorted(group.keys()),
                    })
            out["normalized_run_conditions"][participant] = conditions

        sample = root[participants[0]]["Run"]
        sample_speed = sorted(sample.keys())[0]
        sample_group = sample[sample_speed][sorted(sample[sample_speed].keys())[0]]
        out["normalized_sample"] = {
            "path": sample_group.name,
            "children": {key: node_summary(sample_group[key]) for key in sample_group.keys()},
            "force_attrs": {key: str(value) for key, value in sample_group["forceplates"]["Force"].attrs.items()},
            "stride_attrs": {key: str(value) for key, value in sample_group["events"]["StrideDetails"].attrs.items()},
        }

    with h5py.File(BASE / "Streaming.mat", "r") as h5:
        root = h5["Streaming"]
        participants = sorted(root.keys())
        out["streaming_participants"] = participants
        out["streaming_run_trials"] = {}
        for participant in participants:
            run = root[participant].get("Run")
            if run is None:
                out["streaming_run_trials"][participant] = []
                continue
            trials = []
            for trial in sorted(run.keys()):
                group = run[trial]
                trials.append({
                    "trial": trial,
                    "children": sorted(group.keys()),
                    "event_children": sorted(group["events"].keys()) if "events" in group else [],
                    "force_children": sorted(group["forceplates"].keys()) if "forceplates" in group else [],
                    "joint_angle_children": sorted(group["jointAngles"].keys()) if "jointAngles" in group else [],
                    "event_shapes": {
                        key: list(group["events"][key].shape) for key in group["events"].keys()
                    } if "events" in group else {},
                })
            out["streaming_run_trials"][participant] = trials

        sample = root[participants[0]]["Run"]
        sample_trial = sorted(sample.keys())[0]
        sample_group = sample[sample_trial]
        out["streaming_sample"] = {
            "path": sample_group.name,
            "children": {key: node_summary(sample_group[key]) for key in sample_group.keys()},
            "events": {
                key: node_summary(sample_group["events"][key]) for key in sample_group["events"].keys()
            },
            "forceplates": {
                key: node_summary(sample_group["forceplates"][key]) for key in sample_group["forceplates"].keys()
            },
        }

    print(json.dumps(out, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
