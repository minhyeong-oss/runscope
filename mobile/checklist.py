"""Select four observed frames from one ordered, same-foot cycle."""
import numpy as np

JOINTS = ("shoulder", "hip", "knee", "ankle", "heel", "foot_index")


def observed_points(obs, side, width, height):
    points = {}
    if obs.pose_detected:
        for joint in JOINTS:
            prefix = f"{side}_{joint}_"
            xy = np.array([obs[prefix+"x"], obs[prefix+"y"]])
            if obs[prefix+"visibility"] >= .5 and np.isfinite(xy).all() and ((xy >= 0) & (xy < 1)).all():
                points[joint] = xy * [width, height]
    return points


def flexion(points):
    if not all(j in points for j in ("hip", "knee", "ankle")):
        return None
    a = points["hip"] - points["knee"]
    b = points["ankle"] - points["knee"]
    norm = np.linalg.norm(a) * np.linalg.norm(b)
    if norm < 1e-6:
        return None
    return float(180 - np.degrees(np.arccos(np.clip(np.dot(a,b)/norm, -1, 1))))


def representatives(times, fps, points, transitions):
    last = len(points)-1
    choices = {}
    for phase in range(1,5):
        start = transitions[phase]
        stop = transitions.get(phase+1,len(times))
        # Use the same nearest frame for landing as the frozen event display.
        idx = int(round(times[start]*fps))
        if phase != 1:
            frames = [i for i in range(max(0,int(np.ceil(times[start]*fps))),
                                        min(last+1,int(np.ceil(times[stop]*fps)) if stop<len(times) else int(np.floor(times[-1]*fps))+1))]
            if not frames:
                continue
            idx = frames[len(frames)//2]
            if phase == 2:
                measured = [(angle,i) for i in frames if (angle:=flexion(points[i])) is not None]
                if measured:
                    idx = max(measured,key=lambda pair:pair[0])[1]
        if 0 <= idx <= last:
            choices[phase] = idx
    return choices


def checklist(phase, points, previous, direction, width, height):
    """Screen-space observations. Positive changes describe motion, not clinical targets."""
    def offset(p, joint, reference, axis):
        if joint not in p or reference not in p:
            return None
        scale = (direction / width, -1 / height)[axis]
        return float((p[joint][axis] - p[reference][axis]) * scale * 100)

    def change(now, then):
        return None if now is None or then is None else now - then

    def movement(joint, reference, axis):
        return change(offset(points,joint,reference,axis), offset(previous,joint,reference,axis))

    def item(title, value, unit, rule, passed):
        if value is None:
            return dict(title=title, state="unknown", detail="필요한 관절점 또는 비교 프레임 부족")
        return dict(title=title, state="pass" if passed(value) else "review",
                    detail=f"{value:+.1f}{unit} · {rule}")

    positive = lambda x: x > 0
    if phase == 1:
        tilt = None
        if "ankle" in points and "knee" in points:
            dx,dy = points["ankle"] - points["knee"]
            if dx or dy:
                tilt = float(np.degrees(np.arctan2(abs(dx),abs(dy))))
        return [
            item("정강이가 수직에 가까움",tilt,"°","수직에서 8° 이하",lambda x:x<=8),
            item("착지 순간 무릎이 골반 앞에 위치",offset(points,"knee","hip",0),"%","골반 기준 앞쪽 > 0",positive),
            item("직전 프레임보다 뒤꿈치가 낮아짐",movement("heel","hip",1),"%","골반 기준 높이 변화 < 0",lambda x:x<0),
        ]
    if phase == 2:
        return [
            item("제동 중 무릎 굽힘",flexion(points),"°","최대 굽힘 40° 이상",lambda x:x>=40),
            item("착지보다 골반이 낮아짐",movement("hip","ankle",1),"%","발목 기준 높이 변화 < 0",lambda x:x<0),
            item("착지보다 무릎이 발목 앞으로 이동",movement("knee","ankle",0),"%","전방 변화 > 0",positive),
        ]
    if phase == 3:
        return [
            item("발목이 골반 뒤에 위치",offset(points,"ankle","hip",0),"%","골반 기준 뒤쪽 < 0",lambda x:x<0),
            item("제동 장면보다 무릎이 펴짐",change(flexion(previous),flexion(points)),"°","굽힘 감소량 > 0",positive),
            item("뒤꿈치가 발끝보다 높이 위치",offset(points,"heel","foot_index",1),"%","발끝 기준 높이 > 0",positive),
        ]
    return [
        item("회복 시작보다 발목이 앞으로 이동",movement("ankle","hip",0),"%","골반 기준 전방 변화 > 0",positive),
        item("회복 시작보다 무릎이 앞으로 이동",movement("knee","hip",0),"%","골반 기준 전방 변화 > 0",positive),
        item("회복 시작보다 뒤꿈치가 올라감",movement("heel","hip",1),"%","골반 기준 높이 변화 > 0",positive),
    ]


def score_scene(items):
    if len(items)!=3 or any(i["state"]=="unknown" for i in items):
        return None
    return round(100*sum(i["state"]=="pass" for i in items)/3)


def rank_sets(strides):
    eligible=[]
    for stride in strides:
        scenes=stride["scenes"]
        frames=[s["frame"] for s in scenes]
        complete=([s["stage"] for s in scenes]==[1,2,3,4]
                  and all(a<b for a,b in zip(frames,frames[1:]))
                  and all(s["scene_score"] is not None for s in scenes))
        stride["set_score"]=None
        if complete:
            hits=sum(i["state"]=="pass" for s in scenes for i in s["checks"])
            stride["set_score"]=round(100*hits/12,1)
            eligible.append(stride)
    if not eligible:
        return None,0
    best=max(eligible,key=lambda s:(s["set_score"],-s["scenes"][0]["ms"]))
    return best["id"],len(eligible)
