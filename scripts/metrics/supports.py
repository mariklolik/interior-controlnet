from itertools import combinations

import cv2
import numpy as np
from shapely import LineString, Polygon


KINDS = {"bed":[7], "sofa":[23], "table":[15,64,33]}


def kind_of(category):
    text = category.lower()
    if "sofa" in text:
        return "sofa"
    if "table" in text or "desk" in text:
        return "table"
    if "bed" in text and "bedside" not in text:
        return "bed"


def project(points, camera, floor_y):
    xy = (points - [camera["cx"], camera["cy"]])/camera["fx"]
    rays = np.column_stack((xy,np.ones(len(xy)))) @ np.asarray(camera["camera_to_world"]).T
    eye = np.asarray(camera["eye"])
    if (rays[:,1] > -.1).any() or eye[1] <= floor_y:
        return
    xyz = eye + rays * ((floor_y-eye[1])/rays[:,1:2])
    return xyz[:,::2]


def span(mask, floor, stats, camera, floor_y, aligned):
    x,y,w,h,area = map(int, stats)
    if area < 600 or w < 32 or h < 20:
        return dict(status="small")
    if min(x,y,mask.shape[1]-x-w,mask.shape[0]-y-h) < 3:
        return dict(status="cropped")
    if not aligned:
        return dict(status="camera")
    xs = np.where(mask.any(0))[0]
    ys = mask.shape[0]-1-mask[::-1,xs].argmax(0)
    contact = floor[ys+1,xs] & floor[ys+2,xs] & (ys > y+.45*h)
    uv = np.column_stack((xs[contact],ys[contact]))
    if len(uv) < 8 or np.ptp(uv[:,0]) < .65*w:
        return dict(status="no_support")
    endpoints = np.array([np.median(part,axis=0) for part in (uv[:3], uv[-3:])])
    offsets = np.array([[0,0],[0,-3],[0,3],[-3,0],[3,0]])
    projections = project((endpoints[:,None,:]+offsets).reshape(-1,2),camera,floor_y)
    if projections is None:
        return dict(status="horizon")
    a,b = projections.reshape(2,-1,2)
    lengths = np.linalg.norm(a[:,None,:]-b,axis=2)
    width = lengths[0,0]
    sensitivity = np.abs(lengths-width).max()
    result = dict(contact_px=endpoints.tolist(), sensitivity_m=float(sensitivity))
    if width < .1 or sensitivity > .2*width or abs(uv[:,1].min()-uv[:,1].max()) > .75*w:
        return result | dict(status="unstable")
    return result | dict(status="ok", span_m=float(width), support_xz_m=[a[0].tolist(),b[0].tolist()])


def match(obj, mask, instances, boxes):
    counts = np.bincount(instances[mask])
    if len(counts) < 2:
        return dict(match="background")
    index = int(np.argmax(counts[1:])+1)
    iou = counts[index]/(mask | (instances==index)).sum()
    box = next(b for b in boxes if b["instance"] == index)
    result = dict(gt_instance=index, gt_iou=float(iou), gt_category=box["category"])
    if iou < .35 or kind_of(box["category"]) != obj["kind"]:
        return result | dict(match="ambiguous")
    if obj["status"] != "ok":
        return result | dict(match="matched")
    u,v = np.array(obj["support_xz_m"])
    axis = (v-u)/obj["span_m"]
    rotation = np.asarray(box["local_to_world"])[:3,:3]
    rotation = rotation/np.linalg.norm(rotation,axis=0)
    gt = abs(axis @ rotation[::2]) @ np.array(box["size_m"])
    return result | dict(match="matched", gt_span_m=float(gt), rel_error=float(abs(obj["span_m"]/gt-1)))


def measure(seg, record, view, metrics, ranges, instances=None):
    frame = record["frames"][view]
    polygon = Polygon(record["floor_xz_m"]).buffer(.05)
    doors = [LineString(np.asarray(d["corners_m"])[:2,::2]) for d in frame["openings"]
             if d["kind"] == "door" and d["visible_fraction_x"] > .25]
    aligned = all((metrics[k+"_recall"] or 0) >= .4 and metrics[k+"_visible_px"] >= 96 for k in ("floor","wall"))
    out, lines = [], []
    for kind, ids in KINDS.items():
        n, blobs, stats, _ = cv2.connectedComponentsWithStats(np.isin(seg,ids).astype("u1"))
        for i in range(1,n):
            if stats[i,4] < 100:
                continue
            mask = blobs == i
            obj = span(mask, seg==3, stats[i], frame["camera"], record["floor_y_m"], aligned)
            obj.update(kind=kind, area_px=int(stats[i,4]), bbox=stats[i,:4].tolist())
            if obj["status"] == "ok":
                line = LineString(obj["support_xz_m"])
                dist = min((line.distance(d) for d in doors), default=None)
                obj.update(inside=bool(polygon.covers(line)), door_distance_m=dist, support_crossing=False)
                if kind in ranges:
                    lo,hi = ranges[kind]
                    obj["out_of_range"] = not (lo <= obj["span_m"] <= hi)
                lines.append((obj,line))
            if instances is not None:
                obj.update(match(obj,mask,instances,record["boxes"]))
            out.append(obj)
    for (a,l1),(b,l2) in combinations(lines,2):
        if l1.intersects(l2):
            a["support_crossing"] = b["support_crossing"] = True
    return out or [dict(kind=None,status="no_detection")]
