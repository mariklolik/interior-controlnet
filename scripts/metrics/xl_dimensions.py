import json

import numpy as np
from shapely import LineString,Polygon

from supports import KINDS, kind_of, measure, project


def height(base,top,camera,floor):
    ray = np.r_[(top-[camera["cx"],camera["cy"]])/camera["fx"],1.] @ np.asarray(camera["camera_to_world"]).T
    eye = np.asarray(camera["eye"])
    dist = np.dot(base-eye[::2],ray[::2]) / np.dot(ray[::2],ray[::2])
    return float(eye[1]+dist*ray[1]-floor)


def heights(obj,seg,camera,floor):
    a,b,w,h = obj["bbox"]
    mask = np.isin(seg,KINDS[obj["kind"]])
    values = []
    for uv,base in zip(obj["contact_px"],obj["support_xz_m"]):
        p = np.array([base[0],floor,base[1]])-camera["eye"]
        rot = np.asarray(camera["camera_to_world"])
        top = (p+[0,2.5,0]) @ rot
        if top[2]<=.1:
            continue
        top = top[:2]*camera["fx"]/top[2]+[camera["cx"],camera["cy"]]
        line = np.linspace(uv,top,400)
        x,y = np.rint(line).astype(int).T
        keep = (x>=a)&(x<a+w)&(y>=b)&(y<b+h)
        if not keep.any():
            continue
        indices = np.flatnonzero(keep)[mask[y[keep],x[keep]]]
        if len(indices)<8 or y[indices[-1]]>b+.25*h:
            continue
        tip = line[indices[-1]]
        points = np.array(uv)+np.array([[0,0],[0,3],[0,-3],[3,0],[-3,0]])
        offsets = project(points,camera,floor)
        if offsets is None:
            continue
        hs = [height(pt,tip+[0,d],camera,floor) for pt in offsets for d in (0,-3,3)]
        if min(hs)>.1 and (max(hs)-min(hs))<.4*hs[0]:
            values.append((hs[0],min(hs),max(hs),tip.tolist(),uv))
    if not values:
        return dict(height_status="no_vertical")
    v,lo,hi,tip,uv = max(values,key=lambda v:v[0])
    return dict(height_status="ok",height_m=v,height_lo=lo,height_hi=hi,top_px=tip,base_px=uv)


def category(name):
    if any(v in name.lower() for v in ("stool","sideboard","bedding")):
        return None
    return kind_of(name)


def ranges(root,manifest):
    sizes = {k:[] for k in KINDS}
    for path in sorted({json.loads(s)["geometry"] for s in manifest.read_text().splitlines()}):
        for box in json.loads((root/path).read_text())["boxes"]:
            kind = category(box["category"])
            if kind:
                a,h,b = box["size_m"]
                sizes[kind].append((max(a,b),h))
    return {k:dict(n=len(v),span=np.percentile(np.array(v)[:,0],[5,95]).tolist(),
                   height=np.percentile(np.array(v)[:,1],[5,95]).tolist()) for k,v in sizes.items() if v}


def dimensions(seg,record,view,metrics,train,instances=None):
    objects = measure(seg,record,view,metrics,{},instances)
    floor = Polygon(record["floor_xz_m"])
    camera = record["frames"][view]["camera"]
    for obj in objects:
        if instances is not None and obj.get("match")=="matched" and category(obj["gt_category"])!=obj["kind"]:
            obj.update(match="ambiguous",rel_error=None,gt_span_m=None)
        if obj["status"]!="ok":
            continue
        span = obj["span_m"]
        line = LineString(obj["support_xz_m"])
        obj.update(span_lo=span-obj["sensitivity_m"],span_hi=span+obj["sensitivity_m"],
                   inside_conservative=bool(floor.covers(line.buffer(obj["sensitivity_m"]))))
        obj.update(heights(obj,seg,camera,record["floor_y_m"]))
        for dim in ("span","height"):
            if dim+"_m" in obj and obj["kind"] in train:
                lo,hi = train[obj["kind"]][dim]
                obj[dim+"_in_train_range"] = lo<=obj[dim+"_m"]<=hi
        if instances is not None and obj["match"]=="matched" and "height_m" in obj:
            box = next(b for b in record["boxes"] if b["instance"]==obj["gt_instance"])
            obj["gt_height_m"] = box["size_m"][1]
            obj["height_error"] = abs(obj["height_m"]/obj["gt_height_m"]-1)
    return objects
