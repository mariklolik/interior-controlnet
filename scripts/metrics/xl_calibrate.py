import json
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pandas as pd

from evaluate import read
from scores import ITEM, STRUCTURE, boundaries, disk, visible
from xl_cache import CAL, DATA, calibration, perturb
from xl_dimensions import dimensions, ranges
from xl_scores import background, detect, metric_depth


def reliable(rows):
    out = {}
    for key in ("bf1","absrel"):
        ok = True
        for mode in ("X","Y"):
            values = [r[key] for r in rows if r["mode"]==mode]
            good = [v for v in values if v is not None]
            ok &= len(good)>=len(values)*.9 and (np.mean(good)>=.85 if key=="bf1" else np.mean(good)<=.10)
        out[key] = bool(ok)
    return out


def evaluate(row,train):
    base = {k:row[k] for k in ("id","house_id","room_type","view")}
    x,y = [read(DATA/row[k],True) for k in ("x","y")]
    images = perturb(x,y)
    z = read(DATA/row["depth_x"]).astype(float)/1000
    gt = read(DATA/row["layout_x"])
    record = json.loads((DATA/row["geometry"]).read_text())
    instances = read(DATA/row["instances_y"])
    truth = read(DATA/row["mask_y"])>0
    known = cv2.dilate(truth.astype("u1"),disk(6))==0
    with np.load(CAL/"predictions"/(row["id"]+".npz")) as cache:
        modes = cache["modes"].tolist()
        items = [SimpleNamespace(seg=s,z=d,lp=l,quality=float(q))
                 for s,d,l,q in zip(*(cache[k] for k in ("seg","z","lp","quality")),strict=True)]
    source = items[0].seg
    rows = []
    for mode,p in zip(modes,items,strict=True):
        keep = visible(p.seg)
        metrics = background(source,p,z,keep,truth)
        metrics.update(detect(x,images[mode],p.seg,np.zeros_like(truth),row["room_type"]))
        metrics["gt_bf1"] = boundaries(gt,STRUCTURE[p.seg],keep)["bf1"]
        metrics["quality"] = p.quality
        rows.append(base | dict(mode=mode) | metrics)
        if mode=="Y":
            rows[-1]["mask_iou_y"] = float((ITEM[p.seg]&truth).sum()/(ITEM[p.seg]|truth).sum())
            objects = dimensions(p.seg,record,row["view"],metrics,train,instances)
            rows.append(base | dict(mode="Y_known") | background(source,p,z,known,truth))
            overlay = cv2.cvtColor(y,cv2.COLOR_RGB2BGR)
            for obj in objects:
                if obj["status"]=="ok":
                    a,b = np.rint(obj["contact_px"]).astype("i")
                    cv2.line(overlay,a,b,(0,255,255),3)
                    if "top_px" in obj:
                        a,b = np.rint([obj["top_px"],obj["base_px"]]).astype("i")
                        cv2.line(overlay,a,b,(0,255,0),3)
            if not cv2.imwrite(str(CAL/"diagnostics"/(row["id"]+".png")),overlay):
                raise OSError("diagnostic")
    clean = np.ones_like(known)
    removed = gt.copy()
    removed[gt==4]=2
    for name,pred in (("layout_exact",gt),("no_window",removed)):
        rows.append(base | dict(mode=name) | boundaries(gt,pred,clean))
    altered = z.copy()
    altered[128:384,128:384]*=1.5
    for name,pred in (("depth_exact",z),("depth_local",altered)):
        rows.append(base | dict(mode=name) | metric_depth(z,pred,clean))
    return rows,[base|obj for obj in objects]


def statistics(objects):
    physical = pd.DataFrame(objects)
    stats = []
    for kind,subset in [("all",physical),*physical.groupby("kind")]:
        for dim,error in (("span","rel_error"),("height","height_error")):
            v = subset.get(error,pd.Series(dtype=float)).dropna()
            stats.append(dict(kind=kind,dimension=dim,detected=int(subset.kind.notna().sum()),n=len(v),
                              median=v.median(),p90=v.quantile(.9),within15=(v<=.15).mean()))
    return pd.DataFrame(stats)


def main():
    cv2.setNumThreads(1)
    (CAL/"diagnostics").mkdir(exist_ok=True)
    train = ranges(DATA,Path("data/xl01/pool.jsonl"))
    (CAL/"ranges.json").write_text(json.dumps(train,indent=2))
    rows,objects = [],[]
    for i,r in enumerate(calibration(),1):
        a,b = evaluate(r,train)
        rows.extend(a)
        objects.extend(b)
        if i%10==0:
            print(i,flush=True)
    frame = pd.DataFrame(rows)
    assert not frame[frame["mode"]=="X"].furnished.any()
    frame.to_csv(CAL/"rows.csv",index=False)
    cols = ["bf1","gt_bf1","absrel","depth_coverage","lpips","visible","mask_iou_y","furnished",
            "contact","cropped","block","fusion","quality","floor_f1","wall_f1","window_f1","door_f1"]
    table = frame.groupby("mode")[cols].agg(["mean","count"])
    table.columns = ["_".join(v) for v in table.columns]
    table.to_csv(CAL/"summary.csv")
    print(table.iloc[:,:16].to_string())
    pd.DataFrame(objects).to_csv(CAL/"objects.csv",index=False)
    summary = statistics(objects)
    summary.to_csv(CAL/"dimensions.csv",index=False)
    print(summary.to_string())
    frozen = reliable(rows)
    (CAL/"reliable.json").write_text(json.dumps(frozen,indent=2))
    print(frozen)


if __name__=="__main__":
    main()
