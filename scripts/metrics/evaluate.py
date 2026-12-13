import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from scores import CLASSES, ITEM, STRUCTURE, depth_fit, edge, furniture, geometry, visible
from supports import KINDS, kind_of, measure


ROOT = Path("data/front_v2/independent01")
RUN = Path("runs/main")
SYS = RUN/"_system"
OUTPUT = SYS/"metrics"


def reference_ranges(records):
    sizes = {k:[] for k in KINDS}
    for record in records:
        for box in record["boxes"]:
            kind = kind_of(box["category"])
            if kind:
                a,b = box["size_m"][::2]
                sizes[kind].append((min(a,b), np.hypot(a,b)))
    return {k:[float(np.percentile(np.array(v)[:,0],5)), float(np.percentile(np.array(v)[:,1],95))]
            for k,v in sizes.items() if v}


def controls(z):
    keep = z>0
    exact = np.divide(1.,z,where=keep,out=np.zeros_like(z,dtype=float))
    altered = exact.copy()
    altered[128:384,128:384] /= 1.5
    return [depth_fit(z,inv,keep) | dict(mode=name) for name,inv in
            (("depth_exact",exact), ("depth_local",altered))]


def error_map(z,inv,keep,metrics):
    if metrics["scale"] is None:
        return np.zeros((*z.shape,3),"u1")
    fitted = metrics["scale"]*inv+metrics["shift"]
    valid = keep & (z>0) & np.isfinite(fitted) & (fitted>0)
    error = np.zeros_like(z,dtype=float)
    error[valid] = abs(1/(fitted[valid]*z[valid])-1)
    heat = cv2.applyColorMap(np.clip(error*510,0,255).astype("u1"),cv2.COLORMAP_TURBO)
    heat[~valid] = 0
    return heat


def diagnostics(path, image, layout, seg, inv, keep, objects, z, metrics):
    path.parent.mkdir(parents=True,exist_ok=True)
    overlay = cv2.cvtColor(image,cv2.COLOR_RGB2BGR)
    overlay[~keep] //= 3
    for k in CLASSES:
        ref, pred = edge(layout==k) & keep, edge(STRUCTURE[seg]==k) & keep
        overlay[ref],overlay[pred],overlay[ref&pred] = (0,150,255),(255,230,0),(255,255,255)
    for obj in objects:
        if obj["status"] == "ok":
            p,q = np.rint(obj["contact_px"]).astype("i")
            cv2.line(overlay,p,q,(50,255,30),3)
    depth = cv2.applyColorMap(cv2.normalize(inv,None,0,255,cv2.NORM_MINMAX,cv2.CV_8U),cv2.COLORMAP_INFERNO)
    mask = cv2.cvtColor(ITEM[seg].astype("u1")*255,cv2.COLOR_GRAY2BGR)
    if not cv2.imwrite(str(path),np.hstack((overlay,mask,depth,error_map(z,inv,keep,metrics)))):
        raise OSError(path)


def evaluate_group(row, seed, record, layout, z, x, outputs, out, ranges, targets=None):
    rows, objects = [], []
    masks = {mode:visible(v[1]) for mode,v in outputs.items()}
    common = np.logical_and.reduce(list(masks.values()))
    for mode,(image,seg,inv,quality) in outputs.items():
        key = dict(id=row["id"],house_id=row["house_id"],room_type=row["room_type"],seed=seed,mode=mode)
        keep = masks[mode]
        metrics = geometry(layout,z,seg,inv,keep)
        if targets is None and len(outputs)>1:
            metrics.update({"common_"+k:v for k,v in geometry(layout,z,seg,inv,common).items()})
        change = cv2.absdiff(x,image).mean()/255
        metrics.update(furniture(seg,row["room_type"],change))
        door = layout==5
        metrics["door_occlusion"] = float(ITEM[seg][door].mean()) if door.any() else None
        metrics["quality"] = float(quality)
        instances = None
        if mode=="Y" and targets is not None:
            mask,instances = targets
            union = int((mask|ITEM[seg]).sum())
            metrics["mask_iou_y"] = float((mask&ITEM[seg]).sum()/union) if union else None
        detected = measure(seg,record,row["view"],metrics,ranges,instances)
        accepted = [obj for obj in detected if obj["status"]=="ok"]
        metrics.update(measured_n=len(accepted), detected_n=sum(o["kind"] is not None for o in detected),
                       outside_n=sum(not o["inside"] for o in accepted),
                       support_crossing_n=sum(o["support_crossing"] for o in accepted),
                       out_of_range_n=sum(o.get("out_of_range",False) for o in accepted),
                       near_door_n=sum(o["door_distance_m"] is not None and o["door_distance_m"]<.4 for o in accepted))
        objects.extend(key | obj for obj in detected)
        if targets is None or mode in ("X","Y"):
            path = Path("diagnostics")/str(row["id"])/str(seed)/(mode+".png")
            diagnostics(out/path,image,layout,seg,inv,keep,detected,z,metrics)
            metrics["diagnostics"] = str(path)
        rows.append(key | metrics)
    return rows, objects


def read(path, rgb=False):
    a = cv2.imread(str(path),cv2.IMREAD_UNCHANGED)
    if a is None:
        raise FileNotFoundError(path)
    if a.shape != ((512,512,3) if rgb else (512,512)):
        raise ValueError(f"{path} {a.shape}")
    return cv2.cvtColor(a,cv2.COLOR_BGR2RGB) if rgb else a


def calibration_inputs(x,row):
    images = {"X":x, "Y":read(ROOT/row["y"],True)}
    for dx in (3,5,10,20):
        images[f"Xdx{dx}"] = cv2.copyMakeBorder(x[:,:-dx],0,0,dx,0,cv2.BORDER_REPLICATE)
    return images, (read(ROOT/row["mask_y"])>0, read(ROOT/row["instances_y"]))


def write(stream,records):
    stream.writelines(json.dumps(r,allow_nan=False)+"\n" for r in records)
    stream.flush()


def wait_images(folder, modes, seconds):
    deadline = time.monotonic() + seconds
    while not all((folder/(k+".png")).is_file() for k in modes):
        if time.monotonic() >= deadline:
            raise TimeoutError(folder)
        time.sleep(1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage")
    parser.add_argument("--wait",type=int,default=0)
    parser.add_argument("--manifest",default="validation")
    parser.add_argument("--seeds",type=int,nargs="+",default=[17])
    parser.add_argument("--modes",nargs="+",default=list("ABCD"),choices=list("ABCD"))
    a = parser.parse_args()
    calib = a.stage=="calibration"
    manifest = SYS/(("calibration" if calib else a.manifest)+".jsonl")
    rows = [json.loads(s) for s in manifest.read_text().splitlines() if s]
    if not rows or len(set(r["id"] for r in rows)) != len(rows):
        raise ValueError(manifest)
    if calib and any(Path(r["x"]).parts[0]!="train" for r in rows):
        raise ValueError("calibration requires train views")
    out = OUTPUT/a.stage
    out.mkdir(exist_ok=True,parents=True)
    frozen = OUTPUT/"calibration/ranges.json"
    if calib:
        paths = sorted({r["geometry"] for r in rows})
        ranges = reference_ranges(json.loads((ROOT/path).read_text()) for path in paths)
        frozen.write_text(json.dumps(ranges,indent=2))
    else:
        ranges = json.loads(frozen.read_text())
    from models import Models
    cv2.setNumThreads(1)
    model = Models()
    start = time.monotonic()
    with (out/"rows.partial").open("w") as results, (out/"objects.partial").open("w") as objects:
        for i,row in enumerate(rows,1):
            record = json.loads((ROOT/row["geometry"]).read_text())
            x = read(ROOT/row["x"],True)
            layout = read(ROOT/row["layout_x"])
            z = read(ROOT/row["depth_x"]).astype(float)/1000
            for seed in ([0] if calib else a.seeds):
                if calib:
                    images, targets = calibration_inputs(x,row)
                else:
                    folder = RUN/a.stage/row["id"]/str(seed)
                    wait_images(folder,a.modes,a.wait)
                    images = {k:read(folder/(k+".png"),True) for k in a.modes}
                    targets = None
                values = list(images.values())
                outputs = dict(zip(images,zip(values,*model(values),strict=True),strict=True))
                scores, spans = evaluate_group(row,seed,record,layout,z,x,outputs,out,ranges,targets)
                if calib:
                    base = {k:scores[0][k] for k in ("id","house_id","room_type","seed")}
                    scores.extend(base | r for r in controls(z))
                write(results,scores)
                write(objects,spans)
            if i==1 or i%5==0 or i==len(rows):
                print(a.stage,i,len(rows),round(time.monotonic()-start,2),flush=True)
    for name in ("rows","objects"):
        (out/(name+".partial")).replace(out/(name+".jsonl"))


if __name__=="__main__":
    main()
