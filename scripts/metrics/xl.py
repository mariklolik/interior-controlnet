import argparse
import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image,ImageOps

sys.path.insert(0,str(Path(__file__).resolve().parent))
from scores import ITEM,STRUCTURE,boundaries,visible
from xl_cache import DATA,CAL
from xl_dimensions import dimensions
from xl_scores import background,detect,mean,passed,seam


HOME = Path("data/xl01")
KEYS = ("id","house_id","mode","repeat","seed","room_type","view","split")
MAIN = ("absrel","bf1","quality","visible","depth_coverage","lpips","inside_lpips","inside_visible","seam")


def load(path):
    return [json.loads(s) for s in path.read_text().splitlines() if s]


@lru_cache(maxsize=3)
def index(test):
    paths = [HOME/"test.jsonl"] if test else [DATA/"validation.jsonl",HOME/"pool.jsonl",HOME/"calibration.jsonl"]
    return {r["id"]:r for path in paths for r in load(path)}


def read(path,rgb=True):
    with Image.open(path) as im:
        a = np.array(ImageOps.exif_transpose(im).convert("RGB" if rgb else "L"))
    if not rgb and not ((a==0)|(a==255)).all():
        raise ValueError("mask must be binary")
    return a if rgb else a>0


def save(out,name,rows):
    for suffix in ("jsonl","csv"):
        path = out/(name+"."+suffix)
        tmp = path.with_suffix(".partial")
        with tmp.open("w",newline="") as f:
            if suffix=="jsonl":
                f.writelines(json.dumps(r,allow_nan=False)+"\n" for r in rows)
            else:
                fields = dict.fromkeys(k for r in rows for k in r)
                writer = csv.DictWriter(f,fieldnames=fields)
                writer.writeheader()
                writer.writerows(rows)
        tmp.replace(path)


def context(task):
    if task["split"]=="real":
        return None,None,None
    test = task["split"]=="test"
    root = HOME if test else DATA
    row = index(test)[task["id"]]
    if row["house_id"]!=task["house_id"] or row["view"]!=task["view"]:
        raise ValueError("mismatched source")
    z = cv2.imread(str(root/row["depth_x"]),-1).astype("f")/1000
    gt = cv2.imread(str(root/row["layout_x"]),-1)
    return z,gt,json.loads((root/row["geometry"]).read_text())


def resize(a,size):
    if a.shape[:2]==size:
        return a
    if a.ndim==2:
        return cv2.resize(a.astype("u1"),size[::-1],interpolation=cv2.INTER_NEAREST)>0
    return cv2.resize(a,size[::-1],interpolation=cv2.INTER_AREA)


def key(row):
    return row["id"],row["repeat"],row["seed"],row["mode"]


class Evaluator:
    def __init__(self):
        cv2.setNumThreads(1)
        self.model = None
        self.cache = {}
        self.reliable = json.loads((CAL/"reliable.json").read_text())
        self.train = json.loads((CAL/"ranges.json").read_text())

    def predict(self,x,values):
        if self.model is None:
            from xl_models import Predict
            self.model = Predict()
        sha = hashlib.sha256(x.tobytes()).digest()
        if sha not in self.cache:
            self.cache[sha] = self.model(x,[x])[0].seg.copy()
        batches = [self.model(x,values[i:i+6]) for i in range(0,len(values),6)]
        return self.cache[sha],[p for batch in batches for p in batch]

    def group(self,tasks):
        first = tasks[0]
        real = first["split"]=="real"
        z,gt,record = context(first)
        original = read(first["x"])
        shape = original.shape[:2]
        size = tuple(round(v*512/max(shape)) for v in shape)
        x = resize(original,size)
        images,masks,guards,exterior = {},{},{},{}
        for task in tasks:
            m = task["mode"]
            if task["x"]!=first["x"] or task["split"]!=first["split"]:
                raise ValueError("group has inconsistent inputs")
            mask,guard = [read(task[k],False) for k in ("mask","protected")]
            if mask.shape!=shape or guard.shape!=shape:
                raise ValueError("inconsistent mask")
            masks[m],guards[m] = resize(mask,size),resize(guard,size)
            for name in ("output","raw"):
                y = read(task[name])
                if y.shape!=original.shape:
                    raise ValueError("inconsistent output size")
                exterior[m,name] = int(np.any(y!=original,axis=2)[~mask].sum())
                images[m,name] = resize(y,size)
        source,values = self.predict(x,list(images.values()))
        predictions = dict(zip(images,values,strict=True))
        keeps = {k:visible(p.seg) for k,p in predictions.items()}
        common = {}
        if set("ABCD")<=set(masks):
            for name in ("output","raw"):
                common[name] = np.logical_and.reduce([keeps[m,name] for m in "ABCD"])
        for task in tasks:
            m = task["mode"]
            mask,guard = masks[m],guards[m]
            row = task | dict(mask_area=float(mask.mean()),mask_protected=int((mask&guard).sum()),
                              protected_fraction=float(guard.mean()))
            objs = []
            for name,prefix in (("output",""),("raw","raw_")):
                image,p,keep = images[m,name],predictions[m,name],keeps[m,name]
                metrics = background(source,p,z,keep,mask)
                metrics.update(detect(x,image,p.seg,guard,task["room_type"]))
                metrics.update(outside_equal=int(not exterior[m,name]),outside_changed_px=exterior[m,name],
                               seam=seam(x,image,mask),quality=float(p.quality),
                               door_occlusion=mean(ITEM[p.seg],STRUCTURE[source]==5),
                               window_occlusion=mean(ITEM[p.seg],STRUCTURE[source]==4))
                metrics["success"] = passed(metrics,self.reliable if not real else dict(bf1=False,absrel=False))
                if m in ("A","B","C","D") and name in common:
                    shared = background(source,p,z,common[name],mask)
                    metrics.update({"common_"+k:v for k,v in shared.items()})
                if not real:
                    metrics["gt_bf1"] = boundaries(gt,STRUCTURE[p.seg],keep)["bf1"]
                    if not prefix:
                        metrics.update(floor_area_m2=record["floor_area_m2"],
                                       has_window=int((gt==4).any()),has_door=int((gt==5).any()))
                        objects = dimensions(p.seg,record,task["view"],metrics,self.train)
                        objs = [{k:task[k] for k in KEYS} | obj for obj in objects]
                        good = [obj for obj in objs if obj["status"]=="ok"]
                        metrics.update(measured_n=len(good),outside_n=sum(not o["inside_conservative"] for o in good),
                                       crossing_n=sum(o["support_crossing"] for o in good),
                                       near_door_n=sum(o["door_distance_m"] is not None and o["door_distance_m"]<.8 for o in good))
                row.update({prefix+k:v for k,v in metrics.items()})
            yield row,objs

    def run(self,tasks,out=None):
        if isinstance(tasks,(str,Path)):
            path = Path(tasks)
            out = out or path.parent/"metrics"
            tasks = load(path)
        out = Path(out)
        out.mkdir(exist_ok=True,parents=True)
        ordered,objects = self.evaluate(tasks)
        save(out,"objects",objects)
        save(out,"rows",ordered)
        return ordered

    def evaluate(self,tasks,verbose=True):
        if not tasks or len({key(t) for t in tasks})!=len(tasks):
            raise ValueError("expected unique nonempty task set")
        groups,results,objects = defaultdict(list),{},[]
        for task in tasks:
            if task["status"]=="ok":
                groups[key(task)[:3]].append(task)
            elif task["status"] in ("refusal","error"):
                results[key(task)] = task | dict.fromkeys(MAIN) | dict(success=0,furnished=0)
            else:
                raise ValueError("unfinished task")
        start = time.monotonic()
        for i,group in enumerate(groups.values(),1):
            for row,objs in self.group(group):
                objects.extend(objs)
                results[key(row)] = row
            if verbose and (i==1 or i%10==0 or i==len(groups)):
                print("metric groups",i,len(groups),round(time.monotonic()-start,2),flush=True)
        ordered = [results[key(task)] for task in tasks]
        return ordered,objects


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tasks",type=Path)
    parser.add_argument("--out",type=Path)
    args = parser.parse_args()
    Evaluator().run(args.tasks,args.out)
