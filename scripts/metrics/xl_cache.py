import json
import time
from pathlib import Path

import cv2
import numpy as np


DATA = Path("data/front_v2/independent01")
CAL = Path("reports/xl01/_system/calibration")


def perturb(x,y):
    images = {"X":x, "Y":y}
    for d in (3,5,10,20):
        images[f"Xdx{d}"] = cv2.copyMakeBorder(x[:,:-d],0,0,d,0,cv2.BORDER_REPLICATE)
    images["block"] = x.copy()
    images["block"][269:421,105:407] = (45,48,54)
    return images


def calibration():
    path = Path("runs/main/_system/calibration.jsonl")
    rows = [json.loads(s) for s in path.read_text().splitlines()]
    assert len(rows)==120 and len({r["house_id"] for r in rows})==40
    assert all(Path(r["x"]).parts[0]=="train" for r in rows)
    return rows


def main():
    from evaluate import read
    from xl_models import Predict
    import torch
    cv2.setNumThreads(1)
    model = Predict()
    start = time.monotonic()
    cache = CAL/"predictions"
    cache.mkdir(exist_ok=True)
    for i,r in enumerate(calibration(),1):
        path = cache/(r["id"]+".npz")
        if path.exists():
            continue
        x,y = [read(DATA/r[k],True) for k in ("x","y")]
        images = perturb(x,y)
        predictions = model(x,list(images.values()))
        tmp = path.with_suffix(".tmp.npz")
        np.savez(tmp,modes=list(images),**{k:np.stack(v) for k,v in zip(predictions[0]._fields,zip(*predictions))})
        tmp.replace(path)
        if i==1 or i%10==0:
            print(i,round(time.monotonic()-start,2),torch.cuda.max_memory_allocated()//2**20,flush=True)


if __name__=="__main__":
    main()
