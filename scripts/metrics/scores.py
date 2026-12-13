from functools import lru_cache

import cv2
import numpy as np


CLASSES = {1:"floor", 2:"wall", 4:"window", 5:"door"}
STRUCTURE = np.zeros(150, "u1")
STRUCTURE[[3,0,5,8,14,58]] = [1,2,3,4,5,5]
ITEM = np.zeros(150, bool)
ITEM[[7,10,12,15,17,18,19,22,23,24,27,28,30,31,33,35,36,37,38,39,40,41,44,45,47,50,
      55,56,57,62,63,64,65,66,67,69,70,71,73,74,75,77,81,82,85,89,92,97,98,99,100,
      107,108,110,112,115,117,118,124,125,129,130,131,132,134,135,138,139,141,142,143,148]] = True


def disk(radius):
    axis = np.arange(-radius, radius+1)**2
    return (axis[:,None]+axis <= radius**2).astype("u1")


def visible(seg):
    return cv2.dilate(ITEM[seg].astype("u1"), disk(6)) == 0


def edge(mask):
    return mask & (cv2.erode(mask.astype("u1"), disk(1)) == 0)


def boundaries(layout, predicted, keep):
    result = {"visible": float(keep.mean())}
    scores = []
    for k,name in CLASSES.items():
        ref = edge(layout == k)
        target = ref & keep
        pred = edge(predicted == k) & keep
        n, m = int(target.sum()), int(pred.sum())
        precision = recall = f1 = None
        if n and m:
            status = "visible"
            precision = float(cv2.dilate(target.astype("u1"), disk(5))[pred].mean())
            recall = float(cv2.dilate(pred.astype("u1"), disk(5))[target].mean())
            f1 = 2*precision*recall/(precision+recall) if precision+recall else 0.
        elif n:
            status = "missing"
            precision = recall = f1 = 0.
        elif ref.any():
            status = "hidden"
        elif m:
            status = "extra"
            precision = recall = f1 = 0.
        else:
            status = "absent"
        if f1 is not None:
            scores.append(f1)
        fields = dict(status=status, precision=precision, recall=recall, f1=f1, ref_px=int(ref.sum()),
                      visible_px=n, pred_px=m, extra_px=m if not n else 0)
        result.update({f"{name}_{field}":v for field,v in fields.items()})
    present = [result[f"{k}_f1"] for k in CLASSES.values() if result[f"{k}_visible_px"]]
    return result | dict(bf1=float(np.mean(scores)) if scores else None,
                         bf1_present=float(np.mean(present)) if present else None)


@lru_cache(maxsize=4)
def fit_region(shape):
    y,x = np.indices(shape)
    return ((x//16 + y//16) % 2 == 0)


def depth_fit(z, pred, keep):
    valid = keep & (z>0) & np.isfinite(z)
    fit = valid & fit_region(z.shape)
    test = valid & ~fit
    usable = fit & np.isfinite(pred)
    out = dict(fit_n=int(fit.sum()), eval_n=int(test.sum()), depth_coverage=0., absrel=None,
               scale=None, shift=None, depth_status="insufficient", depth_missing=int(test.sum()),
               depth_visible=float(valid.sum()/max(1,(z>0).sum())))
    if usable.sum() < 128 or test.sum() < 128:
        return out
    stride = max(1, int(usable.sum()//4096))
    x = pred[usable][::stride].astype(float)
    y = 1/z[usable][::stride].astype(float)
    design = np.column_stack((x, np.ones_like(x)))
    w = np.ones_like(x)
    for _ in range(8):
        (a,b), _, rank, _ = np.linalg.lstsq(design*w[:,None], y*w, rcond=None)
        if rank < 2:
            return out | dict(depth_status="degenerate")
        err = abs(a*x+b-y)
        w = np.sqrt(np.minimum(1, 2*np.median(err)/np.maximum(err,1e-8)).clip(1e-6))
    if a <= 0:
        return out | dict(depth_status="nonpositive_scale")
    inv = a*pred[test]+b
    good = np.isfinite(inv) & (inv>0)
    if not good.any():
        return out | dict(depth_status="invalid_fit")
    err = np.abs(1/(inv[good].astype(float)*z[test][good])-1)
    return out | dict(depth_status="ok", scale=float(a), shift=float(b), absrel=float(err.mean()),
                      depth_coverage=float(good.mean()), depth_missing=int((~good).sum()))


def furniture(seg, room, change):
    if "Bedroom" in room:
        ids = [7]
    elif room == "DiningRoom":
        ids = [15,19]
    elif room == "LivingDiningRoom":
        ids = [15,19,23,30]
    else:
        ids = [23,30]
    relevant = np.isin(seg, ids)
    copy = bool(change < .01)
    return dict(copy=copy, change=float(change), furnished=bool(not copy and relevant.mean() >= .025),
                relevant_fraction=float(relevant.mean()), object_fraction=float(ITEM[seg].mean()))


def geometry(layout, depth, seg, inv, keep):
    return boundaries(layout, STRUCTURE[seg], keep) | depth_fit(depth, inv, keep)
