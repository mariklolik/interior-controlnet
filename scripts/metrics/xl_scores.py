import cv2
import numpy as np

from scores import ITEM, STRUCTURE, boundaries, disk, fit_region


def mean(values,mask):
    return float(values[mask].mean()) if mask.any() else None


def metric_depth(z,pred,keep):
    out = dict(scale=None,absrel=None,depth_coverage=None)
    if z is None:
        return out
    valid = np.isfinite(z) & (z>0) & keep
    fit = fit_region(z.shape)
    valid_pred = np.isfinite(pred) & (pred>0)
    train = fit & valid & valid_pred
    test = ~fit & valid & valid_pred
    n = int((~fit & valid).sum())
    out.update(depth_coverage=float(test.sum()/max(n,1)),depth_missing=int(n-test.sum()),
               fit_n=int(train.sum()),eval_n=int(test.sum()),depth_visible=float(valid.sum()/max((z>0).sum(),1)))
    if train.sum()>=128 and test.sum()>=128:
        scale = np.median(z[train]/pred[train])
        out.update(scale=float(scale),absrel=float(np.abs(pred[test]*scale/z[test]-1).mean()))
    return out


def seam(x,y,mask):
    delta = y.astype("i2")-x
    values = [np.abs(np.diff(delta,axis=k)[np.diff(mask,axis=k)]) for k in (0,1)]
    n = sum(v.size for v in values)
    return float(sum(v.sum() for v in values)/n/255) if n else None


def detect(x,y,seg,protected,room):
    ids = [7] if "Bedroom" in room else [15,19] if room=="DiningRoom" else [23,30]
    changed = cv2.absdiff(x,y).sum(2)>36
    target = np.isin(seg,ids)
    fraction = float((target&changed).mean())
    obj = ITEM[seg]
    overlap = int((obj & protected & changed).sum())
    out = dict(furnished=int(fraction>=.02),relevant_fraction=fraction,object_fraction=float(obj.mean()),
               protected_overlap=overlap,empty=int((changed&obj).mean()<.02),
               contact=0,cropped=0,block=0,fusion=0)
    n,labels,stats,_ = cv2.connectedComponentsWithStats(target.astype("u1"))
    if n==1:
        return out
    i = stats[1:,4].argmax()+1
    a,b,w,h,area = map(int,stats[i])
    part = labels==i
    cropped = min(a,b,seg.shape[1]-a-w,seg.shape[0]-b-h)<=1
    cols = np.where(part.any(0))[0]
    rows = len(part)-1-part[::-1,cols].argmax(0)
    below = np.minimum(rows+2,len(part)-1)
    touch = np.isin(seg[below,cols],[3,28]) & (rows>b+.45*h)
    gray = cv2.cvtColor(y,cv2.COLOR_RGB2GRAY)
    interior = cv2.erode(part.astype("u1"),disk(2))>0
    texture = mean(np.abs(cv2.Laplacian(gray,cv2.CV_32F)),interior)
    block = area/(w*h)>.84 and texture is not None and texture<2
    rim = (cv2.dilate(part.astype("u1"),disk(1))>0) & ~part
    near = rim & np.isin(seg,[7,15,19,23,30,33,64])
    fusion = near.sum()>.1*rim.sum() and near.any() and np.abs(cv2.Laplacian(gray,cv2.CV_32F))[near].mean()<4
    return out | dict(contact=int(touch.mean()>=.05),cropped=int(cropped),block=int(block),
                      fusion=int(fusion),texture=texture)


def background(source,p,z,keep,mask):
    out = boundaries(STRUCTURE[source],STRUCTURE[p.seg],keep) | metric_depth(z,p.z,keep)
    out["depth_scale"] = out.pop("scale")
    inside = keep & mask
    out.update(lpips=mean(p.lp,keep),inside_lpips=mean(p.lp,inside),inside_visible=mean(keep,mask),
               visible_loss=float(1-keep.mean()),inside_area=float(inside.mean()))
    if z is not None:
        d = metric_depth(z,p.z,inside)
        out["inside_absrel"] = d["absrel"]
        out["inside_depth_coverage"] = d["depth_coverage"]
    return out


def passed(row,reliable):
    return int(row["furnished"] and not row["protected_overlap"]
               and (not reliable["bf1"] or row["bf1"] is not None and row["bf1"]>=.85)
               and (not reliable["absrel"] or row["absrel"] is not None and row["absrel"]<=.10))
