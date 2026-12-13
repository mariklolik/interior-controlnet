from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from scripts.editor.data import canny,scale
from scripts.xl.inputs import home,read,store,kind,instruction

cv2.setNumThreads(1)


def protect(seg):
    h,w=seg.shape
    guard=np.isin(seg,[8,14,32,38,42,49,53,58,59,95,96,121,146]).astype('u1')
    guard=cv2.dilate(guard,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(15,15)))
    _,_,boxes,_=cv2.connectedComponentsWithStats(np.isin(seg,[14,58]).astype('u1'))
    for x,y,a,b,size in boxes[1:]:
        if size<h*w*.001:
            continue
        cv2.fillConvexPoly(guard,np.int32([[x-6,y+b//2],[x+a+6,y+b//2],
                                            [x+a+w*.08,h],[x-w*.08,h]]),1)
    return guard.astype(bool)


def layout(seg,depth,obj):
    guard=protect(seg)
    floor=seg==3
    h,w=floor.shape
    edge=np.argmax(floor,axis=0)
    score=-np.inf
    best=None
    for frac in (.59,.51,.43,.35):
        width=int(w*frac)
        for cx in np.linspace(.05*w+width/2,.95*w-width/2,19).astype(int):
            a=cx-width//2
            b=a+width
            cols=np.arange(a+10,b-10)
            valid=(edge[cols]>.20*h)&(edge[cols]<.87*h)
            if valid.mean()<.65:
                continue
            xx=cols[valid]
            z=edge[xx]
            slope,off=np.polyfit(xx-cx,z,1)
            slope=float(np.clip(slope,-.42,.42))
            level=float(np.median(z-slope*(xx-cx)))+5
            back=np.array([level-slope*width*.4,level+slope*width*.4])
            reach=width*dict(sofa=.32,bed=.55,table=.4)[obj]
            top=width*dict(sofa=.46,bed=.49,table=.57)[obj]
            bottom=back+reach
            if bottom.max()>h-10 or back.min()-top<4:
                continue
            width2=width*.43
            base=np.int32([[cx-width2,back[0]+3],[cx+width2,back[1]+3],[b,bottom[1]],[a,bottom[0]]])
            fp=cv2.fillConvexPoly(np.zeros_like(seg,'u1'),base,1).astype(bool)
            if not fp.any() or floor[fp].mean()<.90 or guard[fp].any():
                continue
            hull=cv2.convexHull(np.vstack((base,base[:2]-[0,int(top)])).astype('i'))
            body=cv2.fillConvexPoly(np.zeros_like(seg,'u1'),hull,1).astype(bool)
            if guard[body].mean()>.095:
                continue
            wall=(seg==0)[body&~fp].mean()
            trend=float(depth[fp].mean()-depth[body&~fp].mean())
            value=frac+.16*wall-abs(cx/w-.5)*.09-.1*(trend<-8)-.3*guard[body].mean()
            if value>score:
                score=value
                mask=cv2.dilate(body.astype('u1'),cv2.getStructuringElement(2,(23,23))).astype(bool)&~guard
                plan=dict(base=base.tolist(),top_px=top,slope=slope,width=width,
                          uncertain=bool(trend<-8 or wall<.2),depth_delta=trend)
                best=(mask,guard,plan)
    return best


def blend(x,raw,mask):
    alpha=np.minimum(cv2.distanceTransform(mask.astype('u1'),cv2.DIST_L2,5)/7,1)[...,None]
    result=(x*(1-alpha)+raw*alpha).round().astype('u1')
    assert np.array_equal(result[~mask],x[~mask])
    return result


class Features:
    def __init__(self):
        from transformers import (CLIPTokenizer,OneFormerProcessor,OneFormerImageProcessor,
                                  OneFormerForUniversalSegmentation,DPTImageProcessor,DPTForDepthEstimation)
        import json
        root=Path('weights/segment')
        cfg=json.loads((root/'preprocessor_config.json').read_text())
        cfg['repo_path']=str(root)
        for key in ('_max_size','reduce_labels'):
            cfg.pop(key,None)
        self.processor=OneFormerProcessor(OneFormerImageProcessor(**cfg),CLIPTokenizer.from_pretrained(root))
        self.model=OneFormerForUniversalSegmentation.from_pretrained(root).eval().cuda()
        self.transform=DPTImageProcessor.from_pretrained('weights/dpt')
        self.net=DPTForDepthEstimation.from_pretrained('weights/dpt').eval().cuda()

    def __call__(self,x):
        import torch
        with torch.no_grad():
            inputs=self.processor(images=[x],task_inputs=['semantic'],return_tensors='pt')
            out=self.model(**inputs.to('cuda'))
            seg=self.processor.post_process_semantic_segmentation(out,target_sizes=[x.shape[:2]])[0]
            raw=self.net(self.transform(images=x,return_tensors='pt').pixel_values.cuda()).predicted_depth
            dep=torch.nn.functional.interpolate(raw[:,None],x.shape[:2],mode='bicubic',align_corners=False)
            return seg.byte().cpu().numpy(),scale(dep[0,0].cpu().numpy())


def process(row,feat,root):
    x=np.array(Image.open(row['x']).convert('RGB'))
    h,w=x.shape[:2]
    segment,depth=feat(x)
    obj=kind(row['room_type'])
    best=layout(segment,depth,obj)
    folder=root/'features'/row['id']
    folder.mkdir(exist_ok=True,parents=True)
    guard=protect(segment)
    if best:
        mask,guard,plan=best
    else:
        mask=np.zeros_like(guard)
        plan={}
    wide=np.indices((h,w))[0]>=int(.455*h)
    edges=canny(x)
    clean=edges.copy()
    clean[mask|((segment==3)&(cv2.erode((segment==3).astype('u1'),np.ones((9,9),'u1'))>0))]=0
    modified=depth.copy()
    if best:
        modified[mask]=np.maximum(depth[mask],np.percentile(depth[mask],85))
    overlay=x.copy()
    overlay[guard]=[210,55,50]
    overlay[mask]=[0,190,157]
    overlay=cv2.addWeighted(x,.55,overlay,.45,0)
    if best:
        cv2.polylines(overlay,[np.int32(plan['base'])],True,(255,255,255),2)
    result=dict(row,prompt=instruction(row['room_type']),plan=plan,area=float(mask.mean()),
                reason='' if best else 'no_safe_footprint')
    for key,value in dict(mask=mask,protected=guard,wide=wide,depth=depth,canny=edges,clean=clean,
                          volume=modified,overlay=overlay,segment=segment).items():
        path=folder/(key+'.png')
        Image.fromarray(value.astype('u1')*255 if value.dtype==bool else value).save(path)
        result[key]=str(path)
    return result


if __name__=='__main__':
    import sys
    model=Features()
    for part in sys.argv[1:]:
        src=home/(part+'.jsonl')
        if part=='test':
            from scripts.xl.inputs import blind
            inputs=[blind(r,home) for r in read(src)]
        else:
            inputs=read(src)
        assert all(set(r)==set(['x','room_type','id','house_id','view']) for r in inputs)
        rows=[process(r,model,home) for r in inputs]
        store(home/(part+'_plans.jsonl'),rows)
        print(part,len(rows),sum(not r['reason'] for r in rows))
