import json
import sys
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch
from transformers import (AutoImageProcessor, AutoModelForDepthEstimation, AutoProcessor,
                          CLIPTokenizer, OneFormerForUniversalSegmentation, OneFormerImageProcessor,
                          OneFormerProcessor, SiglipModel)


CAL = Path("reports/xl01/_system/calibration")
WEIGHTS = CAL/"weights"
PROMPTS = ["a real photograph of a room interior", "a computer generated 3D render of a room interior"]


class Prediction(NamedTuple):
    seg: np.ndarray
    z: np.ndarray
    lp: np.ndarray
    quality: float


class Predict:
    def __init__(self):
        sys.path.insert(0,str(WEIGHTS/"vendor"))
        import lpips
        folder = Path("weights/segment")
        cfg = json.loads((folder/"preprocessor_config.json").read_text())
        cfg["repo_path"] = str(folder)
        for key in ("_max_size","reduce_labels"):
            cfg.pop(key,None)
        self.processor = OneFormerProcessor(OneFormerImageProcessor(**cfg), CLIPTokenizer.from_pretrained(folder))
        self.model = OneFormerForUniversalSegmentation.from_pretrained(folder).eval().cuda()
        labels = self.model.config.id2label
        assert [labels[i].strip() for i in [3,0,8,14,7,15,19,23,30]] == [
            "floor","wall","window","door","bed","table","chair","sofa","armchair"]
        self.zp = AutoImageProcessor.from_pretrained(WEIGHTS/"zoe",use_fast=False)
        self.zoe = AutoModelForDepthEstimation.from_pretrained(WEIGHTS/"zoe").eval().cuda()
        self.sp = AutoProcessor.from_pretrained(WEIGHTS/"siglip",use_fast=False)
        self.sig = SiglipModel.from_pretrained(WEIGHTS/"siglip").eval().cuda()
        self.lp = lpips.LPIPS(net="alex",spatial=True,verbose=False).eval().cuda()

    @torch.inference_mode()
    def __call__(self,x,images):
        sizes = [im.shape[:2] for im in images]
        inp = self.processor(images=images,task_inputs=["semantic"]*len(images),return_tensors="pt")
        raw = self.model(**inp.to("cuda"))
        seg = self.processor.post_process_semantic_segmentation(raw,target_sizes=sizes)
        pred = self.zoe(**self.zp(images=images,return_tensors="pt").to("cuda"))
        z = self.zp.post_process_depth_estimation(pred,source_sizes=sizes)
        inp = self.sp(text=PROMPTS,images=images,padding="max_length",return_tensors="pt")
        quality = self.sig(**inp.to("cuda")).logits_per_image
        scores = (quality[:,0]-quality[:,1]).cpu().tolist()
        pairs = torch.as_tensor(np.stack([x,*images]),device="cuda").permute(0,3,1,2).float()/127.5-1
        maps = self.lp(pairs[:1],pairs[1:])[:,0].cpu().numpy()
        labels = torch.stack(seg).byte().cpu().numpy()
        depths = torch.stack([p["predicted_depth"] for p in z]).cpu().numpy()
        return [Prediction(*row) for row in zip(labels,depths,maps,scores,strict=True)]
