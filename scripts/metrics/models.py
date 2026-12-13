import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import (AutoImageProcessor, AutoModelForDepthEstimation, CLIPTokenizer,
                          CLIPVisionModelWithProjection, OneFormerForUniversalSegmentation,
                          OneFormerImageProcessor, OneFormerProcessor)


class Models:
    def __init__(self):
        segment = Path("weights/segment")
        cfg = json.loads((segment / "preprocessor_config.json").read_text())
        cfg["repo_path"] = str(segment)
        for key in ("_max_size", "reduce_labels"):
            cfg.pop(key, None)
        self.processor = OneFormerProcessor(OneFormerImageProcessor(**cfg), CLIPTokenizer.from_pretrained(segment))
        self.model = OneFormerForUniversalSegmentation.from_pretrained(segment).eval().cuda()
        labels = self.model.config.id2label
        expected = {0:"wall", 3:"floor", 5:"ceiling", 7:"bed", 8:"window", 14:"door",
                    15:"table", 23:"sofa", 33:"desk", 64:"coffee table"}
        if any(labels[k].strip() != v for k,v in expected.items()) or len(labels) != 150:
            raise ValueError(labels)
        if any(self.processor.image_processor.metadata[str(k)] != v for k,v in labels.items()):
            raise ValueError("ADE20K labels differ from segmentation metadata")
        self.depth_processor = AutoImageProcessor.from_pretrained("weights/estimate", use_fast=False)
        self.depth = AutoModelForDepthEstimation.from_pretrained("weights/estimate").eval().cuda()
        self.clip_processor = AutoImageProcessor.from_pretrained("weights/quality", use_fast=False)
        self.clip = CLIPVisionModelWithProjection.from_pretrained("weights/quality").eval().cuda()
        self.head = torch.load("weights/quality/aesthetic-model.pth", map_location="cuda", weights_only=True)

    @torch.inference_mode()
    def __call__(self, images):
        sizes = [i.shape[:2] for i in images]
        inputs = self.processor(images=images, task_inputs=["semantic"]*len(images), return_tensors="pt")
        outputs = self.model(**inputs.to("cuda"))
        seg = self.processor.post_process_semantic_segmentation(outputs, target_sizes=sizes)
        raw = self.depth(**self.depth_processor(images=images, return_tensors="pt").to("cuda"))
        inv = F.interpolate(raw.predicted_depth[:, None], size=sizes[0], mode="bicubic", align_corners=False)
        features = self.clip(**self.clip_processor(images=images, return_tensors="pt").to("cuda"))
        q = F.normalize(features.image_embeds)
        for k in (0,2,4,6,7):
            q = F.linear(q, self.head[f"layers.{k}.weight"], self.head[f"layers.{k}.bias"])
        return torch.stack(seg).byte().cpu().numpy(), inv[:,0].cpu().numpy(), q[:,0].cpu().numpy()
