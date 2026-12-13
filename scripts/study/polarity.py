import cv2
import numpy as np
import torch
from scipy.stats import spearmanr
from scripts.editor.model import Editor
from scripts.editor.data import rgb,canny
from scripts.study.design import data,system,read


with torch.no_grad():
    editor=Editor(False)
    rho=[]
    for row in read(system/'calibration.jsonl')[::6]:
        x=rgb(data/row['x'])
        assert np.array_equal(canny(x), cv2.imread(str(data/row['canny_x']),-1))
        z=cv2.imread(str(data/row['depth_x']),-1)
        valid=z>0
        pred=editor.depth(x)
        assert pred.shape==z.shape and pred.max()==255 and pred.min()==0
        rho.append(float(spearmanr(pred[valid][::19],1./z[valid][::19]).statistic))
    print(len(rho),float(np.median(rho)),min(rho))
    assert np.median(rho)>0
