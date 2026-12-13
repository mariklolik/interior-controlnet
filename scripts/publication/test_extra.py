import numpy as np
from scripts.publication.extra import expand


def test_margin_keeps_guard_and_refusal():
    x=np.zeros((512,512),'u1')
    guard=x.copy()
    guard[:,:100]=255
    assert not expand(x,guard).any()
    x[110:360,120:360]=255
    enlarged=expand(x,guard)
    assert not enlarged[:,:100].any()
    assert enlarged.sum()>x.sum() and (enlarged>=x).all()
