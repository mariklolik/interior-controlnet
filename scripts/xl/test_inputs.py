import numpy as np
from scripts.xl.pairs import category, target
from scripts.xl.inputs import seed, instruction


def test_main():
    assert category('King-size Bed')=='bed'
    assert category('TV Stand') is None
    assert category('Footstool / Sofastool / Bed End Stool / Stool') is None
    assert 'sofa' in instruction('LivingDiningRoom')
    assert len({seed('h',0,i) for i in range(4)})==4


def test_target():
    x=np.zeros((512,512,3),'u1')
    y=x+230
    ids=np.zeros((512,512),'u2')
    ids[170:320,180:370]=1
    ids[330:375,165:380]=2
    mask,t=target(x,y,ids,[1],17)
    assert (t[ids==1]==230).all()
    assert not t[ids==2].any() and not t[~mask].any()
    assert mask.mean()>.11



def test_occlusion():
    from scripts.xl.pairs import occluded
    ids=np.zeros((100,100),'u1')
    ids[20:70,15:60]=1
    z=np.full_like(ids,3500,dtype='u2')
    assert not occluded(ids>0,z)
    z[:,:15]=2200
    assert occluded(ids>0,z)
