import numpy as np
from scripts.xl.plan import layout, blend


def test_refuse_and_protect():
    labels=np.zeros((512,512),'u1')
    depth=np.indices(labels.shape)[0].astype('f')
    assert layout(labels,depth,'sofa') is None
    labels[310:]=3
    labels[100:325,120:200]=14
    mask,guard,plan=layout(labels,depth,'sofa')
    assert not (guard&mask).any()
    assert guard[490,160]
    assert .07<mask.mean()<.42 and not mask[:,150].any()


def test_restore():
    x=np.arange(128*128*3,dtype='u1').reshape(128,128,3)
    mask=np.zeros(x.shape[:2],bool)
    mask[20:77,20:99]=True
    out=blend(x,255-x,mask)
    assert np.array_equal(out[~mask],x[~mask])
    assert np.array_equal(out[40,50],255-x[40,50])
