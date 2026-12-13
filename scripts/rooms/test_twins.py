import cv2
import numpy as np
from twins import compare,representatives


def test_same_frame():
    image=np.random.default_rng(42).integers(0,255,(480,640),dtype=np.uint8)
    softer=cv2.GaussianBlur(image,(3,3),.4)
    assert compare(image,softer)['relation']=='same'
    assert compare(image,np.flipud(image))['relation']=='different'


def test_groups():
    pairs=[('a','b'),('c','d'),('b','c')]
    winners=representatives(pairs,{'a':2,'b':5,'c':3,'d':1})
    assert winners=={'a':'b','c':'b','d':'b'}
    assert representatives([],{'a':1})=={}
