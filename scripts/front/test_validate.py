import numpy as np
from validate import floor_error, compare


def test_floor():
    c = dict(camera_to_world=np.diag([1,-1,-1]),eye=[0,1.5,0],cx=1,cy=1,fx=2)
    d = np.zeros((3,3), 'u2')
    d[-1] = 3000
    assert floor_error(c,d,d>0,0) < .001
    assert floor_error(c,d,d>0,.1) > .09


def test_background():
    d = np.array([3,5,0,9])
    m = np.array([False,True,False,False])
    assert compare(d,np.array([4,3,0,9]),m) == (1,0)
    assert compare(d,np.array([3,3,9,0]),m) == (0,2)
