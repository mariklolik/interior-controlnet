import numpy as np
from preview import color_depth


def test_depth():
    img=color_depth(np.array([[0,500,5000]],dtype='u2'))
    assert img[0,0].tolist()==[255,0,255]
    assert not np.array_equal(img[0,1],img[0,2])
