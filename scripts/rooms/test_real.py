import numpy as np
from PIL import Image
import pytest

from scripts.rooms.real import prepare, restore, agreed


@pytest.mark.parametrize('size',[(640,480),(480,640),(511,511),(583,434)])
def test_restore(size):
    im=Image.new('RGB',size,'blue')
    im.paste('red',(0,0,20,20))
    im.paste('green',(size[0]-20,size[1]-20,*size))
    x,box=prepare(im)
    assert x.shape==(512,512,3)
    assert np.array_equal(x[0,0],x[box[1],box[0]])
    restored=restore(x,box,size)
    assert restored.size==size
    for p in [(0,0),(size[0]-1,size[1]-1)]:
        assert restored.getpixel(p)==im.getpixel(p)


def test_agreement():
    row=dict(status='accept',input_sha256='1')
    assert agreed(row,row)
    for k,v in [('status','review'),('input_sha256','2'),('status','reject')]:
        assert not agreed(row,{**row,k:v})
