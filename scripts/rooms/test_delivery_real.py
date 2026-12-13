from scripts.rooms.delivery import select, compose
from PIL import Image


def test_select():
    def case(i,b,fraction,ok=True):
        return dict(id=i,mode='A',furnished=ok,bf1_present=b,source_fraction=fraction,rho=.8,visible=.8)
    rows=[case('empty',1,0,False),case('existing',1,.1),case('a',.6,0),case('b',.7,0)]
    assert select(rows)['id']=='b'


def test_one_room(tmp_path):
    im=Image.new('RGB',(480,640),'red')
    path=tmp_path/'test.png'
    im.save(path)
    preview=compose([[path]*5])
    assert preview.width>preview.height and preview.width>=1600
