import numpy as np
from scripts.rooms.transfer import measure


def test_transfer():
    layout=np.zeros((80,100),'u1')
    layout[40:]=3
    x=np.zeros((*layout.shape,3),'u1')
    d=np.arange(layout.size,dtype='f').reshape(layout.shape)
    sofa=layout.copy()
    sofa[45:65,20:65]=23
    rows=measure([x,x,x+30,x,x],[layout,layout,sofa,layout,layout],
                 [d,d,d*2+10,d,-d],[4.]*5)
    assert list(rows)==list('ABCD')
    assert not rows['A']['furnished'] and rows['B']['furnished']
    assert rows['A']['bf1']==1 and rows['B']['visible']<1
    assert rows['B']['rho']>.999 and rows['D']['rho']<-.999
    assert rows['A']['common_visible']==rows['B']['visible']
