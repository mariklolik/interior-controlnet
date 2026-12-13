import numpy as np
from scripts.publication.overlay import relative


def test_unknown():
    z=np.array([[0,1],[2,4]])
    d=relative(z,np.ones_like(z),2,np.array([[1,1],[1,0]],bool))
    assert np.isnan(d[0,0]) and np.isnan(d[1,1]) and d[0,1]==1 and d[1,0]==0
