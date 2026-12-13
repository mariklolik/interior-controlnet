from build import phases, scenes, layout_key, index_rows
from collections import Counter


def test_split():
    assert [(s, n, v, f) for s, n, v, f in phases] == [
        ('train',1000,3,None),('validation',100,2,None),('test',100,2,None),
        ('train',100,3,None),('test_openings',100,1,'window'),('test_openings',100,1,'door')]
    assert sum(n*v for _,n,v,_ in phases)==3900
    assert Counter({s:sum(n for a,n,_,_ in phases if a==s) for s,*_ in phases})['train']==1100


def test_scenes():
    names=['3D-FRONT/b.json','__MACOSX/3D-FRONT/a.json','3D-FRONT/a.json','3D-FRONT/']
    assert scenes(names)==scenes(names[::-1])
    assert len(scenes(names))==2


def test_layout():
    boxes=[dict(jid=str(j),center_m=[j,0,1]) for j in range(3)]
    moved=[dict(jid=str(j),center_m=[j+10,1,7]) for j in reversed(range(3))]
    assert layout_key(boxes)==layout_key(moved)
    moved[0]['center_m'][0]+=1
    assert layout_key(boxes)!=layout_key(moved)


def test_rows():
    r=dict(room_id='Bedroom-1',room_type='Bedroom',house_id='h',frames=[dict(view=0,files={'x':'0_x.png'},mask_fraction=0.1)])
    row,=index_rows('test_openings',r,'door')
    assert row['x']=='test_openings/h/0_x.png'
    assert row['focus']=='door' and row['id']=='h_0'


def test_cursor():
    from build import remaining
    old=[dict(source='a',phase=0,error='no_views'),dict(source='b',phase=0)]
    assert list(remaining(['a','b','c'],old,1))==['c']
    assert list(remaining(['a','b','c'],old,4))==['a','c']
