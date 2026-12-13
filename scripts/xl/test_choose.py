from scripts.xl.choose import checkpoint_rank, grid_rank, folds


def test_select():
    def case(s,f,d):
        return dict(success=s,furnished=f,absrel=d,bf1=.7)
    assert checkpoint_rank([case(1,1,.08)])>checkpoint_rank([case(0,0,.07)])
    assert checkpoint_rank([case(1,1,.07)])>checkpoint_rank([case(1,1,.09)])
    assert grid_rank([dict(case(1,1,.08),mode=m) for m in 'BCD'])[0]==1
    assert len(set(folds([{'house_id':i} for i in range(20)]).values()))==5
