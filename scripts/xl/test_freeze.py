from scripts.xl.freeze import private_sample


def test_private():
    items=[dict(id=str(k),group=str(k//2),size=[640,480],door=k%2==0,multi=False) for k in range(100)]
    sample=private_sample(items)
    assert len(sample)==30==len(set(r['group'] for r in sample))
    assert private_sample(items[::-1])==sample
