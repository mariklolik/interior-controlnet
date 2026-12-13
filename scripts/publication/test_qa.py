import pytest
from scripts.publication.qa import rate


def test_rate():
    d=dict(object='correct',floor='yes',shape='yes',architecture='yes',passage='yes',shadow='yes',detail='yes')
    assert rate(d)
    for k in ('floor','shape','architecture','passage','object'):
        assert not rate(dict(d,**{k:'uncertain'}))
