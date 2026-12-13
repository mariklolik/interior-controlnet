import pytest
from integrity import verify_set


def test_integrity():
    rows=[dict(id='x',mode=m,seed=17) for m in 'ABCD']
    verify_set(rows,['x'],[17],'ABCD')
    for bad in [rows[:-1],rows+rows[:1],rows[:-1]+[rows[0]]]:
        with pytest.raises(ValueError):
            verify_set(bad,['x'],[17],'ABCD')
