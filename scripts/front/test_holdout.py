from collections import Counter

import pytest


def test_prior_overlap():
    from holdout import candidates

    files = [f'3D-FRONT/{i}.json' for i in range(10)]
    assert candidates(files, {'1', '3'}) == candidates(reversed(files), {'1', '3'})
    assert set(candidates(files, {'1', '3'})) == set(files) - {files[1], files[3]}


def test_quota():
    from holdout import quota

    rows = [dict(house_id=k, room_type=k[0], view=i) for k in ('A1','A2','B3') for i in range(2)]
    assert quota(rows) == Counter(A=2,B=1)


def test_hits():
    from holdout import Catalog

    old = dict(id='before', house='abc', layout='q', camera='pose', rgb=['xx','yy'], phash=2000, xhash=1000)
    new = dict(id='after', house='def', layout='r', camera='pose2', rgb=['xx2','yy2'], phash=65535, xhash=65535)
    catalog = Catalog([old])
    assert not catalog.clash(new)
    for k in ('house', 'layout', 'camera', 'rgb'):
        assert catalog.clash(new | {k:old[k]}) == k
    for k in ('xhash', 'phash'):
        assert catalog.clash(new | {k:old[k] ^ 31}) == k


def test_groups():
    from holdout import groups

    def rows(house, count):
        return [dict(house_id=house, id=f'{house}_{i}', view=i) for i in range(count)]

    assert groups([rows('a',2),rows('b',2)], [2,2]) == {'a','b'}
    with pytest.raises(AssertionError):
        groups([rows('a',2),rows('a',2)], [2,2])
    with pytest.raises(AssertionError):
        groups([rows('a',1)], [2])


def test_prior_and_old_pilots(tmp_path):
    from holdout import exclusions

    old = tmp_path / 'old'
    log = old/'_system/first_pass/attempts.jsonl'
    log.parent.mkdir(parents=True)
    log.write_text('{"source":"3D-FRONT/rejected.json"}\n')
    pilot = tmp_path / 'pilot01' / 'train.jsonl'
    pilot.parent.mkdir()
    pilot.write_text('{"house_id":"seen"}\n')
    assert exclusions(tmp_path) == {'rejected','seen'}


def test_closed_test():
    from holdout import OLD, ROOT, quota, read, groups

    rows = read(ROOT/'test.jsonl')
    assert len(groups([rows],[1])) == len(rows) == 100
    assert quota(rows) == quota(read(OLD/'test.jsonl'))


def test_near_candidates():
    from check_holdout import neighbors

    items = [dict(id=str(n), xhash=a, phash=b) for n,(a,b) in enumerate([(0,2),(31,65535),(65535,3)])]
    assert list(neighbors(items)) == [(1,0,5,15),(2,0,16,1)]


def test_derivation():
    from check_holdout import derivation

    parent = [dict(id='a', house_id='one'),dict(id='b',house_id='two')]
    child = [dict(id='a', house_id='one')]
    assert derivation(parent,child) == {'one'}
    with pytest.raises(AssertionError):
        derivation(parent,[dict(id='a', house_id='two')])


def test_frozen_exclusions(tmp_path):
    from holdout import load_blocked, digest

    frozen = tmp_path / 'blocked.json'
    frozen.write_text('["a", "b"]')
    expected = digest(frozen)
    assert load_blocked(frozen, expected) == {'a','b'}
    frozen.write_text('["different"]')
    with pytest.raises(ValueError):
        load_blocked(frozen, expected)
