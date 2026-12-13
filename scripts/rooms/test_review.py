from review import needs_check,decision


def test_decisions():
    good=dict(status='accept',result=dict(scene='photo',room='living_space',furniture='none',privacy_risk='no'))
    assert needs_check(good)
    assert needs_check(dict(status='review'))
    assert decision(good,good)['action']=='keep'
    assert decision(good,dict(status='reject',result=dict(furniture='present')))['action']=='exclude'
    for k in ['review','error','reject','duplicate']:
        assert decision(dict(status=k),good)['action']=='exclude'
        assert decision(good,dict(status=k))['action']=='exclude'
