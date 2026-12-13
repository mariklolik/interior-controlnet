from assemble import violation,resolve,assign


def test_veto():
    clear=dict(scene='photo',room='living_space',furniture='none',privacy_risk='no')
    assert violation(clear)==[]
    assert violation(clear|dict(furniture='present',privacy_risk='yes'))==['privacy_risk','furniture']
    good=dict(status='accept',result=clear)
    assert resolve(good,good)==('accept','agreement')
    assert resolve(good,dict(status='review',result=clear))[0]=='review'
    assert resolve(good,dict(status='reject',result=clear|dict(scene='render')))[0]=='review'
    assert resolve(dict(status='reject',result=clear|dict(furniture='present')),None)==('reject','furniture')
    assert resolve(dict(status='error',reason='timeout'),None)==('error','timeout')


def test_cliques():
    rows={sid:dict(final='accept') for sid in 'abcde'}
    pairs=[dict(a='a',b='b',relation='same'),dict(a='d',b='e',relation='uncertain')]
    assign(rows,pairs,lambda sid:ord(sid))
    assert rows['a']['duplicate_of']=='b'
    assert rows['a']['final']=='duplicate'
    assert rows['c']['final']=='accept'
    assert rows['d']['final']==rows['e']['final']=='review'
