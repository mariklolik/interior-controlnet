from run import batches,profile


def test_batches():
    assert list(batches(96,30000))==list(range(1000,30001,1000))
    assert list(batches(1031,1859))==[1859]
    assert list(batches(1000,1000))==[]


def test_profile():
    r=dict(room_type=None,interior_type='inside',finish_type=None,records=2)
    result=profile([r,r|dict(room_type='room',records=3)])
    assert result['total']==5 and result['null']['room_type']==.4
    assert result['joint']=={'010':2,'110':3}


def test_resume(tmp_path,monkeypatch):
    import batch
    monkeypatch.setattr(batch,'prepare',lambda s:({'status':'error','reason':'test'},None))
    rows=[dict(image_id=str(i)) for i in range(10)]
    old=batch.process(tmp_path,rows[:4],1,'mock',inflight=2)
    assert len(batch.process(tmp_path,rows,1,'mock',prior=old,inflight=2))==10


def test_replicas(tmp_path):
    from run import ports
    (tmp_path/'port').write_text('9234')
    assert ports(tmp_path)==[9234]
    first=tmp_path/'replica1'
    first.mkdir()
    (first/'port').write_text('9123')
    assert ports(tmp_path)==[9234]
    (first/'models.json').write_text('{"data":[{"id":"rooms"}]}')
    assert ports(tmp_path)==[9234,9123]
