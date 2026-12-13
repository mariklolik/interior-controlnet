import io
import json
from PIL import Image
import pytest
import batch


def test_private_pipeline(tmp_path,monkeypatch):
    jpeg=io.BytesIO()
    im=Image.new('RGB',(480,640),'blue')
    exif=im.getexif()
    exif[274]=6
    im.save(jpeg,'JPEG',exif=exif)
    samples=[dict(item_id='house',image_id=str(i),image_url='mock') for i in range(1,4)]
    counts=[]
    def predict(raw,port):
        counts.append(raw)
        return dict(status='accept',result=dict(furniture='none'))
    monkeypatch.setattr(batch,'predict',predict)
    monkeypatch.setattr(batch,'download',lambda r:b'<html>' if r['image_id']=='3' else jpeg.getvalue())
    rows=batch.process(tmp_path,samples,8123,'local',2)
    assert len(counts)==1
    assert [r['status'] for r in rows]==['accept','duplicate','error']
    assert rows[1]['duplicate_of']==rows[0]['sample_id']
    assert not (tmp_path/'images').exists()
    assert batch.process(tmp_path,samples,8123,'local',2)==rows and len(counts)==1
    with pytest.raises(ValueError):
        batch.process(tmp_path,samples,8123,'changed',2)
    decisions={rows[0]['sample_id']:dict(action='keep',reason='visual')}
    assert batch.finalize(tmp_path,rows,decisions)['kept']==1
    with Image.open(next((tmp_path/'images').iterdir())) as image:
        assert image.size==(640,480) and not image.getexif()


def test_delay():
    assert batch.delay('12',0)==12
    assert batch.delay(None,1)==2


def test_pilot_resume(tmp_path,monkeypatch):
    jpeg=io.BytesIO()
    Image.new('RGB',(480,640),'blue').save(jpeg,'JPEG')
    rows=[dict(image_id=str(i)) for i in range(1,3)]
    monkeypatch.setattr(batch,'predict',lambda a,b:dict(status='review'))
    monkeypatch.setattr(batch,'download',lambda r:jpeg.getvalue())
    batch.process(tmp_path,rows[:1],1234,'local')
    with pytest.raises(ValueError):
        batch.process(tmp_path,rows[1:],1234,'local')
    output=batch.process(tmp_path,rows,1234,'local')
    assert output[1]['status']=='duplicate'
    with pytest.raises(ValueError):
        batch.finalize(tmp_path,output,{})
    assert not (tmp_path/'images').exists()
    assert batch.finalize(tmp_path,output,{output[0]['sample_id']:dict(action='exclude',reason='uncertain')})['kept']==0


def test_similar():
    rows=[dict(sample_id=str(i),phash=v) for i,v in enumerate([0,31,255])]
    assert sorted(batch.review_pairs(rows))==[('0','1',5),('1','2',3)]
