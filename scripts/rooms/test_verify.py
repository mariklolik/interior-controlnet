from hashlib import sha256
from PIL import Image
import pytest
from verify_rooms import check_photo


def test_photo(tmp_path):
    p=tmp_path/'photo.png'
    im=Image.new('RGB',(480,640),'blue')
    im.save(p)
    digest=sha256(p.read_bytes()).hexdigest()
    assert check_photo(p,digest,[480,640])[0]==digest
    with pytest.raises(AssertionError):
        check_photo(p,'invalid',[480,640])
    meta=im.getexif()
    meta[274]=6
    im.save(p,exif=meta)
    with pytest.raises(AssertionError):
        check_photo(p,sha256(p.read_bytes()).hexdigest(),[480,640])
