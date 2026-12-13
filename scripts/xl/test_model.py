import numpy as np
import pytest
import torch
from PIL import Image


def test_rectangle():
    from scripts.xl.model import Geometry
    for size in [(512,512), (1200,480), (480,1200)]:
        shape = Geometry(size)
        assert all(v % 64 == 0 for v in shape.canvas)
        assert abs(np.prod(shape.canvas)/1024**2 - 1) < .15
        assert shape.restore(shape.fit(Image.new('RGB', size))).size == size
        if size == (512,512):
            assert shape.time_ids == (512,512,0,0,1024,1024)


def test_mask():
    from scripts.xl.model import Geometry
    x = Image.new('RGB', (512,512), 'white')
    mask = Image.new('L', x.size)
    g = Geometry(x.size)
    for value in (0,255):
        with pytest.raises(ValueError):
            g.mask(Image.new('L', x.size, value))
    mask.paste(255, (0,0,256,512))
    assert np.array_equal(g.mask(mask)[0], np.repeat([1,0],512))


def test_input_order():
    from scripts.xl.model import channels
    noisy = torch.ones(1,4,8,8)
    mask = torch.zeros(1,1,8,8)
    assert channels(noisy,mask,noisy*2)[0,:,0,0].tolist() == [1,1,1,1,0,2,2,2,2]


def test_region_balanced():
    from scripts.xl.train import losses
    y = torch.zeros(2,4,1,4)
    pred = torch.tensor([[[[1.,2.,2.,2.]]],[[[3.,3.,3.,2.]]]]).expand_as(y)
    mask = torch.tensor([[[[1.,0.,0.,0.]]],[[[1.,1.,1.,0.]]]])
    metrics = losses(pred, y, mask)
    assert metrics['inside'].item() == 5 and metrics['outside'].item() == 4
    assert metrics['weighted'].item() == pytest.approx(5.4)
    assert metrics['mse'].item() == pytest.approx(5.5)


def test_inference_job_forbids_target():
    from scripts.xl.infer import Job
    with pytest.raises(TypeError):
        Job('image', 'mask', 'prompt', '', 17, target='target')


def test_data_order_and_checks():
    from scripts.xl.train import batches, checkpoints
    order = batches(890, 17)
    assert len(order) == 112 and all(len(b)==8 for b in order)
    assert len(set(sum(order,[]))) == 890
    assert order == batches(890, 17) and order != batches(890, 18)
    assert checkpoints(112,3) == [56,112,168,224,280,336]


def test_region_excludes_padding_and_rejects_empty():
    from scripts.xl.train import losses
    mask = torch.tensor([[[[1.,0.,0.]]]])
    valid = torch.tensor([[[[1.,1.,0.]]]])
    x = torch.tensor([[[[1.,2.,9.]]]])
    metrics = losses(x, x*0, mask, valid)
    assert metrics['outside'].item() == 4.
    with pytest.raises(ValueError):
        losses(x,x*0,mask*0,valid)


def test_versions():
    from scripts.xl.fetch import sources
    import re
    entries = list(sources())
    assert len(entries) == 22
    assert len(set(str(p) for p,d,s in entries)) == len(entries)
    for path, digest, config in entries:
        assert re.fullmatch('[a-f0-9]{64}',digest)
        assert re.fullmatch('[a-f0-9]{40}',config['revision'])
        assert not path.is_absolute()


def test_sealed_input_is_missing_labels(tmp_path):
    import json
    from scripts.xl.infer_isolated import stage_batch
    with pytest.raises(ValueError):
        stage_batch([],tmp_path)
    for name in ('x','mask','checkpoint'):
        (tmp_path/name).write_bytes(b'demo')
    job = dict(x=str(tmp_path/'x'),mask=str(tmp_path/'mask'),checkpoint=str(tmp_path/'checkpoint'),
               prompt='chair', negative='noise', seed=11, scale=.5, target='not-accessible', status='ok')
    dest = tmp_path / 'input'
    dest.mkdir()
    stage_batch([job],dest)
    row = json.loads((dest/'batch.json').read_text())[0]
    assert set(row)=={'x','mask','checkpoint','prompt','negative','seed','scale'}
    assert all(not row[k].startswith('/') for k in ('x','mask','checkpoint'))
