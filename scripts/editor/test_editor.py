import json
import numpy as np
import torch
from PIL import Image

from scripts.editor import data, model


def test_generation_uses_x_only(tmp_path):
    rgb = np.zeros((512, 512, 3), dtype=np.uint8)
    rgb[:, 256:] = 255
    x = tmp_path / 'x.png'
    Image.fromarray(rgb).save(x)
    manifest = tmp_path / 'input.jsonl'
    row = dict(x=str(x), id='i', instruction='test')
    manifest.write_text(json.dumps({**row, 'y':'missing', 'canny_x':'target_leak'}) + '\n' + json.dumps(row))
    assert data.inputs(manifest) == [row, row]
    edge = data.canny(data.rgb(x))
    assert edge.shape == (512, 512)
    assert np.count_nonzero(edge) == 512
    assert np.all(np.abs(np.nonzero(edge)[1] - 256) <= 1)


def test_depth_near_is_white(tmp_path):
    mm = np.array([[0, 1000, 2000, 4000]], dtype=np.uint16)
    path = tmp_path / 'depth.png'
    Image.fromarray(mm).save(path)
    assert data.oracle(path).tolist() == [[0, 255, 85, 0]]
    assert not data.scale(np.ones((3, 5))).any()


def test_zero_initial_image_effect():
    original = torch.nn.Conv2d(4, 8, 3, padding=1)
    widened = model.expand(original)
    x, noisy = torch.randn(2, 1, 4, 8, 8)
    assert torch.equal(widened.weight[:, 4:], torch.zeros_like(original.weight))
    assert torch.equal(widened.bias, original.bias)
    torch.testing.assert_close(original(noisy), widened(torch.cat([noisy, x], dim=1)))


def test_residual_weights_applied_once():
    scalar = torch.tensor
    a = ([scalar(2.), scalar(3.)], scalar(4.))
    b = ([scalar(5.), scalar(1.)], scalar(9.))
    down, mid = model.combine([(0.5, a), (0.25, b)])
    assert down == [2.25, 1.75] and mid == 4.25


def test_relative_resolution(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / 'data/front_v2/independent01'
    root.mkdir(parents=True)
    (root/'x.png').touch()
    assert data.resolve('x.png').resolve() == root/'x.png'
    assert data.resolve(root/'x.png') == root/'x.png'


def test_resume_requires_exact_config_and_artifact(tmp_path):
    from scripts.editor.generate import completed
    out = tmp_path/'x.png'
    stamp = dict(key='v1', path=str(out))
    assert not completed(stamp, 'v1')
    out.write_bytes(b'png')
    stamp.update(sha256=data.sha(out))
    assert completed(stamp, 'v1')
    assert not completed(stamp, 'v2')
    out.write_bytes(b'corrupt')
    assert not completed(stamp, 'v1')


def test_train_separate_from_eval(tmp_path):
    from scripts.editor.train import training_pairs
    path = tmp_path / 'validation.jsonl'
    path.write_text('{}')
    import pytest
    with pytest.raises(ValueError):
        training_pairs(path)
    with pytest.raises(ValueError):
        data.inputs(tmp_path/'test.jsonl', oracle=True)


def test_log_preserves_image_path(tmp_path):
    log = tmp_path / 'records.jsonl'
    data.log(log, path='out.png', id='image')
    assert data.records(log) == [dict(path='out.png', id='image')]


def test_hash_verification_rejects_bad_file(tmp_path):
    from scripts.editor.weights import verify
    path = tmp_path / 'file'
    path.write_bytes(b'correct')
    expected = data.sha(path)
    assert verify(path, expected)
    path.write_bytes(b'wrong')
    assert not verify(path, expected)
