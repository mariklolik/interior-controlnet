from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import orjson
import pytest


def test_transform():
    from scene import transform

    matrix = transform(dict(rot=[0, .70711, 0, .70711], pos=[1, 2, 3], scale=[2, 3, 4]))
    np.testing.assert_allclose(matrix @ [1, 2, 3, 1], [13, 8, 1, 1])


def test_depth():
    from geometry import World, Surface, look_at, rays

    camera = look_at([0, 0, 0], [0, 0, -1], 70)
    np.testing.assert_allclose(camera['camera_to_world'], np.diag([1, -1, -1]))
    v = np.array([[-4, -4, -2], [4, -4, -2], [0, 4, -2]], np.float32)
    f = np.array([[0, 1, 2]], np.int32)
    wall = Surface(v, f, None, None, [100, 100, 100], 2, 0)
    item = Surface(v / 2, f, None, None, [200, 200, 200], 0, 4)
    for parts, dist, instance in [([wall], 2, 0), ([wall, item], 1, 4)]:
        hit = World(parts).trace(camera, rays(camera, 3))
        np.testing.assert_allclose(hit.depth, dist)
        assert np.all(hit.instances == instance)


def test_opening_visibility():
    from geometry import look_at
    from openings import project, opening

    vertices = np.array([[-.7, 0, -3], [.7, 0, -3], [.7, 2, -3], [-.7, 2, -3]], float)
    window = opening("window", "uid", vertices)
    camera = look_at([0, 1, 0], [0, 1, -3], 70)
    depth = np.full((48, 48), 4.)
    mask = np.zeros_like(depth)
    visible = project(window, camera, depth, depth, mask)
    assert visible['eligible']
    assert visible['visible_fraction_y'] > .99
    assert len(visible['edges']) == 4
    occluded = project(window, camera, depth, depth * .5, mask + 1)
    assert not occluded['eligible']
    assert occluded['visible_fraction_y'] == 0


@pytest.mark.parametrize('focus', [None, 'window', 'door'])
def test_real_room(tmp_path, focus):
    from render import render_house
    from scene import assets

    path = Path('archives')
    for source in assets(path).houses.namelist()[1:20]:
        try:
            render_house(path, source, tmp_path, 2, focus)
            break
        except ValueError:
            continue
    else:
        pytest.fail('no room')
    record = orjson.loads((tmp_path / 'record.json').read_bytes())
    assert len(record['frames']) == 2
    assert len(record['boxes']) >= 2
    assert 7 <= record['floor_area_m2'] <= 85
    eyes = np.array([f['camera']['eye'] for f in record['frames']])
    assert np.linalg.norm(eyes[0] - eyes[1]) >= .89
    if focus:
        assert any(p['kind'] == focus and p['eligible'] for f in record['frames'] for p in f['openings'])
    for f in record['frames']:
        images = {}
        for k, filename in f['files'].items():
            data = (tmp_path / filename).read_bytes()
            assert sha256(data).hexdigest() == f['sha256'][k]
            images[k] = cv2.imdecode(np.frombuffer(data, 'u1'), -1)
            assert images[k].shape == ((512, 512, 3) if k in ('x', 'y') else (512, 512))
            assert images[k].dtype == ('uint16' if k in ('instances_y', 'depth_x', 'depth_y') else 'uint8')
        mask = images['instances_y'] > 0
        assert .075 <= mask.mean() <= .56
        np.testing.assert_array_equal(images['mask_y'], mask * 255)
        assert (images['depth_x'] > 0).mean() >= .75
        assert np.max(images['layout_x']) <= 6
        np.testing.assert_array_equal(images['depth_x'][~mask], images['depth_y'][~mask])
        gray = cv2.cvtColor(images['x'], cv2.COLOR_BGR2GRAY)
        np.testing.assert_array_equal(images['canny_x'], cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.1), 30, 85))


def test_geometry_gate():
    from geometry import Hit
    from render import geometry_ok

    d = np.full((512, 512), 3., 'f')
    mask = np.zeros_like(d, 'u2')
    x = Hit(d, mask, mask, {})
    y = Hit(d.copy(), mask.copy(), mask.copy(), {})
    assert geometry_ok(x, y, [])
    y.depth[0, 0] = 2.
    assert not geometry_ok(x, y, [])
    y.instances[0, 0] = 1
    assert geometry_ok(x, y, [])
    d[350:372, 140:350] = 0
    y.depth[350:372, 140:350] = 0
    assert not geometry_ok(x, y, [])
    door = dict(polygon_px=np.array([[140,350],[349,350],[349,371],[140,371]]))
    assert geometry_ok(x, y, [door])


def test_custom_interiors():
    from scene import MOVABLE, clean_shell

    assert 'CustomizedPersonalizedModel' in MOVABLE
    assert clean_shell(['Floor', 'WallInner', 'Baseboard', 'Window'])
    for names in [['Floor', ''], ['Floor', 'Cabinet'], ['Floor'] * 4]:
        assert not clean_shell(names)


def test_lamp_gap():
    from geometry import Surface, World
    from render import lamps_attached

    ceiling = np.array([[-5, 2.7, -5], [5, 2.7, -5], [0, 2.7, 5]], 'f')
    world = World([Surface(ceiling, np.array([[0, 1, 2]], 'i'), None, None, [255] * 3, 3, 0)])
    lamp = dict(category='Pendant Lamp', center_m=[0., 2., 0.], high_m=[1., 2.7, 1.])
    assert lamps_attached(world, [lamp])
    lamp['high_m'][1] = 2.5
    assert not lamps_attached(world, [lamp])
