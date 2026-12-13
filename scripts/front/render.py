from hashlib import sha256
from pathlib import Path

import cv2
import numpy as np
import orjson
import shapely

from geometry import World, look_at, rays
from openings import project
from scene import assets, rooms


def proposals(info, polygon, portals, rng, focus):
    boxes = info['boxes']
    lo = np.array([b['low_m'] for b in boxes])
    hi = np.array([b['high_m'] for b in boxes])
    centers = np.array([b['center_m'] for b in boxes])
    targets = centers[np.ptp(np.stack((hi, lo)), axis=0)[:, ::2].max(1) > 1.1]
    if not len(targets):
        targets = centers
    windows = [p['corners_m'].mean(0) for p in portals if p['kind'] == focus]
    y = info['floor_y_m']
    x0, z0, x1, z1 = polygon.bounds
    eyes = rng.uniform([x0, y + 1.32, z0], [x1, y + 1.65, z1], (580, 3))
    valid = shapely.contains_xy(polygon.buffer(-.19), eyes[:, 0], eyes[:, 2])
    blocked = ((eyes[:, None] > lo - .28) & (eyes[:, None] < hi + .28)).all(2).any(1)
    for eye in eyes[valid & ~blocked][:110]:
        target = targets[rng.integers(len(targets))].copy()
        if windows:
            target = .34 * target + .66 * windows[rng.integers(len(windows))]
        else:
            target = .72 * target + .28 * centers.mean(0)
        target[1] = y + rng.uniform(.72, 1.12)
        if np.linalg.norm((target - eye)[::2]) >= 1.35:
            yield look_at(eye, target, rng.uniform(66, 81))


def openings(portals, camera, x, y):
    return [p for item in portals if (p := project(item, camera, x.depth, y.depth, y.instances))]


def quality(x, y):
    if (x.depth > 0).mean() < .755 or (x.layout == 1).mean() < .065 or (x.layout == 2).mean() < .08:
        return
    ids = y.instances
    hist = np.bincount(ids.ravel()) / ids.size
    frac = 1 - hist[0]
    if not .079 <= frac <= .55 or (hist[1:] >= .004).sum() < 2:
        return
    main = hist[1:].argmax() + 1
    if main in ids[0] or main in ids[-1] or main in ids[:, 0] or main in ids[:, -1]:
        return
    if ((y.depth > 0) & (y.depth < .45)).mean() > .002:
        return
    return .2 * min(6, (hist[1:] > .009).sum()) - 2 * abs(frac - .27) + .4 * (x.depth > 0).mean()


def geometry_ok(x, y, portals):
    a, b = depth_mm(x), depth_mm(y)
    background = y.instances == 0
    if np.any((a != b) & background):
        return False
    missing = (a == 0).astype('u1')
    for item in portals:
        projected = np.rint(item['polygon_px']).astype('i')
        cv2.fillConvexPoly(missing, projected, 0)
        cv2.polylines(missing, [projected], True, 0, 10)
    return missing.mean() < .008


def select_views(info, polygon, portals, worlds, rng, views, focus):
    candidates = []
    for camera in proposals(info, polygon, portals, rng, focus):
        directions = rays(camera, 48)
        x, y = [world.trace(camera, directions) for world in worlds]
        score = quality(x, y)
        if score is None:
            continue
        if focus:
            found = [p for p in openings(portals, camera, x, y) if p['kind'] == focus and p['eligible']]
            if not found:
                continue
            score += max(p['visible_fraction_y'] + min(.24, p['area_fraction']) for p in found)
        candidates.append((score, camera))
    selected = []
    for _, camera in sorted(candidates, key=lambda c: -c[0]):
        if any(np.linalg.norm((c['eye'] - camera['eye'])[::2]) < .89 for c, *_ in selected):
            continue
        directions = rays(camera, 512)
        x, y = [world.trace(camera, directions) for world in worlds]
        if quality(x, y) is None:
            continue
        portals_in_view = openings(portals, camera, x, y)
        if focus and not any(p['kind'] == focus and p['eligible'] for p in portals_in_view):
            continue
        if not geometry_ok(x, y, portals_in_view):
            continue
        selected.append((camera, directions, x, y, portals_in_view))
        if len(selected) == views:
            return selected


def depth_mm(hit):
    return np.rint(hit.depth * 1000).clip(0, 65535).astype('u2')


def save_view(out, view, choice, worlds, info, seed):
    camera, directions, x, y, portals = choice
    rgb_x, rgb_y = [world.shade(camera, directions, hit, info['light_center_m'], seed)
                    for world, hit in zip(worlds, (x, y))]
    gray = cv2.cvtColor(rgb_x, cv2.COLOR_BGR2GRAY)
    canny = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.1), 30, 85)
    mask = y.instances > 0
    depth_x, depth_y = depth_mm(x), depth_mm(y)
    images = dict(x=rgb_x, y=rgb_y, depth_x=depth_x, depth_y=depth_y, canny_x=canny,
                  layout_x=x.layout, mask_y=mask.astype('u1') * 255, instances_y=y.instances)
    files, hashes = {}, {}
    for key, image in images.items():
        name = f'{view}_{key}.png'
        ok, data = cv2.imencode('.png', image, [cv2.IMWRITE_PNG_COMPRESSION, 2])
        if not ok:
            raise OSError('encode_png')
        (out / name).write_bytes(data)
        files[key] = name
        hashes[key] = sha256(data).hexdigest()
    categories = sorted({info['boxes'][idx - 1]['category'] for idx in np.unique(y.instances[mask])})
    return dict(view=view, camera=camera, files=files, sha256=hashes, openings=portals,
                visible_categories=categories, mask_fraction=mask.mean())


def lamps_attached(world, boxes):
    lamps = [b for b in boxes if b['category'] in ('Pendant Lamp', 'Ceiling Lamp')]
    if not lamps:
        return True
    origins = np.array([b['center_m'] for b in lamps], 'f')
    directions = np.zeros_like(origins)
    directions[:, 1] = 1
    distance = world.scene.run(origins, directions, query='DISTANCE')
    tops = [b['high_m'][1] for b in lamps]
    return np.all(origins[:, 1] + distance <= np.array(tops) + .07)


def render_house(archives: Path, source: str, out: Path, views: int, focus: str | None):
    db = assets(archives)
    house = orjson.loads(db.houses.read(source))
    seed = int(sha256(source.encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    reason = 'no_room'
    for info, polygon, fixed, moving, portals in rooms(db, house, rng, focus):
        shell = World(fixed)
        if not lamps_attached(shell, info['boxes']):
            reason = 'lamp_gap'
            continue
        worlds = shell, World(fixed + moving)
        selected = select_views(info, polygon, portals, worlds, rng, views, focus)
        if not selected:
            reason = 'no_views'
            continue
        frames = [save_view(out, i, choice, worlds, info, seed + i) for i, choice in enumerate(selected)]
        record = dict(house_id=Path(source).stem, source=source, seed=seed, **info, frames=frames)
        (out / 'record.json').write_bytes(orjson.dumps(record, option=orjson.OPT_SERIALIZE_NUMPY,
                                                       default=lambda a: a.tolist()))
        return
    raise ValueError(reason)
