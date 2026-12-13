from functools import lru_cache
from io import BytesIO
from pathlib import Path
from zipfile import BadZipFile, ZipFile

import cv2
import numpy as np
import orjson
import shapely
from scipy.spatial.transform import Rotation
from trimesh.exchange.obj import load_obj

from geometry import Surface
from openings import opening

ROOMS = {'Bedroom', 'MasterBedroom', 'SecondBedroom', 'LivingRoom', 'LivingDiningRoom', 'DiningRoom'}
PORTALS = {'Window': 4, 'BayWindow': 4, 'Door': 5, 'Hole': 5}
MOVABLE = {'CustomizedFurniture', 'CustomizedPersonalizedModel', 'LightBand', 'Cabinet/LightBand'}


def transform(child):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_quat(child['rot']).as_matrix() * child['scale']
    matrix[:3, 3] = child['pos']
    return matrix


def apply(vertices, matrix):
    return np.ascontiguousarray(vertices @ matrix[:3, :3].T + matrix[:3, 3], 'f')


class Assets:
    def __init__(self, path):
        self.houses = ZipFile(path / '3D-FRONT.zip')
        self.textures = ZipFile(path / '3D-FRONT-texture.zip')
        self.materials = {k.split('/')[-2]: k for k in self.textures.namelist()
                          if k.endswith(('/texture.png', '/texture.jpg'))}
        self.models = {}
        for index in range(1, 5):
            name = f'3D-FUTURE-model-part{index}'
            archive = ZipFile(path / (name + '.zip'))
            if index == 1:
                info = orjson.loads(archive.read(name + '/model_info.json'))
                self.categories = {m['model_id']: m.get('category') for m in info}
            for k in archive.namelist():
                if k.endswith('/raw_model.obj'):
                    self.models[k.split('/')[-2]] = (archive, k)

    @lru_cache(maxsize=36)
    def image(self, archive, name):
        try:
            data = np.frombuffer(archive.read(name), 'u1')
            texture = cv2.imdecode(data, cv2.IMREAD_COLOR)
        except (KeyError, BadZipFile, cv2.error) as error:
            raise ValueError('bad_texture') from error
        if texture is None:
            raise ValueError('bad_texture')
        if max(texture.shape) > 1024:
            ratio = 1024 / max(texture.shape)
            texture = cv2.resize(texture, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        return texture

    @lru_cache(maxsize=36)
    def model(self, jid):
        archive, key = self.models[jid]
        data = archive.read(key)
        if b'\ng shadow' in data:
            data = data.partition(b'\ng shadow')[0]
        obj = load_obj(BytesIO(data), skip_materials=True)
        parts = []
        for mesh in obj.get('geometry', {}).values():
            uv = getattr(mesh.get('visual'), 'uv', None)
            if uv is not None and len(mesh['faces']):
                parts.append((mesh['vertices'].astype('f'), mesh['faces'].astype('i'), uv.astype('f')))
        texture = self.image(archive, key.replace('raw_model.obj', 'texture.png'))
        return parts, texture


assets = lru_cache(maxsize=1)(Assets)


def layout(name):
    if name == 'Floor':
        return 1
    if 'Wall' in name or name in ('Back', 'Front'):
        return 2
    if 'Ceiling' in name:
        return 3
    return PORTALS.get(name, 6)


def fixed_surface(db, mesh, material, matrix):
    vertices = apply(np.asarray(mesh['xyz']).reshape(-1, 3), matrix)
    faces = np.array(mesh['faces'], 'i').reshape(-1, 3)
    uv = texture = None
    key = db.materials.get(material.get('jid'))
    if key and not material.get('useColor') and len(mesh.get('uv') or []) == 2 * len(vertices):
        uv = np.reshape(mesh['uv'], (-1, 2))
        mapping = np.reshape(material.get('UVTransform', np.eye(3)), (3, 3))
        uv = (uv @ mapping[:2, :2] + mapping[2, :2]).astype('f')
        texture = db.image(db.textures, key)
    color = (material.get('color') or [232, 228, 223])[:3][::-1]
    return Surface(vertices, faces, uv, texture, color, layout(mesh['type']), 0)


def box(parts, matrix, instance, jid, category, title):
    vertices = np.vstack([p.vertices for p in parts])
    local = (vertices - matrix[:3, 3]) @ np.linalg.inv(matrix[:3, :3]).T
    center = (local.min(0) + local.max(0)) / 2
    size = np.ptp(local, axis=0) * np.linalg.norm(matrix[:3, :3], axis=0)
    return dict(instance=instance, jid=jid, category=category, title=title,
                center_m=apply(center, matrix), size_m=size, local_to_world=matrix,
                low_m=vertices.min(0), high_m=vertices.max(0))


def floor(parts):
    floors = [p for p in parts if p.layout == 1]
    if not floors:
        raise ValueError('missing_floor')
    triangles = np.vstack([p.vertices[p.faces] for p in floors])
    polygons = shapely.polygons(triangles[:, :, [0, 2]])
    regions = shapely.union_all(polygons[shapely.area(polygons) > 1e-8], grid_size=.0001)
    polygon = max(shapely.get_parts(regions), key=lambda p: p.area, default=None)
    if polygon is None or not 7 <= polygon.area <= 85:
        raise ValueError('floor_area')
    return polygon, float(np.median(triangles[:, :, 1]))


def clean_shell(names):
    return 1 <= names.count('Floor') <= 3 and not {'', 'Cabinet'}.intersection(names)


def rooms(db, house, rng, focus):
    meshes = {m['uid']: m for m in house['mesh'] if m.get('faces')}
    materials = {m['uid']: m for m in house['material']}
    furniture = {m['uid']: m for m in house['furniture'] if m.get('jid') in db.models}
    for room in rng.permutation([r for r in house['scene']['room'] if r['type'] in ROOMS]):
        children = room['children']
        items = [c for c in children if c['ref'] in furniture and min(np.abs(c['scale'])) > .001]
        names = [meshes[c['ref']]['type'] for c in children if c['ref'] in meshes]
        if len(items) < 2 or not clean_shell(names):
            continue
        fixed, moving, portals, boxes = [], [], [], []
        for c in children:
            m = meshes.get(c['ref'])
            if m is None:
                continue
            matrix = transform(c)
            p = fixed_surface(db, m, materials.get(m.get('material'), {}), matrix)
            if m['type'] in MOVABLE:
                p.instance = len(boxes) + 1
                boxes.append(box([p], matrix, p.instance, m.get('jid') or m['uid'], m['type'], m['type']))
                moving.append(p)
                continue
            if p.layout in (4, 5):
                portals.append(opening('window' if p.layout == 4 else 'door', m['uid'], p.vertices))
            fixed.append(p)
        try:
            polygon, y = floor(fixed)
        except ValueError:
            continue
        if any(.09 < abs(b['low_m'][1] - y) for b in boxes if b['category'] == 'CustomizedFurniture'):
            continue
        ceilings = [np.median(p.vertices[:, 1]) for p in fixed if p.layout == 3]
        if not ceilings:
            ceilings = [p.vertices[:, 1].max() for p in fixed if p.layout == 2]
        if not ceilings or not 2.1 <= (height := float(np.median(ceilings)) - y) <= 5.5:
            continue
        textured = 0
        for c in items:
            m = furniture[c['ref']]
            jid = m['jid']
            category = db.categories.get(jid) or m.get('category') or m.get('title') or 'Other'
            title = m.get('title') or category
            kind = title.lower().split('/')[0]
            label = {'window': 4, 'door': 5}.get(kind, 0)
            matrix = transform(c)
            instance = 0 if label else len(boxes) + 1
            models, texture = db.model(jid)
            parts = [Surface(apply(v, matrix), f, uv, texture, [180] * 3, label, instance)
                     for v, f, uv in models]
            if not parts:
                continue
            if label:
                fixed.extend(parts)
                if not any(item['kind'] == kind for item in portals):
                    portals.append(opening(kind, m['uid'], np.vstack([p.vertices for p in parts])))
                continue
            bounds = box(parts, matrix, instance, jid, category, title)
            if np.max(bounds['size_m']) > 12:
                continue
            textured += texture is not None
            boxes.append(bounds)
            moving.extend(parts)
        if focus and not any(p['kind'] == focus for p in portals):
            continue
        if textured < 2 or not any(max(b['size_m'][::2]) >= 1.15 for b in boxes):
            continue
        x, z = polygon.centroid.coords[0]
        if not polygon.contains(shapely.Point(x, z)):
            x, z = polygon.representative_point().coords[0]
        info = dict(room_type=room['type'], room_id=room['instanceid'], floor_y_m=y,
                    floor_xz_m=list(polygon.exterior.coords), floor_area_m2=polygon.area,
                    height_m=height, light_center_m=np.array([x, y + height - .35, z]), boxes=boxes)
        yield info, polygon, fixed, moving, portals
