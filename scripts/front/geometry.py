from dataclasses import dataclass
from functools import lru_cache

import cv2
import numpy as np
from embreex.mesh_construction import TriangleMesh
from embreex.rtcore_scene import EmbreeScene

cv2.setNumThreads(1)


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-8)


def look_at(eye, target, fov):
    eye = np.array(eye)
    forward = unit(np.array(target) - eye)
    right = unit(np.cross(forward, [0, 1, 0]))
    down = np.cross(forward, right)
    return dict(eye=eye, camera_to_world=np.column_stack((right, down, forward)),
                fov_deg=fov, fx=256 / np.tan(np.deg2rad(fov / 2)), cx=255.5, cy=255.5)


@lru_cache(maxsize=3)
def pixels(side):
    u = (np.arange(side, dtype='f') + .5) * (512 / side) - 256
    return np.stack(np.meshgrid(u, u), axis=-1).reshape(-1, 2)


def rays(camera, side):
    axes = camera['camera_to_world'].astype('f')
    return pixels(side) @ (axes[:, :2].T / camera['fx']) + axes[:, 2]


@dataclass
class Surface:
    vertices: np.ndarray
    faces: np.ndarray
    uv: np.ndarray | None
    texture: np.ndarray | None
    color: list
    layout: int
    instance: int


@dataclass
class Hit:
    depth: np.ndarray
    layout: np.ndarray
    instances: np.ndarray
    raw: dict


def sample(texture, uv):
    h, w = texture.shape[:2]
    xy = (uv * [w, -h] - .5).astype('f')
    return np.concatenate([
        cv2.remap(texture, chunk[:, None], None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        for chunk in np.array_split(xy, len(xy) // 32000 + 1)
    ])[:, 0]


class World:
    def __init__(self, parts):
        self.parts = parts
        self.scene = EmbreeScene()
        self.meshes = [TriangleMesh(self.scene, p.vertices, p.faces) for p in parts]
        self.layouts = np.array([p.layout for p in parts] + [0], 'u1')
        self.instances = np.array([p.instance for p in parts] + [0], 'u2')
        self.colors = np.array([p.color for p in parts] + [[255, 249, 242]], 'u1')

    def trace(self, camera, directions):
        origin = np.empty_like(directions)
        origin[:] = camera['eye']
        raw = self.scene.run(origin, directions, output=1)
        ids = raw['geomID']
        depth = raw['tfar']
        depth[ids < 0] = 0
        side = int(np.sqrt(len(ids)))
        return Hit(depth.reshape(side, side), self.layouts[ids].reshape(side, side),
                   self.instances[ids].reshape(side, side), raw)

    def albedo(self, hit):
        raw = hit.raw
        ids = raw['geomID']
        colors = self.colors[ids]
        order = np.argsort(ids, kind='stable')
        counts = np.bincount(ids + 1)
        start = counts[0]
        for part, count in zip(self.parts, counts[1:]):
            idx = order[start:start + count]
            start += count
            if count and part.texture is not None:
                tri = part.uv[part.faces[raw['primID'][idx]]]
                a, b, c = tri.transpose(1, 0, 2)
                uv = a + raw['u'][idx, None] * (b - a) + raw['v'][idx, None] * (c - a)
                colors[idx] = sample(part.texture, uv)
        return colors

    def shade(self, camera, directions, hit, light, seed):
        rng = np.random.default_rng(seed)
        size = len(hit.depth)
        colors = self.albedo(hit)
        points = camera['eye'].astype('f') + directions * hit.raw['tfar'][:, None]
        normals = unit(hit.raw['Ng'])
        normals[(normals * directions).sum(1) > 0] *= -1
        to_light = light.astype('f') - points
        diffuse = np.maximum(0, (unit(to_light) * normals).sum(1))
        falloff = 1 / (1 + .053 * (to_light ** 2).sum(1))
        start = (points + normals * .004).reshape(size, size, 3)[::2, ::2].copy().reshape(-1, 3)
        normal = normals.reshape(size, size, 3)[::2, ::2].reshape(-1, 3)
        direct = np.zeros(len(start), 'f')
        ambient = np.zeros_like(direct)
        for _ in range(4):
            offset = rng.uniform(-1, 1, start.shape).astype('f') * np.array([.7, .07, .7], 'f')
            direct += self.scene.run(start, light.astype('f') + offset - start, query='DISTANCE') >= 1
            bounce = unit(normal + unit(rng.standard_normal(start.shape, dtype='f')))
            dist = self.scene.run(start, bounce, query='DISTANCE')
            ambient += np.minimum(dist * 1.65, 1)

        def smooth(values):
            low = cv2.GaussianBlur(values.reshape(size // 2, -1) * .25, (5, 5), 1.1)
            return cv2.resize(low, (size, size)).ravel()

        power = .20 + .49 * smooth(ambient) + .84 * diffuse * falloff * (.14 + .86 * smooth(direct))
        intensity = np.sqrt(power) * (1 + .045 * normals[:, 1])
        intensity[hit.raw['geomID'] < 0] = 1
        radiance = colors * intensity[:, None]
        bright = radiance > 202
        radiance[bright] = 202 + 53 * np.tanh((radiance[bright] - 202) / 53)
        radiance[hit.raw['geomID'] < 0] = [255, 249, 242]
        return radiance.astype('u1').reshape(size, size, 3)
