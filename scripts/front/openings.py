import cv2
import numpy as np


def opening(kind, uid, vertices):
    points = vertices[:, [0, 2]].astype('f')
    (x, z), (w, d), angle = cv2.minAreaRect(points)
    theta = np.deg2rad(angle + 90 * (w < d))
    offset = np.array([np.cos(theta), 0, np.sin(theta)]) * max(w, d) * .5
    bottom = np.array([x, vertices[:, 1].min(), z])
    top = np.array([x, vertices[:, 1].max(), z])
    corners = np.array([bottom - offset, bottom + offset, top + offset, top - offset])
    return dict(kind=kind, uid=uid, corners_m=corners, thickness_m=min(d, w))


def project(item, camera, depth_x, depth_y, mask):
    local = (item['corners_m'] - camera['eye']) @ camera['camera_to_world']
    if np.min(local[:, 2]) < .12:
        return
    poly = local[:, :2] * camera['fx'] / local[:, 2:] + 255.5
    low = np.clip(poly.min(0), 0, 511)
    high = np.clip(poly.max(0), 0, 511)
    bbox = np.prod(high - low) / 512**2
    if bbox < .002:
        return
    side = len(depth_x)
    scale = side / 512
    hull = np.zeros_like(depth_x, dtype='u1')
    cv2.fillConvexPoly(hull, np.rint((poly + .5) * scale - .5).astype('i'), 1)
    yy, xx = np.where(hull)
    points = (np.column_stack((xx, yy)) + .5) / scale - 256
    n = np.cross(local[1] - local[0], local[3] - local[0])
    if np.linalg.norm(n) < .02:
        return
    n /= np.linalg.norm(n)
    cosine = points @ n[:2] / camera['fx'] + n[2]
    tol = min(.32, item['thickness_m'] * .5 + .045)
    nearest = (abs(n @ local[0]) - tol) / np.maximum(abs(cosine), .001)
    area = cv2.contourArea(poly.astype('f')) / 512**2
    total = max(area * side**2, len(xx), 1)
    visible = []
    for depth in (depth_x, depth_y):
        good = np.zeros_like(hull)
        values = depth[yy, xx]
        good[yy, xx] = (values <= 0) | (values >= nearest)
        visible.append(good)
    visible[1][mask > 0] = 0
    fx, fy = (v.sum() / total for v in visible)
    edges = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        length = np.linalg.norm(a - b)
        p = np.linspace(a, b, 96)
        p += (poly.mean(0) - p) * max(.025, .9 / side)
        uv = np.floor((p + .5) * scale).astype(int)
        x, y = uv[((uv >= 0) & (uv < side)).all(1)].T
        vx, vy = (v[y, x].sum() / len(p) for v in visible)
        edges.append(dict(a_px=a, b_px=b, length_px=length, visible_x=vx, visible_y=vy))
    count = sum(e['length_px'] * min(e['visible_x'], e['visible_y']) >= 64 for e in edges)
    return dict(**item, polygon_px=poly, bbox_xyxy_px=np.r_[low, high],
                area_fraction=area, bbox_fraction=bbox, visible_fraction_x=fx,
                visible_fraction_y=fy, edges=edges, eligible=bool(count >= 2 and bbox >= .03 and min(fx, fy) >= .5))
