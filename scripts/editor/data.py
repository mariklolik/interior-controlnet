import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

ROOT = Path('runs/main')
WORK = ROOT / '_system/editor'
REVISIONS = json.loads(Path(__file__).with_name('weights.json').read_text())
cv2.setNumThreads(1)


def sha(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def records(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def inputs(path, oracle=False):
    keys = ['id', 'x', 'instruction']
    if oracle:
        if 'validation' not in Path(path).stem:
            raise ValueError('Oracle requires validation manifest')
        keys.append('depth_x')
    return [{k: row[k] for k in keys} for row in records(path)]


def rgb(path):
    with Image.open(path) as image:
        if image.size != (512, 512):
            raise ValueError(f'Unexpected shape at {path}')
        return np.array(image.convert('RGB'))


def canny(x):
    gray = cv2.cvtColor(x, cv2.COLOR_RGB2GRAY)
    return cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 1.1), 30, 85)


def scale(values):
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite depth')
    return cv2.normalize(values, None, 0, 255, cv2.NORM_MINMAX, cv2.CV_8U)


def oracle(path):
    with Image.open(path) as image:
        mm = np.array(image, dtype=np.float32)
    valid = mm > 0
    out = np.zeros_like(mm, dtype=np.uint8)
    if valid.any():
        out[valid] = scale(1 / mm[valid]).reshape(-1)
    return out


def log(logfile, **row):
    event = json.dumps(row, allow_nan=False)
    with logfile.open('a') as f:
        print(event, file=f)
    print(event, flush=True)


def resolve(path):
    path = Path(path)
    return path if path.is_file() else Path('data/front_v2/independent01') / path
