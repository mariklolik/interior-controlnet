import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')

import argparse
import fcntl
import multiprocessing as mp
import random
import resource
import shutil
import time
from collections import Counter, deque
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import orjson


phases = [
    ('train', 1000, 3, None), ('validation', 100, 2, None),
    ('test', 100, 2, None), ('train', 100, 3, None),
    ('test_openings', 100, 1, 'window'), ('test_openings', 100, 1, 'door')]
seed = 20261213


def scenes(names):
    paths = sorted(n for n in names if n.startswith('3D-FRONT/') and n.endswith('.json') and n.count('/') == 1)
    random.Random(seed).shuffle(paths)
    return paths


def layout_key(boxes):
    center = [sum(b['center_m'][i] for b in boxes) / len(boxes) for i in range(3)]
    items = sorted((str(b['jid']), [round(x-y, 2) or 0 for x,y in zip(b['center_m'], center)]) for b in boxes)
    return sha256(orjson.dumps(items)).hexdigest()


def index_rows(split, r, focus):
    house = r['house_id']
    folder = Path(split) / house
    kind = r['room_type']
    label = 'bedroom' if 'Bedroom' in kind else {'LivingRoom':'living room','LivingDiningRoom':'living and dining room','DiningRoom':'dining room'}[kind]
    prompt = f'Furnish this empty {label}. Keep the walls, floor, windows and doors in place.'
    for frame in r['frames']:
        view = frame['view']
        row = dict(id=f'{house}_{view}', house_id=house, room_id=r['room_id'], room_type=kind,
                   view=view, instruction=prompt, geometry=str(folder/'record.json'),
                   mask_fraction=frame['mask_fraction'])
        if focus:
            row['focus'] = focus
        yield row | {k:str(folder / v) for k,v in frame['files'].items()}


def save(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_bytes(data)
    tmp.replace(path)


def lines(rows):
    return b''.join(orjson.dumps(r, option=orjson.OPT_APPEND_NEWLINE) for r in rows)


def pin(cpus):
    os.sched_setaffinity(0, [cpus[(mp.current_process()._identity[0]-1) % len(cpus)]])


def render(archives, source, out, views, focus):
    from render import render_house
    from shapely.errors import GEOSException
    from zipfile import BadZipFile
    from cv2 import error as DecodeError
    start = time.monotonic()
    out.mkdir(exist_ok=True)
    try:
        render_house(archives, source, out, views, focus)
        r = orjson.loads((out/'record.json').read_bytes())
        assert len(r['frames']) == views and r['house_id'] == Path(source).stem
        if focus:
            assert any(o['kind']==focus and o['eligible'] for o in r['frames'][0]['openings'])
            if not any(o["kind"]==focus and o["eligible"] and o["visible_fraction_y"]>=.74 and all(4<x<507 and 4<y<507 for x,y in o["polygon_px"]) for o in r["frames"][0]["openings"]):
                if (out.parents[1]/"review1").exists():
                    raise ValueError("partial_opening")
        status = dict(layout=layout_key(r['boxes']), hashes=[f['sha256'][k] for f in r['frames'] for k in ('x','y')])
    except (ValueError, KeyError, TypeError, IndexError, BadZipFile, GEOSException, DecodeError) as exc:
        status = dict(error=str(exc)[:240], exception=type(exc).__name__)
    return dict(seconds=round(time.monotonic()-start,3), peak_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024, **status)


def remaining(sources, history, phase):
    excluded = {a["source"] for a in history if a.get("review") or phase < 4 or a["phase"] == phase or "error" not in a}
    return (s for s in sources if s not in excluded)


def assemble(root, archives, workers, pilot):
    sysdir = root/'_system'
    staging = sysdir/'staging'
    staging.mkdir(parents=True, exist_ok=True)
    journal = sysdir/'attempts.jsonl'
    with ZipFile(archives/'3D-FRONT.zip') as z:
        sources = scenes(z.namelist())
    cpus = sorted(os.sched_getaffinity(0))[:workers]
    with journal.open('a+b') as log, mp.Pool(workers, pin, (cpus,)) as pool:
        fcntl.flock(log, fcntl.LOCK_EX | fcntl.LOCK_NB)
        log.seek(0)
        history = [orjson.loads(line) for line in log]
        layouts, hashes, accepted = set(), set(), []
        counts = Counter()

        def register(row):
            if 'error' not in row:
                hashes.update(row['hashes'])
                layouts.add(row['layout'])
                counts[row['phase']] += 1
                accepted.append(row)

        for row in history:
            register(row)
        for i, (split, target, views, focus) in enumerate(phases):
            if pilot and i:
                break
            if pilot:
                target = pilot
            if counts[i] >= target:
                continue
            folder = root/split
            folder.mkdir(exist_ok=True)
            candidates = remaining(sources, history, i)
            jobs = deque()
            while counts[i] < target:
                while len(jobs) < min(workers*2, target-counts[i]+workers//2):
                    s = next(candidates, None)
                    if not s:
                        break
                    out = staging / f'{i}-{Path(s).stem}'
                    jobs.append((s, out, pool.apply_async(render, (archives,s,out,views,focus))))
                if not jobs:
                    raise RuntimeError(f'insufficient scenes {counts}')
                s, out, future = jobs.popleft()
                row = dict(phase=i, source=s, **future.get())
                if 'error' not in row:
                    if row['layout'] in layouts:
                        row['error'] = 'duplicate layout'
                    elif hashes.intersection(row['hashes']) or len(set(row['hashes'])) < 2*views:
                        row['error'] = 'duplicate rgb'
                if 'error' in row:
                    shutil.rmtree(out)
                else:
                    dest = folder/Path(s).stem
                    if dest.exists():
                        assert (dest/'record.json').read_bytes()==(out/'record.json').read_bytes()
                        shutil.rmtree(out)
                    else:
                        out.rename(dest)
                register(row)
                log.write(lines([row]))
                log.flush()
                history.append(row)
                print(time.strftime('%F %T'), i, counts[i], s, row.get('error','ok'), row['seconds'], flush=True)
            for _, out, future in jobs:
                future.get()
                shutil.rmtree(out)
            write_indices(root, accepted)
        write_indices(root, accepted)


def write_indices(root, accepted):
    for split in sorted(set(p[0] for p in phases)):
        rows = []
        for a in accepted:
            name, _, _, focus = phases[a['phase']]
            if name == split:
                r = orjson.loads((root/split/Path(a['source']).stem/'record.json').read_bytes())
                rows.extend(index_rows(split, r, focus))
        if rows:
            save(root/(split+'.jsonl'), lines(rows))
    save(root/'_system'/'split.json', orjson.dumps(dict(seed=seed, phases=phases, accepted=accepted)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    parser.add_argument('--archives', type=Path, default=Path('archives'))
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--pilot', type=int)
    args = parser.parse_args()
    assemble(**vars(args))
