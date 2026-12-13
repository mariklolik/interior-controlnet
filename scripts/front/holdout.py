import argparse
import fcntl
import multiprocessing as mp
import os
import random
import shutil
from collections import Counter
from hashlib import sha256
from pathlib import Path
from zipfile import ZipFile

import cv2
import orjson

from build import index_rows, lines, pin, render, save
from validate import fingerprint, summary, verify

OLD = Path('data/front_v2/independent01')
ROOT = Path('data/xl01')
META = ROOT / '_system'
ARCHIVES = Path('archives')
SEED = 20261214
SPLITS = ['train', 'validation', 'test', 'test_openings']
CPUS = sorted(os.sched_getaffinity(0))[:12]


def read(path):
    return [orjson.loads(line) for line in path.read_bytes().splitlines()]


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write(path, data):
    save(path, orjson.dumps(data, option=orjson.OPT_INDENT_2))


def groups(parts, counts):
    seen = set()
    for part, count in zip(parts, counts, strict=True):
        ids = Counter(r['house_id'] for r in part)
        assert not seen.intersection(ids) and set(ids.values()) == {count}
        assert len({(r['house_id'], r['view']) for r in part}) == len(part)
        assert all(r['id'] == f"{r['house_id']}_{r['view']}" and 0 <= r['view'] < count for r in part)
        seen.update(ids)
    return seen


def candidates(names, excluded):
    paths = sorted(n for n in names if n.startswith('3D-FRONT/') and n.endswith('.json')
                   and n.count('/') == 1 and Path(n).stem not in excluded)
    random.Random(SEED).shuffle(paths)
    return paths


def quota(rows):
    return Counter({r['house_id']:r['room_type'] for r in rows}.values())


class Catalog:
    def __init__(self, rows):
        self.keys = {k:set() for k in ('house','layout','camera','rgb','xhash','phash')}
        for row in rows:
            self.add(row)

    def add(self, row):
        for k, seen in self.keys.items():
            seen.update(row[k] if k=='rgb' else [row[k]])

    def clash(self, row):
        for k, seen in self.keys.items():
            if k in ('xhash','phash'):
                if any((row[k] ^ value).bit_count() <= 5 for value in seen):
                    return k
            elif seen.intersection(row[k] if k=='rgb' else [row[k]]):
                return k


def check(task):
    root, _, d = task
    stats = verify(task)
    record = orjson.loads((root/d['geometry']).read_bytes())
    frame = record['frames'][d['view']]
    assert stats['bg_max_mm'] <= 1 and not stats['validity_changes'] and stats['floor_error_m'] <= .01
    assert len(set(stats['rgb'])) == 2 and record['room_type'] == d['room_type']
    return stats | dict(camera=sha256(orjson.dumps(frame['camera'], option=orjson.OPT_SORT_KEYS)).hexdigest(),
                        xhash=fingerprint(cv2.imread(str(root/d['x']))), files=frame['sha256'],
                        record=digest(root/d['geometry']))


def audit():
    manifest = orjson.loads((OLD/'_system/manifest.json').read_bytes())
    assert digest(OLD/'_system/validation.json') == manifest['validation_sha256']
    assert all(digest(OLD/name) == value for name,value in manifest['indices'].items())
    assert manifest['archives'] == (ARCHIVES/'SHA256SUMS').read_text().splitlines()
    parts = [read(OLD/(s+'.jsonl')) for s in SPLITS]
    houses = groups(parts,[3,2,2,1])
    assert [len(p) for p in parts] == [3300,200,200,200] and len(houses) == 1500
    tasks = [(OLD,s,d) for s,part in zip(SPLITS,parts) for d in part]
    assert sum(1 for s in SPLITS for _ in (OLD/s).glob('*/*.png')) == len(tasks)*8
    assert sum(1 for s in SPLITS for _ in (OLD/s).glob('*/record.json')) == len(houses)
    with mp.Pool(len(CPUS),pin,(CPUS,)) as pool:
        rows = list(pool.imap(check,tasks,chunksize=8))
    assert len({r['layout'] for r in rows}) == len(houses)
    assert len({h for r in rows for h in r['rgb']}) == len(rows)*2
    save(META/'prior.jsonl',lines(rows))
    old = {r['id']:r for r in orjson.loads((OLD/'_system/geometry.json').read_bytes())}
    assert all(all(r[k] == v for k,v in old[r['id']].items()) for r in rows)
    attempts = read(OLD/'_system/attempts.jsonl')
    report = dict(png=8*len(rows), summary=summary(rows), files=manifest['indices'],
                  records=len(houses), prior=digest(META/'prior.jsonl'),
                  by_split={k:summary([r for r in rows if r['split']==k]) for k in SPLITS},
                  max_bg_mm=max(r['bg_max_mm'] for r in rows),max_floor_m=max(r['floor_error_m'] for r in rows),
                  validity_changes=sum(r['validity_changes'] for r in rows),
                  attempts=len(attempts), rejects=Counter(r['error'] for r in attempts if 'error' in r))
    write(META/'prior_audit.json',report)
    print(report,flush=True)


def exclusions(path):
    ids = {Path(r['source']).stem for f in path.rglob('attempts.jsonl') for r in read(f)}
    ids.update(r['house_id'] for f in path.glob('*/*.jsonl') for r in read(f))
    ids.update(p.name[2:] for p in path.glob('*/_system/*/staging/*'))
    return ids


def candidate(source):
    folder = META/'staging/test'/Path(source).stem
    status = render(ARCHIVES,source,folder,1,None)
    if 'error' not in status:
        record = orjson.loads((folder/'record.json').read_bytes())
        row, = index_rows('test',record,None)
        status['row'] = row
        status['stats'] = check((META/'staging','test',row))
    return dict(source=source, **status)


def load_blocked(path, expected='28662e0f694aa31aa4488529dbec6601e30de1405ad78e603eee98a0de6fcb77'):
    if digest(path) != expected:
        raise ValueError('wrong exclusion list')
    return set(orjson.loads(path.read_bytes()))


def assemble(frozen=None):
    assert not (ROOT/'test.jsonl').exists()
    assert (META/'archives.exit').read_text().strip() == '0'
    catalog = Catalog(read(META/'prior.jsonl'))
    blocked = load_blocked(frozen) if frozen else exclusions(OLD.parent)
    target = quota(read(OLD/'test.jsonl'))
    with ZipFile(ARCHIVES/'3D-FRONT.zip') as archive:
        sources = candidates(archive.namelist(),blocked)
    if not frozen or frozen.resolve() != (META/'blocked.json').resolve():
        write(META/'blocked.json', sorted(blocked))
    write(META/'candidates.json',sources)
    assert len(sources) == len(set(sources))
    print('blocked',len(blocked),'available',len(sources),'target',target,flush=True)
    (META/'staging/test').mkdir(parents=True,exist_ok=True)
    (ROOT/'test').mkdir(exist_ok=True)
    log = META/'holdout_attempts.jsonl'
    with log.open('a+b') as out, mp.Pool(len(CPUS),pin,(CPUS,)) as pool:
        fcntl.flock(out,fcntl.LOCK_EX | fcntl.LOCK_NB)
        history = read(log)
        assert [r['source'] for r in history] == sources[:len(history)]
        for r in history:
            if 'error' not in r:
                target[r['row']['room_type']] -= 1
                catalog.add(r['stats'])
        while sum(target.values()):
            batch = sources[len(history):len(history)+len(CPUS)*2]
            assert batch, target
            for result in pool.imap(candidate,batch):
                folder = META/'staging/test'/Path(result['source']).stem
                if 'error' not in result:
                    kind = result['row']['room_type']
                    conflict = catalog.clash(result['stats'])
                    if conflict or not target[kind]:
                        result['error'] = conflict or 'quota'
                    else:
                        target[kind] -= 1
                        catalog.add(result['stats'])
                        dest = ROOT/'test'/folder.name
                        if dest.exists():
                            assert digest(dest/'record.json') == digest(folder/'record.json')
                            shutil.rmtree(folder)
                        else:
                            folder.rename(dest)
                if 'error' in result:
                    shutil.rmtree(folder)
                    result.pop('stats', None)
                    result.pop('row', None)
                out.write(lines([result]))
                out.flush()
                history.append(result)
            print(len(history),sum(target.values()),target,flush=True)
    selected = [r for r in history if 'error' not in r]
    rows = [r['row'] for r in selected]
    assert len(rows) == 100 and not groups([rows],[1]).intersection(blocked)
    assert quota(rows) == quota(read(OLD/'test.jsonl'))
    save(ROOT/'test.jsonl',lines(rows))
    save(META/'holdout.jsonl',lines(r['stats'] for r in selected))
    report = dict(seed=SEED, blocked=len(blocked), available=len(sources), target=quota(rows),
                  attempted=len(history), rejects=Counter(r['error'] for r in history if 'error' in r),
                  heldout=digest(ROOT/'test.jsonl'), rows=digest(META/'holdout.jsonl'),
                  prior=digest(META/'prior.jsonl'), blocked_sha256=digest(META/'blocked.json'),
                  candidates_sha256=digest(META/'candidates.json'), code=digest(Path(__file__)))
    write(META/'holdout_manifest.json',report)
    print(report,flush=True)


if __name__ == '__main__':
    META.mkdir(parents=True,exist_ok=True)
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('audit')
    commands.add_parser('build').add_argument('--blocked', type=Path)
    args = parser.parse_args()
    if args.command == 'audit':
        audit()
    else:
        assemble(args.blocked)
