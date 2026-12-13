import sys
import shutil
from pathlib import Path
import orjson
from build import save, lines


def revise(root, review, positions):
    system=root/'_system'
    old=system/review
    old.mkdir()
    entries=[orjson.loads(l) for l in (system/'attempts.jsonl').read_bytes().splitlines()]
    views=[orjson.loads(l) for l in (root/'test_openings.jsonl').read_bytes().splitlines()]
    rejected={views[i]['house_id']:i for i in positions}
    assert len(positions)==len(rejected)
    for p in [system/'attempts.jsonl',system/'validation.json',system/'manifest.json',system/'geometry.json',
              system/'split.json',root/'test_openings.jsonl',*system.glob('openings_*.jpg')]:
        shutil.copyfile(p,old/p.name)
    for e in entries:
        h=Path(e['source']).stem
        if h in rejected and 'error' not in e:
            assert e['phase'] in [4,5]
            (root/'test_openings'/h).rename(old/h)
            e.update(error='visual_review',review=review,position=rejected[h])
    save(system/'attempts.jsonl',lines(entries))


if __name__=='__main__':
    revise(Path(sys.argv[1]),sys.argv[2],list(map(int,sys.argv[3:])))
