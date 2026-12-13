from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import time

from batch import finalize,write
from review import needs_check,decision
from twins import ordered,inspect,quality,representatives


def violation(result):
    expected=dict(privacy_risk='no',scene='photo',room='living_space',furniture='none')
    return [k for k,v in expected.items() if result[k] not in (v,'uncertain')]


def resolve(row,check):
    if row['status']=='duplicate':
        return 'duplicate','same_pixels'
    if row['status']=='error':
        return 'error',row['reason']
    if row['status']=='reject':
        failures=violation(row['result'])
        return 'reject',failures[0]
    if decision(row,check)['action']=='keep':
        return 'accept','agreement'
    if row['status']=='review':
        return 'review','primary_uncertainty_or_evidence'
    if check['status']=='error':
        return 'error','review_failed'
    failures=violation(check['result'])
    return 'review','second_'+(failures[0] if failures else 'uncertainty_or_evidence')


def assign(rows,pairs,score):
    keep={k for k,r in rows.items() if r['final']=='accept'}
    same=[(p['a'],p['b']) for p in pairs if p['relation']=='same']
    twins={k for pair in same for k in pair if k in keep}
    losers=representatives(same,{k:score(k) for k in twins})
    uncertain=set()
    for p in pairs:
        if p['relation']!='uncertain':
            continue
        a,b=[losers.get(k,k) for k in (p['a'],p['b'])]
        if a!=b and a in keep and b in keep:
            uncertain.update([a,b])
    for sid,original in losers.items():
        rows[sid].update(final='duplicate',reason='near_copy',duplicate_of=original)
    for sid in uncertain:
        rows[sid].update(final='review',reason='possible_duplicate')


def merge(system,rows,pairs):
    decisions={}
    cross=Counter()
    for i,r in enumerate(rows):
        sid=r['sample_id']
        check=None
        if 'result' in r and (i<96 or needs_check(r)):
            check=json.loads((system/'judge/checked'/(sid+'.json')).read_text())
            assert check['input_sha256']==r['input_sha256']
            cross[r['status']+'_'+check['status']]+=1
            r['second']=check['status']
        r['final'],r['reason']=resolve(r,check)
    mapping={r['sample_id']:r for r in rows}
    assign(mapping,pairs,lambda sid:quality(system,sid))
    for sid,r in mapping.items():
        if r['status'] in ['accept','review']:
            action='keep' if r['final']=='accept' else 'exclude'
            decisions[sid]=dict(action=action,reason=r['reason'])
    return decisions,cross


def main(root):
    system=root/'_system'
    for name in ['full','review']:
        assert (system/(name+'.exit')).read_text().strip()=='0'
    rows=ordered(system)
    pairs=inspect(system,rows)
    write(system/'near.json',pairs)
    decisions,cross=merge(system,rows,pairs)
    manifest=finalize(root,rows,decisions)
    reasons=Counter(r['reason'] for r in rows)
    checks=Counter(r['final'] for r in rows)
    assert sum(checks.values())==len(rows)==len({r['source']['image_id'] for r in rows})
    assert checks['accept']==len(manifest['files'])
    write(system/'failures.json',[r for r in rows if r['final']=='error'])
    write(system/'registry_final.json',rows)
    manifest.update(statuses=checks,reasons=reasons,primary=Counter(r['status'] for r in rows),
                    exact_input_duplicates=sum(r['status']=='duplicate' for r in rows),
                    checked=cross,pairs=Counter(p['relation'] for p in pairs),independent_human=False,
                    screening='two local vision models, no manual verification',provisional=True,
                    dates=['2026-11-13','2026-12-12'],seed='rooms-v1-',finished=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
                    listings=len({r['source']['item_id'] for r in rows}),
                    kept_listings=len({r['source']['item_id'] for r in rows if r['final']=='accept'}))
    files=[*system.glob('queries/*.sql'),*system.glob('queries/*.json'),*Path('scripts/rooms').glob('*.py'),
           system/'model.json',system/'judge/config.json',system/'registry_final.json',system/'near.json',
           system/'pair_method.json',system/'schema.json',system/'actuality.json',system/'profile.json']
    manifest['checksums']={str(p):sha256(p.read_bytes()).hexdigest() for p in files}
    write(system/'manifest.json',manifest)
    print(checks,reasons,cross,flush=True)


if __name__=='__main__':
    main(Path(sys.argv[1]))
