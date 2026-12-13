import argparse
import csv
import json
import os
import secrets
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from scripts.editor.data import rgb, sha
from scripts.xl.inputs import digest, home, kind, read, run, seed, system
from scripts.xl.blind_stats import summarize

MODES = ('A0','A','B','C','D')
GOALS = {'sofa':'Разместите двухместный диван с подлокотниками.',
         'bed':'Добавьте заправленную кровать с подушками и одеялом.',
         'table':'Поставьте обеденный стол со стульями.'}


def strip(path, expected, target):
    if sha(path) != expected:
        raise ValueError('Image hash mismatch')
    Image.fromarray(rgb(path)).save(target)


def prepare(data, rows, results, root, protocol):
    private = root/'_system'
    private.mkdir(parents=True,exist_ok=True)
    survey = root/'blind'
    key = private/'blind_key.csv'
    if key.exists() or survey.exists():
        raise FileExistsError('Keep the original anonymous survey and key together')
    selected = sorted(rows,key=lambda r:digest(r['house_id']))[:12]
    if len({r['house_id'] for r in selected})!=12:
        raise ValueError('Expected 12 different houses')
    jobs = {}
    for r in results:
        if r['split']=='test' and r['repeat']==0 and r['mode'] in MODES:
            job = r['house_id'],r['mode']
            if job in jobs:
                raise ValueError('Duplicate result')
            jobs[job] = r
    records, groups = [], []
    with TemporaryDirectory(dir=private) as temp:
        dest = Path(temp)/'public'
        dest.mkdir()
        for row in selected:
            group = secrets.token_hex(16)
            x = data/row['x']
            original = sha(x)
            tokens = []
            for mode in MODES:
                r = jobs.get((row['house_id'],mode))
                token = secrets.token_hex(16)
                status = r['status'] if r else 'missing'
                if r and (r['id']!=row['id'] or r['view']!=row['view'] or r['room_type']!=row['room_type']
                          or r['seed']!=seed(row['house_id'],row['view'],0) or r.get('input_sha256',original)!=original):
                    raise ValueError('Inconsistent trial')
                if status=='ok':
                    if r.get('input_sha256')!=original:
                        raise ValueError('Missing input hash')
                    strip(r['output'],r['sha256'],dest/(token+'.png'))
                    tokens.append(token)
                elif status not in ('refusal','missing','failed','error'):
                    raise ValueError('Incomplete run')
                records.append(dict(house_id=row['house_id'],id=row['id'],mode=mode,repeat=0,
                                    group=group,token=token,status=status,reason=r.get('reason','') if r else 'missing',
                                    x_sha256=original,output_sha256=r.get('sha256','') if r else '',protocol=protocol))
            if tokens:
                strip(x,original,dest/(group+'.png'))
                secrets.SystemRandom().shuffle(tokens)
                groups.append(dict(source=group,images=tokens,goal=GOALS[kind(row['room_type'])]))
        secrets.SystemRandom().shuffle(groups)
        template = Path(__file__).with_name('blind.html').read_text()
        version = digest(template+json.dumps(records))
        for r in records:
            r['survey']=version
        page = template.replace('SURVEY_DATA',json.dumps(dict(groups=groups,survey=version),ensure_ascii=False))
        (dest/'index.html').write_text(page)
        if groups:
            preview = Image.new('RGB',(960,640),'#e7ecec')
            for i,t in enumerate([groups[0]['source'],*groups[0]['images']]):
                with Image.open(dest/(t+'.png')) as im:
                    preview.paste(im.resize((320,320)),(320*(i%3),320*(i//3)))
            preview.save(dest/'preview.jpg',quality=90)
        with key.open('x',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=records[0])
            writer.writeheader()
            writer.writerows(records)
        dest.rename(survey)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action',choices=['prepare','import'])
    parser.add_argument('answers',nargs='*',type=Path)
    args = parser.parse_args()
    protocol = sha(system/'protocol.yaml')
    if protocol!=(system/'protocol.sha256').read_text().split()[0]:
        raise ValueError('Protocol mismatch')
    if args.action=='prepare':
        import yaml
        index = home/'test.jsonl'
        if sha(index)!=yaml.safe_load((system/'protocol.yaml').read_text())['frozen'][str(index)]:
            raise ValueError('Test index mismatch')
        if args.answers:
            parser.error('Pass responses to import only')
        prepare(home,read(index),read(system/'queue/test/results.jsonl'),run,protocol)
    with (system/'blind_key.csv').open() as f:
        key = list(csv.DictReader(f))
    if {r['protocol'] for r in key}!={protocol}:
        raise ValueError('Wrong protocol')
    report = summarize(key,[json.loads(p.read_bytes()) for p in args.answers])
    output = run/'blind_summary.json'
    if output.exists() and json.loads(output.read_text())['participants']>report['participants']:
        raise ValueError('Include all previous responses')
    output.write_text(json.dumps(report,indent=2,allow_nan=False))
    print(output,report['participants'],'participants',report['images'],'images')


if __name__=='__main__':
    os.umask(0o077)
    main()
