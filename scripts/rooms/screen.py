import base64
import hashlib
import io
import json
import re
import sys
import time
from pathlib import Path

import requests
from jsonschema import validate
from PIL import Image, ImageOps

here=Path(__file__).parent
prompts=[(here/f'{part}.txt').read_text().rstrip() for part in ('system','user')]
enums=dict(scene='photo render plan collage uncertain',
           room='living_space kitchen bathroom hall balcony other uncertain',
           furniture='none present uncertain')
enums.update(dict.fromkeys('clutter finished wide_view quality_ok privacy_risk window doorway'.split(),'yes no uncertain'))
properties={k:dict(type='string',enum=v.split()) for k,v in enums.items()}
properties['evidence']=dict(type='string',minLength=1,maxLength=240)
schema=dict(type='object',additionalProperties=False,required=list(properties),properties=properties)
settings=dict(model='rooms',temperature=0,max_tokens=384,structured_outputs=dict(json=schema))


def status(row):
    required=dict(scene='photo',room='living_space',furniture='none',privacy_risk='no')
    if any(row[k] not in (v,'uncertain') for k,v in required.items()):
        return 'reject'
    if any(row[k]=='uncertain' for k in required):
        return 'review'
    if re.search('диван|стул|шкаф|кроват|стол|матрас|полк[аиу]|человек|рендер|коллаж|кресл|тумб|комод|стеллаж|зеркал|документ|контакт|кухн|прихож',row['evidence'].lower()):
        return 'review'
    return 'accept'


def classify(raw,port):
    session=requests.Session()
    session.trust_env=False
    url=f'http://127.0.0.1:{port}/v1'
    with Image.open(io.BytesIO(raw)) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB')
        rgb.info.clear()
        buf=io.BytesIO()
        rgb.save(buf,format='PNG')
    png=buf.getvalue()
    src='data:image/png;base64,'+base64.b64encode(png).decode()
    content=[dict(type='image_url',image_url=dict(url=src)),dict(type='text',text=prompts[1])]
    messages=[dict(role='system',content=prompts[0]),dict(role='user',content=content)]
    meta=dict(size=rgb.size,raw_sha256=hashlib.sha256(raw).hexdigest(),input_sha256=hashlib.sha256(png).hexdigest())
    for attempt in range(3):
        try:
            resp=session.post(url+'/chat/completions',json=dict(**settings,messages=messages),timeout=100)
            resp.raise_for_status()
            body=resp.json()
            row=json.loads(body['choices'][0]['message']['content'])
            validate(row,schema)
            return dict(**meta,result=row,status=status(row),usage=body['usage'],attempts=attempt+1)
        except Exception as exc:
            if attempt==2:
                return dict(**meta,status='error',reason=type(exc).__name__)
            time.sleep(2**attempt)


if __name__=='__main__':
    root=Path('data/front_v2/independent01')
    row=json.loads((root/'train.jsonl').read_text().splitlines()[3])
    output=[classify((root/row[k]).read_bytes(),int(sys.argv[1])) for k in ['x','y']]
    Path('_system/vlm_check.json').write_text(json.dumps(dict(output=output,prompts=prompts,settings=settings),ensure_ascii=False))
    assert [r['result']['furniture'] for r in output]==['none','present']
