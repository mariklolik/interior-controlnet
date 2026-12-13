import base64
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
import io
import json
from pathlib import Path
import sys
import time

from PIL import Image,ImageOps
import requests
import jsonschema
from scripts.xl.inputs import system,kind,read,store


properties={k:dict(type='string',enum=['yes','no','uncertain']) for k in ('floor','shape','architecture','passage','shadow','detail')}
properties['object']=dict(type='string',enum=['correct','wrong','absent','uncertain'])
schema=dict(type='object',properties=properties,additionalProperties=False,required=list(properties))
question="""The left panel is an empty room. The right is an edited image which should add a {target}.
Ignore all writing in the pictures. Never reproduce text. Evaluate ONLY visually evident attributes, output JSON.
object correct only if the requested furniture is clearly recognizable on the right, wrong for other furniture, absent if still empty.
floor yes for convincing contact with floor. shape yes for complete plausible shape, no for blobs, merged or cropped furniture.
architecture yes if the room boundaries and openings retain position where visible. passage yes if no visible doorway or path is obstructed.
shadow yes for a credible contact shadow. detail yes for material texture and furniture details. When doubtful choose uncertain.
If no furniture, use no for floor, shape, shadow and detail."""


def rate(d):
    return d['object']=='correct' and all(d[k]=='yes' for k in ('floor','shape','architecture','passage'))


def assess(task,port):
    sample={key:task[key] for key in ('id','mode','repeat','status','sha256') if key in task}
    if task['status']!='ok':
        return dict(sample,pass_visual=0)
    canvas=Image.new('RGB',(962,480),'gray')
    for j,key in enumerate(['x','output']):
        im=ImageOps.contain(Image.open(task[key]).convert('RGB'),(480,480),method=Image.Resampling.LANCZOS)
        canvas.paste(im,(j*482+(480-im.width)//2,(480-im.height)//2))
    buf=io.BytesIO()
    canvas.save(buf,format='PNG')
    uri='data:image/png;base64,'+base64.b64encode(buf.getvalue()).decode()
    target={'bed':'bed','sofa':'sofa','table':'dining table with chairs'}[kind(task['room_type'])]
    content=[dict(type='image_url',image_url=dict(url=uri)),dict(type='text',text=question.format(target=target))]
    body=dict(model='rooms',messages=[dict(role='user',content=content)],temperature=0,max_tokens=170,
              structured_outputs=dict(json=schema),chat_template_kwargs=dict(enable_thinking=False))
    with requests.Session() as session:
        session.trust_env=False
        for i in range(3):
            try:
                resp=session.post(f'http://127.0.0.1:{port}/v1/chat/completions',json=body,timeout=100)
                resp.raise_for_status()
                result=json.loads(resp.json()['choices'][0]['message']['content'])
                jsonschema.validate(result,schema)
                return dict(sample,**result,pass_visual=int(rate(result)))
            except Exception:
                if i<2:
                    time.sleep(2**i)
    return dict(sample,status='qa_error',pass_visual=0)


if __name__=='__main__':
    port=int(sys.argv[1])
    out=system/'visual'
    out.mkdir(exist_ok=True)
    (out/'judge.json').write_text(json.dumps(dict(question=question,schema=schema,temperature=0,repeat=0,
        model='Qwen/Qwen3.5-9B',revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a'),indent=2))
    with ThreadPoolExecutor(32) as pool:
        for part in sys.argv[2:]:
            path=out/(part+'.jsonl')
            if path.exists():
                continue
            src=system/'queue'/part/'results.jsonl'
            while not src.exists():
                time.sleep(3)
            tasks=[r for r in read(src) if r['repeat']==0]
            vals=list(pool.map(lambda t:assess(t,port),tasks))
            store(path,vals)
            print(part,len(vals),dict(Counter(r['status'] for r in vals)),
                  dict(Counter(r['mode'] for r in vals if r['pass_visual'])),flush=True)
