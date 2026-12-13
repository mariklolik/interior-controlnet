from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import hmac
import json
from pathlib import Path
import sys
import time

from batch import write
import screen


def needs_check(row):
    if row['status'] in ('accept','review'):
        return True
    if row['status']=='reject':
        return int(row['sample_id'][:8],16)%50==0
    return False


def decision(row,check):
    if row['status']!='accept':
        return dict(action='exclude',reason='primary_'+row['status'])
    if check['status']!='accept':
        return dict(action='exclude',reason='second_'+check['status'])
    return dict(action='keep',reason='two_models_agree')


def sample_id(key,s):
    return hmac.digest(key,str(s['image_id']).encode(),'sha256').hex()[:32]


def review(root,limit,workers):
    system=root/'_system'
    folder=system/'judge'
    out=folder/'checked'
    out.mkdir(exist_ok=True)
    port=int((folder/'port').read_text())
    screen.settings['chat_template_kwargs']=dict(enable_thinking=False)
    config=dict(model='Qwen/Qwen3.5-9B',revision='c202236235762e1c871ad0ccb60c8ee5ba337b9a',
                settings=screen.settings,prompts=screen.prompts,workers=workers)
    version=sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()
    write(folder/'config.json',config)
    key=(system/'key').read_bytes()
    candidates=json.loads((system/'queries/candidates.json').read_text())['rows'][:limit]
    pending={sample_id(key,s):i for i,s in enumerate(candidates)}
    def check(row):
        sid=row['sample_id']
        path=out/(sid+'.json')
        if path.exists():
            result=json.loads(path.read_text())
            assert result['version']==version
        else:
            raw=(system/'temporary'/(sid+'.png')).read_bytes()
            assert sha256(raw).hexdigest()==row['input_sha256']
            result=screen.classify(raw,port)
            assert result['input_sha256']==row['input_sha256']
            result['version']=version
            write(path,result)
        return row['status'],result['status']
    counts=Counter()
    with ThreadPoolExecutor(workers) as pool:
        while pending:
            queue=[]
            for sid,i in list(pending.items())[:1500]:
                path=system/'registry'/(sid+'.json')
                if not path.exists():
                    continue
                row=json.loads(path.read_text())
                if 'result' in row and (i<96 or needs_check(row)):
                    queue.append(row)
                del pending[sid]
                if len(queue)>=256:
                    break
            if queue:
                counts.update(pool.map(check,queue))
                print(len(candidates)-len(pending),sum(counts.values()),dict(counts),flush=True)
                if sum(v for (a,b),v in counts.items() if b=='error')>5:
                    raise RuntimeError('review errors')
            elif pending:
                if (system/'full.exit').exists():
                    if (system/'full.exit').read_text().strip()!='0':
                        raise RuntimeError('primary stopped')
                time.sleep(3)


if __name__=='__main__':
    review(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
