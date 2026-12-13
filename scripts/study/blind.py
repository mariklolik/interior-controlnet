import hashlib
import random
import shutil
from pathlib import Path

import pandas as pd

from design import data, run, system, read


def ratings(key, answers):
    if (len(answers)!=len(key) or not answers.token.is_unique or set(answers.token)!=set(key.token)
        or not answers.realism.isin(range(1,6)).all() or not answers.instruction.isin([0,1]).all()):
        raise ValueError('Ожидается оценка каждого изображения по двум вопросам')
    return key.merge(answers,on='token',validate='one_to_one')


def prepare():
    directory=run/'blind'
    directory.mkdir(exist_ok=True)
    records=[]
    for split in ['test','test_openings']:
        for row in read(system/f'{split}_blind.jsonl'):
            for mode in 'ABCD':
                token=hashlib.sha256(f"judgment-{row['id']}-{mode}".encode()).hexdigest()[:16]
                records.append(dict(token=token,mode=mode,split=split,id=row['id'],house_id=row['house_id'],seed=17))
                shutil.copyfile(run/split/row['id']/'17'/f'{mode}.png',directory/f'{token}.png')
                shutil.copyfile(data/row['x'],directory/f'{token}_x.png')
    random.Random(20261213).shuffle(records)
    key=pd.DataFrame(records)
    key.to_csv(system/'blind_key.csv',index=False)
    key[['token']].assign(realism='',instruction='').to_csv(directory/'template.csv',index=False)
    page=Path(__file__).with_name('blind.html').read_text()
    (directory/'index.html').write_text(page.replace('TOKENS',key.token.to_json(orient='values')))


if __name__=='__main__':
    prepare()
