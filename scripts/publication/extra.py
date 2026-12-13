import json
import cv2
import numpy as np
from PIL import Image
from scripts.xl.inputs import home,system,kind,read
from scripts.xl.jobs import requests,submit,queue


def expand(mask,guard):
    bigger=cv2.dilate(mask,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(81,81)))
    bigger[guard>0]=0
    return bigger


def subject(room):
    obj={'bed':'large double bed, upholstered headboard, pillows and thick duvet',
         'sofa':'large three-seat sofa, upholstered cushions, two armrests and wooden feet',
         'table':'large dining table and four matching chairs'}[kind(room)]
    return f'A {obj}, centered on the floor, full view, realistic photo, detailed fabric, contact shadows.'


def run():
    stage='explore'
    assert not (queue/stage).exists()
    inputs=read(home/'compare_plans.jsonl')
    settings=json.loads((system/'best.json').read_text())
    tasks=requests(inputs,stage,['margin','subject','both'],1,settings['checkpoint'],settings['scale'])
    for job in tasks:
        if job['mode']!='margin':
            job['prompt']=subject(job['room_type'])
        if job['mode']!='subject':
            dest=system/stage/(job['id']+'.png')
            dest.parent.mkdir(exist_ok=True)
            if not dest.exists():
                mask,guard=[np.asarray(Image.open(job[k])) for k in ('mask','protected')]
                Image.fromarray(expand(mask,guard)).save(dest)
            job['mask']=str(dest)
    submit(stage,tasks)


if __name__=='__main__':
    run()
