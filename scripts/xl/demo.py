import argparse
from pathlib import Path
import json
import os
import numpy as np
from PIL import Image,ImageOps
import yaml

from scripts.xl.inputs import negative
from scripts.xl.plan import process,Features,blend
from scripts.editor.data import sha


def request(plan,mode,seed,cfg):
    return dict(x=plan['x'],mask=plan['mask'],prompt=plan['prompt'],negative=negative,seed=seed,
                checkpoint=None if mode=='A0' else cfg['checkpoint'],scale=cfg['scale'],
                depth=plan['depth'] if mode in ('B','D') else None,
                canny=plan['canny'] if mode in ('C','D') else None,
                canny_weight=cfg['weight'],depth_weight=cfg['weight'],start=cfg['start'])


def main(args):
    from scripts.xl.infer import Engine
    out=args.out
    out.mkdir(parents=True,exist_ok=False)
    doc=yaml.safe_load(args.config.read_text())
    cfg=doc['editor']
    if args.adapter:
        cfg['checkpoint']=args.adapter
    if args.mode!='A0' and sha(cfg['checkpoint'])!=doc['weights']:
        raise ValueError('Adapter hash mismatch')
    with Image.open(args.input) as im:
        rgb=ImageOps.exif_transpose(im).convert('RGB')
        rgb.thumbnail((1280,1280))
        rgb.info.clear()
        rgb.save(out/'input.png')
    plan=process(dict(x=str(out/'input.png'),id='demo',room_type=args.room),Features(),out)
    (out/'plan.json').write_text(json.dumps(plan))
    if plan['reason']:
        print('Недостаточно места для безопасной маски')
        return
    editor=Engine()
    for mode in ['A0','A','B','C','D'] if args.mode=='all' else [args.mode]:
        raw=editor(**request(plan,mode,args.seed,cfg))
        raw.save(out/f'{mode}_raw.png')
        mask=np.asarray(Image.open(plan['mask']))>0
        pixels=blend(np.asarray(rgb),np.asarray(raw),mask)
        Image.fromarray(pixels).save(out/f'{mode}.png')


if __name__=='__main__':
    os.umask(0o077)
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('--config',type=Path,default=Path('reports/xl01/paper/final_config.yaml'))
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--adapter',type=Path)
    parser.add_argument('--seed',type=int,default=17)
    parser.add_argument('--mode',choices=['A0','A','B','C','D','all'],default='A')
    parser.add_argument('--room',choices=['Bedroom','LivingRoom','DiningRoom'],default='LivingRoom')
    main(parser.parse_args())
