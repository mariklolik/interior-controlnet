import sys
from pathlib import Path

import cv2
import numpy as np
import orjson

cv2.setNumThreads(1)


def color_depth(mm):
    meters = mm.astype('f') / 1000
    out = cv2.applyColorMap(np.uint8(np.clip(meters/8,0,1)*255),cv2.COLORMAP_TURBO)
    out[mm==0] = [255,0,255]
    return out


def tile(img, label, size):
    out = cv2.resize(img,(size,size),interpolation=cv2.INTER_AREA)
    out = cv2.copyMakeBorder(out,22,3,2,2,cv2.BORDER_CONSTANT,value=(30,26,24))
    cv2.putText(out,label,(5,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(244,244,244),1,cv2.LINE_AA)
    return out


def read(root,d,key):
    img=cv2.imread(str(root/d[key]),-1)
    if key.startswith('depth'):
        return color_depth(img)
    if key=='layout_x':
        return np.uint8([[0,0,0],[180,100,30],[175,180,185],[250,248,255],
                         [30,200,230],[160,110,220],[80,90,90]])[img]
    return img if img.ndim==3 else cv2.cvtColor(img,cv2.COLOR_GRAY2BGR)


def overview(root, rows):
    examples={}
    for d in rows:
        examples.setdefault(d['room_type'],d)
    grid=[]
    for d in examples.values():
        grid.append(np.hstack([tile(read(root,d,k),d['room_type'] if k=='x' else k,212)
                    for k in ('x','y','mask_y','depth_x','depth_y','canny_x','layout_x')]))
    assert cv2.imwrite(str(root/'preview.jpg'),np.vstack(grid))


def contacts(root,rows,name):
    for start in range(0,len(rows),20):
        tiles=[]
        for i,d in enumerate(rows[start:start+20],start):
            x,y=read(root,d,'x'),read(root,d,'y')
            label=str(i)+' '+d.get('focus',d['room_type'])
            parts=[tile(x,label,164),tile(y,'Y',164)]
            if d.get('focus'):
                objs=orjson.loads((root/d['geometry']).read_bytes())['frames'][d['view']]['openings']
                for o in objs:
                    if o['kind']==d['focus'] and o['eligible']:
                        cv2.polylines(y,[np.int32(o['polygon_px'])],True,(20,255,90),5)
                parts.append(tile(y,'Projection',164))
            tiles.append(np.hstack(parts))
        cols=3 if 'focus' in rows[0] else 4
        while len(tiles)%cols:
            tiles.append(np.zeros_like(tiles[0]))
        sheet=np.vstack([np.hstack(tiles[i:i+cols]) for i in range(0,len(tiles),cols)])
        assert cv2.imwrite(str(root/'_system'/f'{name}_{start:03d}.jpg'),sheet)


if __name__=='__main__':
    root=Path(sys.argv[1])
    rows=[orjson.loads(l) for l in (root/'train.jsonl').read_bytes().splitlines()]
    overview(root,rows)
    if (root/'test_openings.jsonl').exists():
        contacts(root,[orjson.loads(l) for l in (root/'test_openings.jsonl').read_bytes().splitlines()],'openings')
    else:
        contacts(root,rows[::3],'pilot')
