from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw
from design import data,run,read,system


def gallery(rows,stage,seed=17,side=216):
    canvas=Image.new('RGB',(6*side,len(rows)*(side+22)),'#122537')
    pen=ImageDraw.Draw(canvas)
    for i,r in enumerate(rows):
        v=i*(side+22)
        source=run/stage/r['id']/str(seed)
        files=[data/r['x'],data/r['y']]+[source/f'{m}.png' for m in 'ABCD']
        for j,(name,path) in enumerate(zip(['X','Y','A','B','C','D'],files)):
            with Image.open(path) as im:
                canvas.paste(im.resize((side,side),Image.Resampling.LANCZOS),(side*j,v+22))
            pen.text((side*j+5,v+4),name+'  '+(r['room_type'] if not j else ''),fill='white')
    return canvas


if __name__=='__main__':
    rows=read(system/'validation.jsonl')[:4]
    gallery(rows,'adapted').save(run/'validation_gallery.jpg',quality=92)
