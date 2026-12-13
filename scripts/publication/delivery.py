from pathlib import Path
import os
import shutil
import pandas as pd
from PIL import Image
from scripts.publication.gallery import panel,strip,modes
from scripts.publication.stats import root,summary
from scripts.xl.inputs import system
from scripts.editor.data import sha


def rank(df):
    src=df.query('status=="ok" and repeat==0 and success==1 and pass_visual==1').copy()
    src['details']=src.shadow.eq('yes').astype(int)+src.detail.eq('yes')
    return src.sort_values(['details','bf1'],ascending=False)


def install():
    os.umask(0o077)
    for part in ('test','real'):
        dst=root/part
        metrics=dst/'metrics'
        tasks=pd.read_csv(metrics/'rows.csv',dtype={'id':str})
        vis=pd.read_json(system/'visual'/(part+'.jsonl'),lines=True,dtype={'id':str})
        assert not vis.status.eq('qa_error').any()
        view=tasks[tasks.repeat==0].merge(vis,on=['id','mode','repeat','status','sha256'],validate='one_to_one')
        assert len(view)==len(vis)==len(tasks)//4
        print(part,view.groupby('mode').pass_visual.sum().to_dict(),len(rank(view)))
        if part!='real':
            continue
        view.to_csv(metrics/'visual.csv',index=False)
        out=dst/'delivery'
        out.mkdir(exist_ok=True,mode=0o700)
        top=rank(view)
        assert not top.empty
        choice=top[top['mode']=='A'].iloc[0]
        shutil.copyfile(choice.output,out/'example.png')
        assert sha(out/'example.png')==choice.sha256
        with Image.open(out/'example.png') as im:
            im.load()
            assert not im.getexif()
        original=view[view.id==choice.id]
        panel([strip(original.to_dict('records'),False)],['X']+modes,465).save(out/'comparison.jpg',quality=96)
        files=[]
        for i,(_,group) in enumerate(view[view.status=='ok'].groupby('house_id')):
            name=f'row-{i+1:02}.jpg'
            panel([strip(group.to_dict('records'),False)],['X']+modes,365).save(out/name,quality=94)
            files.append(f'<img loading="lazy" src="{name}" alt="Сравнение {i+1}">')
        page=f"""<!doctype html><meta charset="utf-8"><title>Контроль редактора</title>
<style>body{{margin:3%;background:#10243a;color:white;font:18px system-ui}}img{{width:100%;margin:1% auto}}a{{color:#8ce7e1}}</style>
<h1>Закрытая проверка. Только для внутреннего просмотра</h1>
<p>30 входов, 8 отказов, 22 строки. Везде первый повтор. A0 до обучения, A после, B глубина, C контуры, D обе карты.
Пример режима <a href="example.png">{choice['mode']}</a> прошёл фильтр детектора и Qwen по форме, опоре и проходу.
Приоритет отдан теням, деталям и сохранению границ. Выбор иллюстративный. Размеры неизвестны.</p>
<img src="comparison.jpg" alt="Пример"><h2>Все доступные сравнения</h2>"""+''.join(files)
        (out/'index.html').write_text(page)
        assert len(files)==22
        print('picked',choice['mode'],choice['details'],len(files))


if __name__=='__main__':
    install()
