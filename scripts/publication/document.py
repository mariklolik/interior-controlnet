from pathlib import Path
import json
import re
import sys
import pandas as pd
from scripts.publication.stats import paper


def quote(text):
    return '#text('+json.dumps(str(text),ensure_ascii=False)+')'


def format_ci(v,precision=3):
    return ('{0:.'+str(precision)+'f} [{1:.'+str(precision)+'f}, {2:.'+str(precision)+'f}]').format(*v)


def table(titles,rows,size=9):
    cells=','.join('['+quote(item)+']' for row in [titles]+rows for item in row)
    n=len(titles)
    return ('#align(center)[#set text(size: '+str(size)+'pt)\n#table(columns: '+str(n)+
            ',stroke: none, inset: (x: 4.5pt, y: 5pt),align:(x,y)=>if x==0 {left} else {right},'
            'fill: (x,y)=>if y==0 {rgb("#cce8e7")} else if calc.odd(y) {rgb("#eff4f7")},'+cells+')]')


def literature(text):
    discussion,refs=text.split('## Литература')
    paragraphs=discussion.split('\n\n')[1:]
    body='\n\n'.join(quote(p.replace('**','')) for p in paragraphs if p.strip())
    citations=[]
    for ref in refs.strip().split('\n\n'):
        head,label,url,end=re.fullmatch(r'(.+?)\[([^\]]+)\]\(([^)]+)\)(.*)',ref).groups()
        citations.append(quote(head)+'#link("'+url+'")['+quote(label)+']'+quote(end))
    return body,'\n\n'.join(citations)


def data(path):
    def csv(name):
        return pd.read_csv(path/(name+'.csv'))
    df=csv('test_summary').set_index('mode')
    modes=['A0','A','B','C','D']
    dif=csv('test_contrasts').set_index(['metric','contrast'])
    out={}
    out['RELATED'],out['REFS']=literature((path/'literature.md').read_text())
    def interval(metric,label):
        r=dif.loc[(metric,label)]
        pct=metric in ('furnished','success')
        value=r[['delta','low','high']].to_numpy()*(100 if pct else 1)
        return quote(format_ci(value,2 if pct else 5))
    for title,key in zip(['F1','Z','FURN','SUCC'],['bf1','absrel','furnished','success']):
        out[title]=interval(key,'D-A')
        out['L'+title]=interval(key,'A-A0')
    out['MAIN']=table(['Режим','Мебель / 400','Успех / 400','BF1 · 95% ДИ','AbsRel · 95% ДИ','с/кадр'],
                      [[k,int(r.hits),int(r.passes)]+[format_ci([r[s],r[s+'_low'],r[s+'_high']]) for s in ['bf1','absrel']]
                       +[f'{r.seconds:.2f}'] for k,r in df.loc[modes].iterrows()],8.4)
    out['CI']=table(['Разность','ΔBF1','ΔAbsRel','Δ мебели, п.п.','Δ успеха, п.п.'],
                   [[k]+[json.loads(interval(s,k)[6:-1]) for s in ['bf1','absrel','furnished','success']]
                    for k in ['D-A','B-A','C-A','A-A0']],7.5)
    def values(frame,keys,labels):
        return table(['Режим']+labels,[[k]+[f'{r[s]:.4f}' for s in keys.split()] for k,r in frame.iterrows()],8.7)
    out['AREA']=values(df.loc[modes],'visible raw_bf1 bf1 raw_absrel absrel lpips inside_lpips seam',
                       ['Фон','F до','F итог','Z до','Z итог','LPIPS','Внутри','Шов'])
    out['COMMON']=values(df.loc[modes[1:]],'common_visible common_bf1 common_absrel wall_f1 floor_f1 window_f1 door_f1',
                          ['Фон','F общий','Z общий','Стена','Пол','Окно','Дверь'])
    out['MASK']=values(csv('compare_summary').set_index('mode').loc[['wide','A0','A','D']],
                       'mask_area furnished success bf1 absrel inside_lpips',['Маска','Мебель','Успех','BF1','AbsRel','LPIPS внутри'])
    sub=csv('subgroups')
    srows=[]
    titles={'size':'м²','has_window':'Окно','has_door':'Дверь','room_type':''}
    for (attr,val),s in sub.groupby(['attribute','stratum']):
        a,d=[s.set_index('mode').loc[k] for k in 'AD']
        label={'1.0':'есть','0.0':'нет','1':'есть','0':'нет','small':'≤ 15','medium':'15–30','large':'> 30'}.get(val,val)
        srows.append([titles[attr]+' '+label,int(a.groups)]+[f'{v:.3f}' for k in ['furnished','bf1','absrel'] for v in [a[k],d[k]]])
    out['GROUPS']=table(['Срез','N','Меб. A','Меб. D','F A','F D','Z A','Z D'],srows,8.5)
    test=csv('test')
    out['TIME']=f'{test.seconds.sum()/3600:.3f}'
    out['MEM']=f'{test.peak_mib.max()/1024:.1f}'
    out['SPEED']=f'{df.loc["A","seconds"]:.2f}'
    out['BEST']=str(int(df.hits.max()))
    out['HITS']=str(int(df.loc['A','hits']))
    out['BEFORE']=str(int(df.loc['A0','hits']))
    out['DOUBLE']=str(int(df.loc['D','hits']))
    qa=pd.read_json(path/'visual.jsonl',lines=True).merge(test.query('repeat==0')[['id','mode','furnished','success']])
    out['VISUAL']=table(['Режим','Класс','Форма','Опора','Всё','Только детектор','Только VLM'],
        [[m,int(g.object.eq('correct').sum()),int(g['shape'].eq('yes').sum()),int(g.floor.eq('yes').sum()),
          int(g.pass_visual.sum()),int((g.furnished>g.pass_visual).sum()),int((g.furnished<g.pass_visual).sum())]
         for m,g in qa.groupby('mode')])
    sample=json.loads((path/'examples.json').read_text())
    out['SEEDS']=quote(' · '.join(str(test.query('house_id==@id and repeat==0').seed.iloc[0]) for id in sample.values()))
    out['EXTRA']=values(csv('extra_summary').set_index('mode'),'mask_area furnished success bf1 absrel seconds',
                        ['Маска','Мебель','Успех','BF1','AbsRel','с/кадр'])
    out.update(json.loads((path/"discussion.json").read_text()))
    return out


def render(path=paper):
    import typst
    src=Path(__file__).with_name('report.typ').read_text()
    data_fields=data(path)
    result=re.sub(r'@@([A-Z0-9]+)@@',lambda m:data_fields[m[1]],src)
    assert result and '@@' not in result
    (path/'interior.typ').write_text(result)
    typst.compile(str(path/'interior.typ'),output=str(path/'interior.pdf'))


if __name__=='__main__':
    render()
