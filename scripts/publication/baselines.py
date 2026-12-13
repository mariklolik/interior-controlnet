from scripts.xl.inputs import home,read,kind
from scripts.xl.jobs import requests,submit


def tasks():
    rows=read(home/'tune_plans.jsonl')[:12]
    yield 'baseline',requests(rows,'tune/base',['A0'],1)
    target=dict(bed='A large double bed with fluffy pillows, soft duvet, detailed bedding',
                sofa='An upholstered two-seat sofa with armrests, cushions and textured fabric',
                table='A large dining table with chairs')
    for r in rows:
        r['prompt']=target[kind(r['room_type'])]+', interior photography, full view, detailed natural contact shadows, realistic proportions.'
    yield 'short_prompt',requests(rows,'tune/short',['A0'],1)


if __name__=='__main__':
    for name,batch in tasks():
        submit(name,batch)
