import csv
import json
from pathlib import Path

import pytest
from PIL import Image, PngImagePlugin

from scripts.xl.inputs import digest, seed
from scripts.editor.data import sha


def fake(folder):
    folder.mkdir(exist_ok=True)
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text('source','TOP_SECRET')
    rows, jobs = [], []
    for i in range(13):
        house = f'TOP_SECRET_{i}'
        x = folder/f'{i}.png'
        Image.new('RGB',(512,512),(244,230,i)).save(x,pnginfo=metadata)
        row = dict(id=house+'_0',house_id=house,view=0,room_type='Bedroom',x=x.name)
        rows.append(row)
        for j,mode in enumerate(('A0','A','B','C','D')):
            out = folder/f'{i}_{mode}.png'
            Image.new('RGB',(512,512),(90,30*j,60)).save(out,pnginfo=metadata)
            jobs.append(dict(row,mode=mode,split='test',repeat=0,status='ok',input_sha256=sha(x),
                             seed=seed(house,0,0),sha256=sha(out),output=str(out)))
    return rows,jobs


def response(key, respondent):
    answers = {r['token']:[5 if r['mode']=='D' else 3,1,0,-1] for r in key if r['status']=='ok'}
    choices = {r['group']:'none' for r in key if r['status']=='ok'}
    return dict(survey=key[0]['survey'],respondent=respondent,answers=answers,choices=choices)


def test_anonymous(tmp_path):
    from scripts.xl.blind import prepare

    rows,jobs = fake(tmp_path)
    ids = sorted([r['house_id'] for r in rows],key=digest)[:12]
    jobs = [r for r in jobs if not (r['house_id']==ids[1] and r['mode']=='B')]
    for j in jobs:
        if j['house_id']==ids[0]:
            j['status']='refusal'
    prepare(tmp_path,rows,jobs,tmp_path/'survey','a'*64)
    key = list(csv.DictReader((tmp_path/'survey/_system/blind_key.csv').open()))
    assert len(key)==60 and {r['house_id'] for r in key}==set(ids)
    assert sum(r['status']=='ok' for r in key)==54
    assert sum(r['status']=='missing' for r in key)==1
    survey = tmp_path/'survey/blind'
    assert (survey/'preview.jpg').is_file()
    assert len(list(survey.glob('*.png')))==65
    assert not list(survey.glob('*.csv'))
    for path in survey.iterdir():
        assert b'TOP_SECRET' not in path.read_bytes()
    assert 'https://' not in (survey/'index.html').read_text()


def test_integrity(tmp_path):
    from scripts.xl.blind import prepare

    rows,jobs = fake(tmp_path)
    for r in jobs:
        r['sha256']='bad'
    with pytest.raises(ValueError):
        prepare(tmp_path,rows,jobs,tmp_path/'survey','a'*64)
    assert not (tmp_path/'survey/blind').exists()


def test_import(tmp_path):
    from scripts.xl.blind import prepare
    from scripts.xl.blind_stats import summarize

    rows,jobs = fake(tmp_path)
    prepare(tmp_path,rows,jobs,tmp_path/'survey','a'*64)
    key = list(csv.DictReader((tmp_path/'survey/_system/blind_key.csv').open()))
    votes = [response(key,str(i)*32) for i in range(3)]
    result = summarize(key,votes)
    assert result['participants']==3 and result['images_with_three']==60
    assert result['none']==36 and result['agreement']['realism']==1
    assert result['D-A']['realism']['ci95']==[2,2]
    assert summarize(key,[])['D-A']['realism'] is None
    with pytest.raises(ValueError):
        summarize(key,votes+[votes[0]])
    for invalid in [dict(survey='wrong'),dict(choices={}),dict(answers={})]:
        with pytest.raises(ValueError):
            summarize(key,[votes[0]|invalid])
    next(iter(votes[0]['answers'].values()))[0]=6
    with pytest.raises(ValueError):
        summarize(key,votes)
