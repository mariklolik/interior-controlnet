import json
from pathlib import Path
from zipfile import ZIP_DEFLATED,ZipFile
import pandas as pd

from design import data,run,system,read
from selection import sha


def archive(name,files,base=Path('.')):
    with ZipFile(name,'w',compression=ZIP_DEFLATED,compresslevel=2) as out:
        for path in sorted(files):
            assert path.is_file() and not path.is_symlink() and path.resolve().is_relative_to(Path.cwd())
            out.write(path,path.relative_to(base))


def main():
    rows=pd.read_csv(run/'results.csv')
    tests=rows[rows.split.isin(['test','test_openings'])]
    assert len(tests)==4800 and len(rows)==4960
    assert not tests.duplicated(['split','id','seed','mode']).any()
    assert tests.groupby(['split','id','seed'])['mode'].nunique().eq(4).all()
    report=Path('interior_controlnet.ipynb')
    files={report,report.with_suffix('.html'),Path('README.md'),data/'preview.jpg',data/'README.md',
           system/'reload.png',system/'errors.json',system/'blind_key.csv',system/'report_files.json',
           system/'metrics/calibration/objects.jsonl',system/'metrics/calibration/ranges.json'}
    for base,masks in [(run,['*.csv','editor/*','validation_gallery.jpg']),
                      (system,['*.jsonl','*.yaml','*.sha256','editor/*/training.jsonl']),
                      (data,['*.jsonl','_system/validation.json','_system/manifest.json']),
                      (Path('scripts'),['*/*.py','*/*.txt','*/*.json','*/*.sh','*/SHA256SUMS','*/*.html'])]:
        for mask in masks:
            files.update(base.glob(mask))
    files.update(map(Path,json.loads((system/'report_files.json').read_text())))
    files.update(data/r['x'] for r in read(system/'validation.jsonl')[:8])
    files.add(Path(rows[(rows.split=='adapted')&(rows['mode']=='D')].iloc[0].path))
    sample=read(data/'train.jsonl')[0]
    files.update((data/sample['geometry']).parent.glob('*'))
    metadata=dict(tests=len(tests),houses=tests.house_id.nunique(),rows=len(rows),seeds=[17,42,123],
                  errors=len(json.loads((system/'errors.json').read_text())),real_photos=0,ratings=0,
                  files={str(p):sha(p) for p in sorted(files)})
    manifest=system/'manifest.json'
    manifest.write_text(json.dumps(metadata,indent=2))
    archive('report.zip',files|{manifest})
    blind=run/'blind'
    archive('blind.zip',{blind/'index.html',blind/'template.csv',*blind.glob('*.png')},blind)
    archive('editor.zip',set((run/'editor').glob('*')),run/'editor')
    print(len(files),'files in report',metadata['houses'],'test houses')


if __name__=='__main__':
    main()
