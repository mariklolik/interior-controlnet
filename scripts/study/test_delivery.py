from pathlib import Path
import json
import pandas as pd
from zipfile import ZipFile
from bs4 import BeautifulSoup
from design import run,system
from selection import sha


def test_delivery():
    doc=BeautifulSoup(Path('interior_controlnet.html').read_text(),'html.parser')
    assert len(doc.select('img[src^="data:image"]'))>=10
    manifest=json.loads((system/'manifest.json').read_text())
    for name,value in manifest['files'].items():
        assert sha(name)==value
    assert manifest['tests']==4800
    with ZipFile('blind.zip') as archive:
        assert not archive.testzip() and len(archive.namelist())==194
        assert 'blind_key.csv' not in archive.namelist()
        for token in pd.read_csv(run/'blind/template.csv',dtype=str).token:
            assert token+'.png' in archive.namelist() and token+'_x.png' in archive.namelist()
    with ZipFile('report.zip') as archive:
        assert not archive.testzip() and 'interior_controlnet.ipynb' in archive.namelist()
        assert not any(n.startswith(('weights/','/')) or '..' in Path(n).parts for n in archive.namelist())
