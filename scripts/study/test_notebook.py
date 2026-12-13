import nbformat
from pathlib import Path


def test_notebook():
    n=nbformat.read(Path('interior_controlnet.ipynb'),as_version=4)
    nbformat.validate(n)
    code=[c for c in n.cells if c.cell_type=='code']
    assert len(code)>10
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    outputs=[o for c in code for o in c.outputs]
    assert not [o for o in outputs if o.output_type=='error']
    assert sum('image/png' in o.get('data',{}) for o in outputs)>=5
    assert all('/home/' not in c.source for c in code)
    assert 'Traceback (most recent call last)' not in Path('interior_controlnet.html').read_text()
