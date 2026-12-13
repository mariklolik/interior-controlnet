from screen import status, schema, classify
from jsonschema import validate
import pytest


def test_screen():
    row={k:'no' for k in schema['required']}
    row.update(scene='photo',room='living_space',furniture='none',evidence='Пустая комната')
    validate(row,schema)
    assert status(row)=='accept'
    assert status(row|dict(evidence='Виден диван'))=='review'
    assert status(row|dict(window='uncertain'))=='accept'
    assert status(row|dict(privacy_risk='uncertain'))=='review'
    assert status(row|dict(scene='render'))=='reject'
    with pytest.raises(Exception):
        validate(row|dict(invalid=1),schema)
