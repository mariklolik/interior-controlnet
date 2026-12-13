import nbformat
from scripts.publication.notebook import check


def test_rejects_unexecuted():
    import pytest
    with pytest.raises(AssertionError):
        check(nbformat.v4.new_notebook(cells=[nbformat.v4.new_code_cell("1")]))
