from scripts.publication.document import quote,table,format_ci


def test_caption():
    assert quote('a"b')=='#text("a\\"b")'
    assert '0.552' in format_ci([.5521,.44,.68])
    assert '#table(' in table(['A','B'],[['one','two']])
