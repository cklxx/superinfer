import pytest

from superinfer.managers.detokenizer import IncrementalDetokenizer, StopStringMatcher
from superinfer.models.tokenizer import ByteTokenizer

CORPUS = ['hello', '你好，世界🙂', 'e\u0301 café\n日本語', 'a𐍈z', '�']


@pytest.mark.parametrize('text', CORPUS)
def test_utf8_every_split(text):
    ids = tuple(text.encode())
    for cut in range(len(ids) + 1):
        decoder = IncrementalDetokenizer(ByteTokenizer(), True)
        a = decoder.feed(ids[:cut])
        b = decoder.feed(ids[cut:])
        assert a + b + decoder.finish() == text
        assert '\ufffd' not in a + b or '\ufffd' in text
    decoder = IncrementalDetokenizer(ByteTokenizer(), True)
    assert ''.join(decoder.feed((i,)) for i in ids) + decoder.finish() == text


def test_incomplete_utf8_flush_and_empty_special():
    d = IncrementalDetokenizer(ByteTokenizer(), True)
    assert d.feed((0xE4, 256, 0xBD)) == ''
    assert d.finish() == '\ufffd'
    assert d.finish() == ''
    with pytest.raises(ValueError):
        d.feed((1,))


@pytest.mark.parametrize('stop', [('END',), ('停止🙂',), ('abcab', 'bc'), ('aaa', 'aaab'), ('',)])
def test_stop_every_split(stop):
    text = 'prefix ' + stop[0] + ' ignored'
    expected = text[:min((text.index(s) + len(s), text.index(s)) for s in stop if s in text)[1]]
    for cut in range(len(text) + 1):
        matcher = StopStringMatcher(stop)
        a, _ = matcher.feed(text[:cut])
        b, matched = matcher.feed(text[cut:])
        assert a + b + matcher.finish() == expected
        assert matched
        assert matcher.feed('after') == ('', True)
    matcher = StopStringMatcher(stop)
    assert ''.join(matcher.feed(c)[0] for c in text) + matcher.finish() == expected


def test_stop_miss_and_overlaps():
    m = StopStringMatcher(('abcab', 'abcdef'))
    assert m.feed('xabc') == ('x', False)
    assert m.feed('ax') == ('abcax', False)
    assert m.feed('ab') == ('', False)
    assert m.finish() == 'ab'
    m = StopStringMatcher(())
    assert m.feed('unbuffered') == ('unbuffered', False)
