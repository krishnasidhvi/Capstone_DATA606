"""The in-browser demo (web/): every text the page shows has a Hindi translation."""
import os
import re
from html.parser import HTMLParser

import i18n

WEB = os.path.join(os.path.dirname(__file__), '..', 'web')


class Translatable(HTMLParser):
    """Inner HTML of every element marked data-t, as the page's keyOf() sees it."""

    def __init__(self, source):
        super().__init__(convert_charrefs=False)
        self.source, self.keys, self.open = source, [], []
        self.feed(source)

    def _offset(self):
        line, col = self.getpos()
        return sum(len(l) for l in self.source.splitlines(True)[:line - 1]) + col

    def handle_starttag(self, tag, attrs):
        if self.open:
            self.open[-1][2] += 1 if self.open[-1][0] == tag else 0
        if 'data-t' in dict(attrs):
            self.open.append([tag, self._offset() + len(self.get_starttag_text()), 0])

    def handle_endtag(self, tag):
        if self.open and self.open[-1][0] == tag:
            if self.open[-1][2]:
                self.open[-1][2] -= 1
            else:
                _, start, _ = self.open.pop()
                self.keys.append(re.sub(r'\s+', ' ', self.source[start:self._offset()].strip()))


def page_keys():
    keys = Translatable(open(os.path.join(WEB, 'index.html'), encoding='utf-8').read()).keys
    script = open(os.path.join(WEB, 'app.js'), encoding='utf-8').read()
    keys += re.findall(r"\b(?:t|status)\('((?:[^'\\]|\\.)+)'", script)
    return keys


def test_page_text_is_found():
    keys = page_keys()
    assert 'Choose a photo' in keys and 'Found {n} plates in {s} s.' in keys
    assert any(k.startswith('A YOLO26s detector') and '<code>' in k for k in keys)
    assert len(keys) > 25


def test_every_page_text_has_hindi():
    missing = [k for k in page_keys() if k not in i18n.HINDI]
    assert missing == []


def test_hindi_keeps_placeholders_and_markup():
    for key in page_keys():
        hindi = i18n.HINDI[key]
        assert sorted(re.findall(r'\{\w+\}', key)) == sorted(re.findall(r'\{\w+\}', hindi)), key
        assert re.findall(r'</?\w+>', key) == re.findall(r'</?\w+>', hindi), key
