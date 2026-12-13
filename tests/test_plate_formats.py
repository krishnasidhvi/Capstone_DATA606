import numpy as np
import pytest

import plate_formats as pf

ALPHABET = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ_'


def probs_for(*slots):
    """Slot probabilities: each slot is a dict {char: prob}; the rest is spread thinly."""
    p = np.full((10, len(ALPHABET)), 1e-4)
    for i, slot in enumerate(slots):
        for ch, v in slot.items():
            p[i, ALPHABET.index(ch)] = v
    for i in range(len(slots), 10):
        p[i, ALPHABET.index('_')] = 0.99
    return p / p.sum(-1, keepdims=True)


def plain(text):
    return probs_for(*[{c: 0.97} for c in text])


def test_greedy_reads_most_likely_characters():
    assert pf.greedy(plain('FAG643'), ALPHABET, '_')[0] == 'FAG643'


def test_indian_rule_fixes_letter_digit_mixups():
    # MH12AB1050 read with D for 0 and S for 5 in the four-digit block
    p = probs_for({'M': .9}, {'H': .9}, {'1': .9}, {'2': .9}, {'A': .9}, {'B': .9},
                  {'1': .9}, {'D': .5, '0': .45}, {'S': .55, '5': .4}, {'0': .9})
    assert pf.decode(p, ALPHABET, '_', 'any')[0] == 'MH12AB1DS0'
    text, char_probs, region = pf.decode(p, ALPHABET, '_', 'india')
    assert (text, region) == ('MH12AB1050', 'India')
    assert len(char_probs) == len(text)


def test_indian_rule_picks_a_real_state_code():
    p = probs_for({'H': .6, 'M': .3}, {'H': .9}, {'1': .9}, {'2': .9}, {'A': .9}, {'B': .9},
                  {'1': .9}, {'2': .9}, {'3': .9}, {'4': .9})
    assert pf.decode(p, ALPHABET, '_', 'india')[0] == 'MH12AB1234'


@pytest.mark.parametrize('text', ['FAG643', '51F59881', 'AB12CDE', '7ABC123'])
def test_auto_leaves_other_countries_alone(text):
    assert pf.decode(plain(text), ALPHABET, '_', 'auto')[0] == text


@pytest.mark.parametrize('text', ['MH12AB1234', 'DL3CAB1234', 'KA51Z1234', '22BH1234AA'])
def test_auto_keeps_valid_indian_plates(text):
    assert pf.INDIAN_PATTERN.match(text)
    got, _, region = pf.decode(plain(text), ALPHABET, '_', 'auto')
    assert (got, region) == (text, 'India')
