"""Turn the plate reader's per-character probabilities into text, optionally
forcing the reading into a known plate format.

The reader predicts each character slot independently. On a blurry plate it
can pick a letter where only a digit is possible (`B` for `8`, `D` for `0`),
or an impossible state code. Knowing the format fixes many of these: for each
layout the format allows, take the most likely letter or digit in every slot,
then keep the layout whose characters are most likely overall.

Indian formats (Motor Vehicles Act and the Bharat series):
    MH 12 AB 1234   state code, 1-2 digit district, 0-3 letters, 4 digits
    22 BH 1234 AA   year, BH, 4 digits, 1-2 letters
"""
import re

import numpy as np

INDIAN_STATE_CODES = (
    'AN AP AR AS BR CG CH DD DL DN GA GJ HP HR JH JK KA KL LA LD MH ML MN MP MZ NL '
    'OD OR PB PY RJ SK TN TR TS UK UP WB').split()

INDIAN_PATTERN = re.compile(r'^([A-Z]{2}\d{1,2}[A-Z]{0,3}\d{4}|\d{2}BH\d{4}[A-Z]{1,2})$')

# Auto mode uses the Indian reading only if it is nearly as likely as the
# unconstrained one: at most this much lower mean log-probability per slot.
AUTO_MAX_GAP = 0.35


def greedy(probs, alphabet, pad_char):
    """Most likely character in each slot. Returns (text, per-character probabilities)."""
    idx = probs.argmax(-1)
    text = ''.join(alphabet[i] for i in idx).rstrip(pad_char)
    return text, probs[np.arange(len(idx)), idx][:len(text)]


def _layouts(slots):
    """Character classes per slot ('L' letter, 'D' digit, or a fixed letter) for every Indian layout."""
    for district in (1, 2):
        for series in (0, 1, 2, 3):
            layout = ['L', 'L'] + ['D'] * district + ['L'] * series + ['D'] * 4
            if len(layout) <= slots:
                yield layout, True
    for suffix in (1, 2):
        layout = ['D', 'D', 'B', 'H'] + ['D'] * 4 + ['L'] * suffix
        if len(layout) <= slots:
            yield layout, False


def indian(probs, alphabet, pad_char):
    """Most likely reading that fits an Indian format.

    Returns (text, per-character probabilities, mean log-probability per slot)."""
    logp = np.log(np.clip(probs, 1e-9, 1.0))
    slots = len(logp)
    digits = [alphabet.index(c) for c in '0123456789' if c in alphabet]
    letters = [alphabet.index(c) for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ' if c in alphabet]
    pad = alphabet.index(pad_char)
    # Best valid state code for the first two slots.
    state = max(INDIAN_STATE_CODES, key=lambda s: logp[0, alphabet.index(s[0])] + logp[1, alphabet.index(s[1])])
    best = None
    for layout, has_state in _layouts(slots):
        chosen = []
        for i, kind in enumerate(layout):
            if has_state and i < 2:
                chosen.append(alphabet.index(state[i]))
            elif kind in ('L', 'D'):
                options = letters if kind == 'L' else digits
                chosen.append(options[int(np.argmax(logp[i, options]))])
            else:
                chosen.append(alphabet.index(kind))
        score = sum(logp[i, c] for i, c in enumerate(chosen)) + logp[len(chosen):, pad].sum()
        if best is None or score > best[0]:
            best = (score, chosen)
    score, chosen = best
    text = ''.join(alphabet[c] for c in chosen)
    return text, probs[np.arange(len(chosen)), chosen], score / slots


def decode(probs, alphabet, pad_char, plate_format='auto'):
    """Read one plate from its (slots, alphabet) probabilities.

    plate_format: 'any' (no rule), 'india' (always an Indian format) or 'auto'
    (the Indian reading when it is nearly as likely as the unconstrained one,
    so other countries' plates are left alone).
    Returns (text, per-character probabilities, matched format or None)."""
    text, char_probs = greedy(probs, alphabet, pad_char)
    if plate_format == 'any':
        return text, char_probs, None
    in_text, in_probs, in_score = indian(probs, alphabet, pad_char)
    if plate_format == 'india':
        return in_text, in_probs, 'India'
    free_score = np.log(np.clip(probs.max(-1), 1e-9, 1.0)).mean()
    if free_score - in_score <= AUTO_MAX_GAP:
        return in_text, in_probs, 'India'
    return text, char_probs, None
