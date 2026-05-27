from __future__ import annotations

import pytest

from guitar_vision.chords.infer_cv import infer_chord
from guitar_vision.vision.fingers import FingerContact


def _contact(finger: str, string: int, fret: int, conf: float = 0.9) -> FingerContact:
    return FingerContact(
        finger=finger,
        fret=fret,
        string=string,
        press_confidence=conf,
        on_fretboard=True,
    )


def _top(contacts) -> str:
    candidates = infer_chord(contacts)
    assert candidates, "expected at least one candidate"
    return candidates[0].name


# ---------------------------------------------------------------------------
# Open chord recognition (the M1 acceptance set)
# ---------------------------------------------------------------------------

def test_e_major():
    # E: (0, 2, 2, 1, 0, 0) — strings 1, 2, 3 pressed
    contacts = [
        _contact("index",  string=3, fret=1),
        _contact("middle", string=1, fret=2),
        _contact("ring",   string=2, fret=2),
    ]
    assert _top(contacts) == "E"


def test_a_minor():
    # Am: (X, 0, 2, 2, 1, 0) — strings 2, 3, 4 pressed
    contacts = [
        _contact("index",  string=4, fret=1),
        _contact("middle", string=2, fret=2),
        _contact("ring",   string=3, fret=2),
    ]
    assert _top(contacts) == "Am"


def test_d_minor():
    # Dm: (X, X, 0, 2, 3, 1) — strings 3, 4, 5 pressed
    contacts = [
        _contact("index",  string=5, fret=1),
        _contact("middle", string=3, fret=2),
        _contact("ring",   string=4, fret=3),
    ]
    assert _top(contacts) == "Dm"


def test_g_major():
    # G: (3, 2, 0, 0, 0, 3) — strings 0, 1, 5 pressed
    contacts = [
        _contact("middle", string=0, fret=3),
        _contact("index",  string=1, fret=2),
        _contact("ring",   string=5, fret=3),
    ]
    assert _top(contacts) == "G"


def test_c_major():
    # C: (X, 3, 2, 0, 1, 0) — strings 1, 2, 4 pressed
    contacts = [
        _contact("ring",   string=1, fret=3),
        _contact("middle", string=2, fret=2),
        _contact("index",  string=4, fret=1),
    ]
    assert _top(contacts) == "C"


def test_b_minor_barre():
    # Bm: (X, 2, 4, 4, 3, 2)
    contacts = [
        _contact("index",  string=1, fret=2),
        _contact("index",  string=5, fret=2),  # barre — same finger shouldn't matter
        _contact("ring",   string=2, fret=4),
        _contact("pinky",  string=3, fret=4),
        _contact("middle", string=4, fret=3),
    ]
    assert _top(contacts) == "Bm"


def test_power_chord_a5():
    # A5 (A-string root): strings 1 fret 0, string 2 fret 2 — but root is open,
    # so really just one pressed finger at (string=2, fret=2). Power chords
    # are sparse; the matcher should still pick A5.
    contacts = [
        _contact("ring", string=2, fret=2),
    ]
    top = infer_chord(contacts)[0]
    assert "5" in top.name  # some power chord wins; tolerate ambiguity here


# ---------------------------------------------------------------------------
# Robustness: hovering fingers shouldn't break detection
# ---------------------------------------------------------------------------

def test_hovering_finger_is_ignored():
    # E major plus a low-confidence floating finger at (4, 3) that doesn't belong.
    contacts = [
        _contact("index",  string=3, fret=1, conf=0.9),
        _contact("middle", string=1, fret=2, conf=0.9),
        _contact("ring",   string=2, fret=2, conf=0.9),
        _contact("pinky",  string=4, fret=3, conf=0.1),  # hovering / unpressed
    ]
    assert _top(contacts) == "E"


def test_extra_finger_penalises_score():
    # Same fingering as Am but with a real extra finger that DOESN'T match —
    # Am should still rank above unrelated chords because of partial match.
    base = [
        _contact("index",  string=4, fret=1),
        _contact("middle", string=2, fret=2),
        _contact("ring",   string=3, fret=2),
    ]
    with_extra = base + [_contact("pinky", string=5, fret=4)]
    assert infer_chord(base)[0].name == "Am"
    # With the rogue finger, Am may still be top but with lower margin.
    top_with_extra = infer_chord(with_extra)[0]
    assert top_with_extra.name in {"Am", "Am7"}


# ---------------------------------------------------------------------------
# Capo offset
# ---------------------------------------------------------------------------

def test_capo_offsets_shape():
    # E shape with capo on fret 3 → fingers at frets +3 of the E shape.
    # (0+3, 2+3, 2+3, 1+3, 0+3, 0+3) — pressed cells at (1,5),(2,5),(3,4).
    contacts = [
        _contact("index",  string=3, fret=4),
        _contact("middle", string=1, fret=5),
        _contact("ring",   string=2, fret=5),
    ]
    # Without capo offset, this won't match E.
    assert infer_chord(contacts, capo_fret=0)[0].name != "E"
    # With capo_fret=3, the relative frets become E shape exactly.
    assert infer_chord(contacts, capo_fret=3)[0].name == "E"
