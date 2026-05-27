from __future__ import annotations

import pytest

from guitar_vision.chords.capo_math import (
    fingered_to_sounding,
    parse_chord_name,
    transpose_chord,
)


@pytest.mark.parametrize(
    "name, expected",
    [
        ("C", ("C", "")),
        ("Am", ("A", "m")),
        ("C#m7", ("C#", "m7")),
        ("Dbmaj7", ("Db", "maj7")),
        ("F#dim", ("F#", "dim")),
        ("G7", ("G", "7")),
        ("", ("", "")),
        ("Hsus2", ("", "")),  # H is not a valid root in this convention
    ],
)
def test_parse_chord_name(name, expected):
    assert parse_chord_name(name) == expected


@pytest.mark.parametrize(
    "name, semitones, expected",
    [
        ("C", 0, "C"),
        ("C", 1, "C#"),
        ("C", 3, "D#"),
        ("C", 12, "C"),         # full octave wraps
        ("Am", 5, "Dm"),
        ("G7", 7, "D7"),
        ("Bm", 2, "C#m"),
        ("Eb", 2, "F"),         # flat root → sharp output
        ("F#m7", 3, "Am7"),
    ],
)
def test_transpose_chord(name, semitones, expected):
    assert transpose_chord(name, semitones) == expected


def test_fingered_to_sounding_no_capo():
    assert fingered_to_sounding("C", 0) == "C"


def test_fingered_to_sounding_capo_3_c_shape_is_d_sharp():
    # C major shape with capo on fret 3 → D# major.
    assert fingered_to_sounding("C", 3) == "D#"


def test_fingered_to_sounding_capo_2_g_shape_is_a():
    assert fingered_to_sounding("G", 2) == "A"


def test_fingered_to_sounding_minor_quality_preserved():
    assert fingered_to_sounding("Am", 5) == "Dm"
