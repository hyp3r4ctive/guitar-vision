"""Fingered chord → sounding chord transposition for a capo."""
from __future__ import annotations


_PITCH_CLASS: dict[str, int] = {
    "C": 0, "B#": 0,
    "C#": 1, "Db": 1,
    "D": 2,
    "D#": 3, "Eb": 3,
    "E": 4, "Fb": 4,
    "F": 5, "E#": 5,
    "F#": 6, "Gb": 6,
    "G": 7,
    "G#": 8, "Ab": 8,
    "A": 9,
    "A#": 10, "Bb": 10,
    "B": 11, "Cb": 11,
}

_SHARP_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")


def parse_chord_name(name: str) -> tuple[str, str]:
    """Split "C#m7" → ("C#", "m7"). Returns ("", "") if unparseable."""
    if not name:
        return ("", "")
    n = name.strip()
    # Root may be 1 or 2 chars (with accidental).
    if len(n) >= 2 and n[1] in ("#", "b"):
        root = n[:2]
        quality = n[2:]
    else:
        root = n[:1]
        quality = n[1:]
    if root not in _PITCH_CLASS:
        return ("", "")
    return (root, quality)


def transpose_chord(name: str, semitones: int) -> str:
    """Transpose a chord name up by `semitones`. Returns "" if unparseable."""
    root, quality = parse_chord_name(name)
    if not root:
        return ""
    pc = (_PITCH_CLASS[root] + semitones) % 12
    return _SHARP_NAMES[pc] + quality


def fingered_to_sounding(fingered_name: str, capo_fret: int) -> str:
    """Given the chord shape the player is fingering and the capo fret,
    return the chord that actually sounds.

    With a capo on fret N, every fretted note shifts up by N semitones.
    So if the player fingers a C major shape with a capo on fret 3, the
    sounding chord is C → D# (3 semitones up) = Eb major. Returned with
    sharps by convention: "D#".
    """
    if capo_fret <= 0:
        return fingered_name
    return transpose_chord(fingered_name, capo_fret)
