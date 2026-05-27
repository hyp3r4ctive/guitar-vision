from __future__ import annotations

from dataclasses import dataclass


# Convention: strings indexed 0..5, low E to high e.
# Fret value per string: int >= 1 = pressed fret, 0 = open, None = muted/not strummed.
StringFretPattern = tuple[int | None, ...]


@dataclass(frozen=True)
class ChordShape:
    name: str              # e.g., "C", "Am", "F#m", "G7"
    frets: StringFretPattern  # length 6, low E → high e
    barre: bool = False    # True for barre/movable shapes
    root_string: int = 0   # which string carries the root (for capo math sanity)

    @property
    def pressed_cells(self) -> list[tuple[int, int]]:
        """List of (string, fret) cells with finger contact (excludes open & muted)."""
        return [(s, f) for s, f in enumerate(self.frets) if f is not None and f > 0]

    @property
    def open_strings(self) -> list[int]:
        return [s for s, f in enumerate(self.frets) if f == 0]

    @property
    def muted_strings(self) -> list[int]:
        return [s for s, f in enumerate(self.frets) if f is None]


# ---------------------------------------------------------------------------
# Open & first-position chord library
# ---------------------------------------------------------------------------

# These cover the M1 acceptance set (E, Am, Dm, G, C, F, Bm, A5) plus the
# common neighbors that get confused with them. Add more as needed; the
# matcher scales linearly with the size of this list.
_OPEN_CHORDS: list[ChordShape] = [
    # Major triads (open / first-position)
    ChordShape("C",  (None, 3, 2, 0, 1, 0)),
    ChordShape("D",  (None, None, 0, 2, 3, 2)),
    ChordShape("E",  (0, 2, 2, 1, 0, 0)),
    ChordShape("F",  (1, 3, 3, 2, 1, 1), barre=True),
    ChordShape("G",  (3, 2, 0, 0, 0, 3)),
    ChordShape("A",  (None, 0, 2, 2, 2, 0)),
    ChordShape("B",  (None, 2, 4, 4, 4, 2), barre=True),

    # Minor triads
    ChordShape("Am", (None, 0, 2, 2, 1, 0)),
    ChordShape("Bm", (None, 2, 4, 4, 3, 2), barre=True),
    ChordShape("Cm", (None, 3, 5, 5, 4, 3), barre=True),
    ChordShape("Dm", (None, None, 0, 2, 3, 1)),
    ChordShape("Em", (0, 2, 2, 0, 0, 0)),
    ChordShape("F#m",(2, 4, 4, 2, 2, 2), barre=True),
    ChordShape("Gm", (3, 5, 5, 3, 3, 3), barre=True),

    # Dominant 7
    ChordShape("C7", (None, 3, 2, 3, 1, 0)),
    ChordShape("D7", (None, None, 0, 2, 1, 2)),
    ChordShape("E7", (0, 2, 0, 1, 0, 0)),
    ChordShape("G7", (3, 2, 0, 0, 0, 1)),
    ChordShape("A7", (None, 0, 2, 0, 2, 0)),
    ChordShape("B7", (None, 2, 1, 2, 0, 2)),

    # Maj7
    ChordShape("Cmaj7", (None, 3, 2, 0, 0, 0)),
    ChordShape("Dmaj7", (None, None, 0, 2, 2, 2)),
    ChordShape("Fmaj7", (None, 3, 3, 2, 1, 0)),
    ChordShape("Gmaj7", (3, 2, 0, 0, 0, 2)),
    ChordShape("Amaj7", (None, 0, 2, 1, 2, 0)),

    # Min7
    ChordShape("Am7", (None, 0, 2, 0, 1, 0)),
    ChordShape("Dm7", (None, None, 0, 2, 1, 1)),
    ChordShape("Em7", (0, 2, 0, 0, 0, 0)),

    # sus2 / sus4
    ChordShape("Dsus2", (None, None, 0, 2, 3, 0)),
    ChordShape("Dsus4", (None, None, 0, 2, 3, 3)),
    ChordShape("Asus2", (None, 0, 2, 2, 0, 0)),
    ChordShape("Asus4", (None, 0, 2, 2, 3, 0)),
    ChordShape("Esus4", (0, 2, 2, 2, 0, 0)),
]


# Power chord templates — root on string 0 or string 1, two-note (root + 5th).
# These are movable. We generate one for each root fret 0..12.
def _power_chord_shapes() -> list[ChordShape]:
    notes = ["E", "F", "F#", "G", "G#", "A", "A#", "B", "C", "C#", "D", "D#"]
    shapes: list[ChordShape] = []
    # Low-E-rooted power chords: low E at fret N, A string at fret N+2
    for fret in range(0, 13):
        root = notes[fret % 12]
        frets: StringFretPattern = (
            fret, fret + 2, None, None, None, None
        )
        shapes.append(ChordShape(f"{root}5", frets, barre=False, root_string=0))
    # A-string-rooted power chords
    a_notes = ["A", "A#", "B", "C", "C#", "D", "D#", "E", "F", "F#", "G", "G#"]
    for fret in range(0, 13):
        root = a_notes[fret % 12]
        frets = (None, fret, fret + 2, None, None, None)
        # Name conflict with low-E version: keep the unique frets-tuple.
        shapes.append(ChordShape(f"{root}5", frets, barre=False, root_string=1))
    return shapes


ALL_SHAPES: list[ChordShape] = _OPEN_CHORDS + _power_chord_shapes()


def shapes_by_name(name: str) -> list[ChordShape]:
    """All shape variants registered under a given chord name (e.g., multiple voicings)."""
    return [s for s in ALL_SHAPES if s.name == name]
