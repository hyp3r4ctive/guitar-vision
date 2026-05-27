from __future__ import annotations

from guitar_vision.chords.candidate import ChordCandidate
from guitar_vision.chords.fusion import TemporalFuser
from guitar_vision.chords.shapes import shapes_by_name


def _cv(name: str, conf: float = 0.9) -> ChordCandidate:
    shapes = shapes_by_name(name)
    shape = shapes[0] if shapes else None
    return ChordCandidate(name=name, score=conf, confidence=conf, source="cv", shape=shape)


def _audio(name: str, conf: float = 0.9) -> ChordCandidate:
    return ChordCandidate(name=name, score=conf, confidence=conf, source="audio", shape=None)


# ---------------------------------------------------------------------- #
# Either source alone drives display
# ---------------------------------------------------------------------- #

def test_no_candidates_returns_none():
    f = TemporalFuser()
    assert f.update([], []) is None


def test_cv_only_silent_fingering():
    """Silent fingering — only CV produces a candidate."""
    f = TemporalFuser()
    # Feed a few frames so the score crosses the display threshold.
    for _ in range(3):
        result = f.update([_cv("C", 0.8)], [])
    assert result is not None
    assert result.fingered == "C"
    assert result.sounding == "C"
    assert result.source == "cv"
    assert not result.conflict
    assert result.shape is not None


def test_audio_only_hand_off_camera():
    """Strumming with hand off-camera — only audio produces a candidate."""
    f = TemporalFuser()
    for _ in range(3):
        result = f.update([], [_audio("D", 0.8)])
    assert result is not None
    assert result.fingered is None
    assert result.sounding == "D"
    assert result.source == "audio"
    assert not result.conflict


def test_cv_only_applies_capo_to_sounding():
    """Silent C-shape with capo on fret 3 should sound as D#."""
    f = TemporalFuser()
    for _ in range(3):
        result = f.update([_cv("C", 0.8)], [], capo_fret=3)
    assert result is not None
    assert result.fingered == "C"
    assert result.sounding == "D#"
    assert result.capo_fret == 3


# ---------------------------------------------------------------------- #
# Agreement & disagreement
# ---------------------------------------------------------------------- #

def test_agreement_boosts_confidence():
    """When CV and audio both vote for the same chord on the same frame,
    the agreement bonus amplifies that chord above either alone."""
    f_agree = TemporalFuser()
    f_solo = TemporalFuser()
    for _ in range(5):
        r_agree = f_agree.update([_cv("C", 0.6)], [_audio("C", 0.6)])
        r_solo = f_solo.update([_cv("C", 0.6)], [])
    assert r_agree.sounding == "C"
    assert r_solo.sounding == "C"
    # Agreement path has both contributions + bonus → larger share of mass.
    assert r_agree.confidence >= r_solo.confidence


def test_agreement_with_capo():
    """CV fingers C, audio hears D#, capo on 3 — these agree via capo math."""
    f = TemporalFuser()
    for _ in range(5):
        result = f.update([_cv("C", 0.7)], [_audio("D#", 0.7)], capo_fret=3)
    assert result is not None
    assert result.source == "fused"
    assert not result.conflict
    assert result.fingered == "C"
    assert result.sounding == "D#"


def test_disagreement_flagged_when_present_same_frame():
    f = TemporalFuser()
    result = f.update([_cv("C", 0.7)], [_audio("G", 0.7)])
    assert result is not None
    assert result.conflict


# ---------------------------------------------------------------------- #
# Temporal convergence — the key user request
# ---------------------------------------------------------------------- #

def test_initial_disagreement_resolves_to_agreement():
    """Brief disagreement washes out as both sources start agreeing.

    Frame 0: CV says C high, audio says G medium → C leads.
    Frames 1+: audio switches to agreeing with C → C dominates and stays.
    """
    f = TemporalFuser()
    f.update([_cv("C", 0.7)], [_audio("G", 0.6)])
    for _ in range(8):
        r = f.update([_cv("C", 0.7)], [_audio("C", 0.7)])
    assert r is not None
    assert r.sounding == "C"
    assert not r.conflict
    # The agreement boost over many frames should make C the dominant share.
    assert r.confidence > 0.6


def test_steady_audio_overtakes_oscillating_cv():
    """Audio is consistent on Am while CV pinballs between near-tied options.
    The steady source should win out over time."""
    f = TemporalFuser()
    for i in range(20):
        cv_name = "Am" if i % 2 == 0 else "C"
        f.update([_cv(cv_name, 0.55)], [_audio("Am", 0.75)])
    r = f.update([_cv("C", 0.55)], [_audio("Am", 0.75)])
    assert r is not None
    assert r.sounding == "Am"


def test_chord_change_takes_over_within_about_a_second():
    """User switches from C to G; after enough frames the display should follow."""
    f = TemporalFuser()
    # 15 frames on C — build up a strong lead.
    for _ in range(15):
        f.update([_cv("C", 0.8)], [_audio("C", 0.8)])
    # Now switch: CV and audio both say G.
    last = None
    frames_until_switch = 0
    for i in range(40):
        last = f.update([_cv("G", 0.8)], [_audio("G", 0.8)])
        if last is not None and last.sounding == "G":
            frames_until_switch = i + 1
            break
    assert last is not None
    assert last.sounding == "G"
    # Should switch within ~30 frames (~1 second at 30 fps) thanks to decay.
    assert frames_until_switch <= 30


def test_silence_decays_old_chord():
    """After enough silent frames with no input, the previous chord should
    drop below the display threshold."""
    f = TemporalFuser()
    for _ in range(5):
        f.update([_cv("C", 0.8)], [_audio("C", 0.8)])
    last = None
    for _ in range(40):
        last = f.update([], [])
    # After many empty frames the accumulator should have decayed below
    # the min-score-to-display threshold.
    assert last is None
