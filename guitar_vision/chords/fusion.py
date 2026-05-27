"""Temporal fusion of CV and audio chord hypotheses.

Per-frame stateless fusion makes the displayed chord pinball whenever the
two sources briefly disagree. Instead, this module maintains a running
score per *sounding* chord that decays exponentially and accumulates
evidence from both pipelines each frame. When both sources vote for the
same chord in the same frame, an agreement bonus amplifies it. The
displayed chord is the argmax of the accumulator.

Properties:
    - If only CV (or only audio) speaks, that source alone drives the
      readout — no pipeline gating.
    - A confident steady source out-paces a noisy oscillating one.
    - When a previously disagreeing source switches to agreement, the
      joint score quickly overtakes the lone holdout — i.e., the system
      converges on agreement as the user's input stabilizes.
    - Stale evidence forgets within ~1 second at 30 fps with decay 0.85.

The CV pipeline reports a *fingered* chord name; the audio pipeline
reports a *sounding* name. We map CV through `capo_math.fingered_to_sounding`
so both sources vote in sounding-space.
"""
from __future__ import annotations

from dataclasses import dataclass

from .candidate import ChordCandidate, Source
from .capo_math import fingered_to_sounding
from .shapes import ChordShape


@dataclass
class FusedResult:
    fingered: str | None        # the shape being played (CV-derived)
    sounding: str | None        # the chord actually heard (= argmax of accumulator)
    confidence: float           # share of accumulator mass held by top chord, in [0, 1]
    capo_fret: int
    shape: ChordShape | None
    source: Source              # "cv" | "audio" | "fused" (depending on what's contributing)
    conflict: bool              # True when CV's most recent top and audio's most recent top differ


class TemporalFuser:
    def __init__(
        self,
        decay: float = 0.85,
        agreement_bonus: float = 0.4,
        cv_weight: float = 1.0,
        audio_weight: float = 1.0,
        min_score_to_display: float = 0.4,
        top_k_per_source: int = 3,
        prune_threshold: float = 1e-3,
    ) -> None:
        # Accumulator keyed by sounding chord name.
        self._scores: dict[str, float] = {}
        # The most recent CV/audio confidence per sounding chord (1-frame memory).
        self._cv_recent: dict[str, float] = {}
        self._audio_recent: dict[str, float] = {}
        # Last-seen voicing per sounding chord: (fingered_name, shape).
        self._shapes: dict[str, tuple[str, ChordShape]] = {}

        self._decay = decay
        self._agreement_bonus = agreement_bonus
        self._w_cv = cv_weight
        self._w_audio = audio_weight
        self._min_score_to_display = min_score_to_display
        self._top_k = top_k_per_source
        self._prune = prune_threshold

    # ------------------------------------------------------------------ #
    def update(
        self,
        cv_candidates: list[ChordCandidate],
        audio_candidates: list[ChordCandidate],
        capo_fret: int = 0,
    ) -> FusedResult | None:
        # 1. Decay all running state, prune negligible entries.
        for store in (self._scores, self._cv_recent, self._audio_recent):
            for k in list(store):
                store[k] *= self._decay
                if store[k] < self._prune:
                    del store[k]

        # 2. CV contributes — map to sounding-space first.
        cv_voted_this_frame: dict[str, float] = {}
        for c in cv_candidates[: self._top_k]:
            sounding = fingered_to_sounding(c.name, capo_fret) or c.name
            self._scores[sounding] = (
                self._scores.get(sounding, 0.0) + c.confidence * self._w_cv
            )
            self._cv_recent[sounding] = max(self._cv_recent.get(sounding, 0.0), c.confidence)
            cv_voted_this_frame[sounding] = c.confidence
            if c.shape is not None:
                prev = self._shapes.get(sounding)
                # Keep the highest-confidence shape we've seen for this sounding chord.
                if prev is None or c.confidence > self._cv_recent.get(sounding, 0.0):
                    self._shapes[sounding] = (c.name, c.shape)

        # 3. Audio contributes — already in sounding-space.
        audio_voted_this_frame: dict[str, float] = {}
        for c in audio_candidates[: self._top_k]:
            self._scores[c.name] = (
                self._scores.get(c.name, 0.0) + c.confidence * self._w_audio
            )
            self._audio_recent[c.name] = max(self._audio_recent.get(c.name, 0.0), c.confidence)
            audio_voted_this_frame[c.name] = c.confidence

        # 4. Agreement bonus — both pipelines named this chord on this frame.
        for name in set(cv_voted_this_frame) & set(audio_voted_this_frame):
            self._scores[name] = self._scores.get(name, 0.0) + self._agreement_bonus

        # 5. Pick the argmax.
        if not self._scores:
            return None
        top_name = max(self._scores, key=self._scores.get)
        top_score = self._scores[top_name]
        if top_score < self._min_score_to_display:
            return None

        total = sum(self._scores.values()) or 1.0
        confidence = top_score / total

        # 6. Determine the fingered name and shape, if CV has ever proposed one
        #    consistent with the winning sounding chord.
        fingered: str | None
        shape: ChordShape | None
        if top_name in self._shapes:
            fingered, shape = self._shapes[top_name]
        else:
            fingered = None
            shape = None

        # 7. Source tag + conflict flag based on this frame's contributions.
        cv_top = _argmax_or_none(cv_voted_this_frame)
        audio_top = _argmax_or_none(audio_voted_this_frame)
        if cv_top is not None and audio_top is not None:
            source: Source = "fused" if cv_top == audio_top else (
                "cv" if cv_top == top_name else "audio"
            )
            conflict = cv_top != audio_top
        elif cv_top is not None:
            source = "cv"
            conflict = False
        elif audio_top is not None:
            source = "audio"
            conflict = False
        else:
            # No new evidence this frame — display whatever the accumulator says,
            # but tag it as "fused" since it's blended history.
            source = "fused"
            conflict = False

        return FusedResult(
            fingered=fingered,
            sounding=top_name,
            confidence=confidence,
            capo_fret=capo_fret,
            shape=shape,
            source=source,
            conflict=conflict,
        )

    # ------------------------------------------------------------------ #
    def reset(self) -> None:
        self._scores.clear()
        self._cv_recent.clear()
        self._audio_recent.clear()
        self._shapes.clear()


def _argmax_or_none(d: dict[str, float]) -> str | None:
    if not d:
        return None
    return max(d, key=d.get)
