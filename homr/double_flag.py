"""Reconcile a disputed flag with the rhythm of both staves."""

import copy
from fractions import Fraction

from homr.music_xml.tokens import (
    SymbolChord,
    end_of,
    fit_overfull_measures,
    group_into_chords,
)
from homr.transformer.vocabulary import EncodedSymbol, empty, split_slur_and_beam

_STEP = Fraction(1, 16)
_THREE = ["beamStart", "beamContinue", "beamStop"]
_FOUR = ["beamStart", "beamContinue", "beamContinue", "beamStop"]


def _voice(groups: list[SymbolChord], position: str) -> list[EncodedSymbol]:
    """One attack at each onset, excluding chords and voice changes."""
    notes = []
    for group in groups:
        found = [s for s in group.timed() if s.position == position]
        if len(found) != 1:
            return []
        notes.append(found[0])
    return notes


def _beam(notes: list[EncodedSymbol], pattern: list[str]) -> bool:
    return (
        all(s.rhythm == "note_16" for s in notes)
        and [split_slur_and_beam(s.slur)[1] for s in notes] == pattern
    )


def _supports(groups: list[SymbolChord], start: Fraction, run: list[EncodedSymbol]) -> bool:
    # Later onsets vary across readings when a note is in the wrong voice.
    # Require the same four pitches in sequence, anchored at the same onset.
    index = next((i for i, g in enumerate(groups) if g.start == start), None)
    if index is None:
        return False
    notes = _voice(groups[index : index + 4], run[0].position)
    return (
        [s.pitch for s in notes] == [s.pitch for s in run]
        and all(s.rhythm == "note_16" for s in notes)
        and split_slur_and_beam(notes[0].slur)[1] == empty
    )


def _candidate(groups: list[SymbolChord], staff: str, opposite: str) -> list[EncodedSymbol]:
    # Two independent flags at the same onset. Only the secondary voice
    # overlaps the next note once the bar has been fitted to its meter.
    run = _voice(groups, staff + "2")
    if not run or run[0].rhythm != "note_8" or split_slur_and_beam(run[0].slur)[1] != empty:
        return []
    if not _beam(run[1:], _THREE) or not _beam(_voice(groups, opposite), _FOUR):
        return []
    other = _voice(groups[::2], staff)
    if not other or other[0].rhythm != "note_8" or split_slur_and_beam(other[0].slur)[1] != empty:
        return []
    if other[0].pitch == run[0].pitch:
        return []
    if any(s.position == staff for s in groups[1].timed()):
        return []
    return run


def _fitted(symbols: list[EncodedSymbol], target: Fraction) -> list[SymbolChord]:
    groups = [g for g in group_into_chords(symbols) if g.is_notes()]
    fit_overfull_measures(groups, target, [])
    return groups


def restore_double_flag(
    symbols: list[EncodedSymbol], readings: list[list[SymbolChord]], target: Fraction
) -> list[EncodedSymbol]:
    """Shorten an overlapping eighth only with independent sixteenth-note evidence."""
    if len(readings) < 4 or not any(s.rhythm == "note_8" for s in symbols):
        return symbols
    groups = _fitted(symbols, target)
    if end_of(groups, target) != target:
        return symbols
    replacements: dict[int, EncodedSymbol] = {}
    for index in range(len(groups) - 3):
        beat = groups[index : index + 4]
        start = beat[0].start
        if start % (4 * _STEP) or any(g.start != start + i * _STEP for i, g in enumerate(beat)):
            continue
        for staff, opposite in (("lower", "upper"), ("upper", "lower")):
            run = _candidate(beat, staff, opposite)
            if not run or sum(_supports(r, start, run) for r in readings) < 3:
                continue
            note = copy.copy(run[0])
            note.rhythm = "note_16"
            note._duration = None
            replacements[id(run[0])] = note
    if not replacements:
        return symbols
    result = [replacements.get(id(s), s) for s in symbols]
    fitted = _fitted(result, target)
    if end_of(fitted, target) != target or [g.start for g in fitted] != [g.start for g in groups]:
        return symbols
    return result
