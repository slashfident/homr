"""Keep a beamed run in its own voice when the other voice has a full-beat rest."""

import copy
from fractions import Fraction

from homr.music_xml.tokens import SymbolChord, length
from homr.rereading import Measure, fit_measure
from homr.transformer.vocabulary import (
    EncodedSymbol,
    is_lower_position,
    split_slur_and_beam,
)


def _misplaced(beat: list[SymbolChord], rest: EncodedSymbol) -> tuple[EncodedSymbol, str] | None:
    """Find one inner note labelled with the resting voice, on the same staff."""
    notes = []
    step = length(rest) / 4
    for i, group in enumerate(beat):
        on_staff = [
            s
            for s in group.timed()
            if s is not rest and is_lower_position(s.position) == is_lower_position(rest.position)
        ]
        if len(on_staff) != 1 or group.start != beat[0].start + i * step:
            return None
        note = on_staff[0]
        if not note.rhythm.startswith("note") or length(note) != step:
            return None
        notes.append(note)
    if [split_slur_and_beam(s.slur)[1] for s in notes] != [
        "beamStart",
        "beamContinue",
        "beamContinue",
        "beamStop",
    ]:
        return None
    other = notes[0].position
    if other == rest.position or notes[-1].position != other:
        return None
    if {s.position for s in notes[1:3]} != {other, rest.position}:
        return None
    return next(s for s in notes if s.position == rest.position), other


def repair_beam_over_rest(measure: Measure, target: Fraction | None) -> Measure | None:
    """Try one voice change in a fitted bar, retaining every onset and duration."""
    if target is None or measure.end != target or not measure.breaks:
        return None
    for index in range(len(measure.groups) - 3):
        beat = measure.groups[index : index + 4]
        for rest in beat[0].timed():
            if rest.rhythm != "rest_4":
                continue
            change = _misplaced(beat, rest)
            if change is None:
                continue
            note, position = change
            moved = copy.copy(note)
            moved.position = position
            result = [moved if s is note else s for s in measure.symbols]
            trial = fit_measure(Measure(result, measure.clefs), target)
            if trial.end != target or trial.breaks >= measure.breaks:
                continue
            if [g.start for g in trial.groups] == [g.start for g in measure.groups]:
                return trial
    return None
