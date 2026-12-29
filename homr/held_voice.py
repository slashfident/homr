"""Recover a sustained voice when a rereading puts two beam starts on one beat."""

import copy
from collections.abc import Iterator
from dataclasses import dataclass
from fractions import Fraction

from homr.music_xml.tokens import SymbolChord, group_into_chords
from homr.transformer.vocabulary import EncodedSymbol, empty, split_slur_and_beam

_STEP = Fraction(1, 16)


@dataclass
class _Run:
    start: Fraction
    held: EncodedSymbol
    beam: list[EncodedSymbol]

    def confirms(self, other: "_Run") -> bool:
        # A wrong layer earlier in the bar can delay the whole figure by a note.
        return (
            abs(self.start - other.start) <= _STEP
            and self.held.position == other.held.position
            and self.held.pitch == other.held.pitch
            and [s.pitch for s in self.beam] == [s.pitch for s in other.beam]
        )


def _runs(groups: list[SymbolChord], staff: str, *, witness: bool) -> Iterator[_Run]:
    """Two attacks in separate voices followed by a single four-note beam."""
    events = []
    for group in groups:
        notes = [s for s in group.timed() if s.position.startswith(staff)]
        if notes:
            events.append(SymbolChord(notes, group.start))
    for index in range(len(events) - 3):
        first, *tail = events[index : index + 4]
        if len(first.symbols) != 2 or any(len(g.symbols) != 1 for g in tail):
            continue
        a, b = first.symbols
        if {a.position, b.position} != {staff, staff + "2"} or a.pitch == b.pitch:
            continue
        following = [g.symbols[0] for g in tail]
        if any(s.rhythm != "note_16" for s in following):
            continue
        if [split_slur_and_beam(s.slur)[1] for s in following] != [
            "beamContinue",
            "beamContinue",
            "beamStop",
        ]:
            continue
        # Only the chosen reading must already be rhythmically exact. In a
        # witness the beam can jump between voices, inflating the measure.
        if not witness and any(g.start != first.start + i * _STEP for i, g in enumerate(tail, 1)):
            continue
        for held, moving in ((a, b), (b, a)):
            if moving.rhythm != "note_16" or split_slur_and_beam(moving.slur)[1] != "beamStart":
                continue
            expected = ("note_4", empty) if witness else ("note_16", "beamStart")
            if (held.rhythm, split_slur_and_beam(held.slur)[1]) == expected:
                yield _Run(first.start, held, [moving, *following])


def restore_held_voice(
    symbols: list[EncodedSymbol], readings: list[list[SymbolChord]]
) -> list[EncodedSymbol]:
    """Keep the winning measure's timing, borrowing only a majority-backed hold."""
    if len(readings) < 3:
        return symbols
    groups = group_into_chords(symbols)
    replacements: dict[int, EncodedSymbol] = {}
    for staff in ("upper", "lower"):
        for run in _runs(groups, staff, witness=False):
            votes = sum(
                any(run.confirms(other) for other in _runs(reading, staff, witness=True))
                for reading in readings
            )
            if 2 * votes <= len(readings):
                continue
            held = copy.copy(run.held)
            held.rhythm = "note_4"
            held._duration = None
            held.slur = split_slur_and_beam(held.slur)[0]
            replacements[id(run.held)] = held
            for note in run.beam[1:]:
                moved = copy.copy(note)
                moved.position = run.beam[0].position
                replacements[id(note)] = moved
    if not replacements:
        return symbols
    result = [replacements.get(id(s), s) for s in symbols]
    if [g.start for g in group_into_chords(result)] != [g.start for g in groups]:
        return symbols
    return result
