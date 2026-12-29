"""
Uses the beams to repair notes which don't fit to them.

The transformer reads the beam of every note. A beam which continues or ends without a
start tells that the note which starts it is missing or was read as an unbeamed quarter,
and the last note of a beam which leaves a gap has the wrong value. Every repair is only
taken if the beams, and the voices of the measure, fit better with it.
"""

import copy
from collections.abc import Iterable
from dataclasses import dataclass
from fractions import Fraction
from itertools import groupby

from homr.bass_beam import repair_beam_over_rest
from homr.music_xml.tokens import end_of, is_timed, length
from homr.rereading import Measure, fit_measure
from homr.transformer.vocabulary import (
    OCTAVE_SHIFT_STOP,
    EncodedSymbol,
    Vocabulary,
    empty,
    is_lower_position,
    nonote,
    split_slur_and_beam,
)

_VALUES = Vocabulary().rhythm


@dataclass
class _Event:
    """A note or rest and where it starts, both notes of a chord are events"""

    symbol: EncodedSymbol
    start: Fraction

    @property
    def end(self) -> Fraction:
        return self.start + length(self.symbol)

    @property
    def beam(self) -> str:
        return split_slur_and_beam(self.symbol.slur)[1]

    @property
    def is_note(self) -> bool:
        return self.symbol.rhythm.startswith("note") and self.symbol.pitch not in (nonote, empty)


def _events(measure: Measure) -> list[_Event]:
    return [_Event(s, g.start) for g in measure.groups for s in g.timed()]


def _beams_without_start(events: list[_Event]) -> list[_Event]:
    """
    The first notes of beams whose start is missing. A beam can go on in another position,
    also on the other staff, if it doesn't go on in its own.
    """
    result = []
    open_beams: dict[str, Fraction] = {}  # The end of the last note by position
    for start, group in groupby(events, key=lambda e: e.start):
        beamed = [e for e in group if e.is_note and e.beam not in (empty, nonote)]
        starts = [e for e in beamed if e.beam == "beamStart"]
        others = [e for e in beamed if e.beam != "beamStart"]
        own = [e for e in others if e.symbol.position in open_beams]
        moved = [e for e in others if e.symbol.position not in open_beams]
        for event in own:
            if event.beam == "beamStop":
                open_beams.pop(event.symbol.position, None)
            else:
                open_beams[event.symbol.position] = event.end
        own_positions = {e.symbol.position for e in own}
        for event in moved:
            position = event.symbol.position
            free = [p for p, end in open_beams.items() if end == start and p not in own_positions]
            free.sort(key=lambda p: is_lower_position(p) != is_lower_position(position))
            if free:
                del open_beams[free[0]]
            else:
                result.append(event)
            if event.beam != "beamStop":
                open_beams[position] = event.end
                own_positions.add(position)
        for event in starts:
            open_beams[event.symbol.position] = event.end
    return result


def _with(symbol: EncodedSymbol, rhythm: str, beam: str | None = None) -> EncodedSymbol:
    result = copy.copy(symbol)
    result.rhythm = rhythm
    result._duration = None
    if beam is not None:
        slur, _ = split_slur_and_beam(symbol.slur)
        result.slur = beam if slur in (empty, nonote) else f"{beam}_{slur}"
    return result


def _replace(
    measure: Measure, target: Fraction | None, old: EncodedSymbol, new: list[EncodedSymbol]
) -> Measure:
    symbols: list[EncodedSymbol] = []
    for symbol in measure.symbols:
        symbols.extend(new if symbol is old else [symbol])
    return fit_measure(Measure(symbols, measure.clefs), target)


def _shorten_quarter(measure: Measure, target: Fraction | None) -> Measure | None:
    """A quarter which sounds into a beam without a start is the start of that beam."""
    if measure.breaks == 0:
        return None
    events = _events(measure)
    for first in _beams_without_start(events):
        if any(
            e.symbol.rhythm.startswith("rest")
            and (e.symbol.position, e.end) == (first.symbol.position, first.start)
            for e in events
        ):
            continue  # The beam starts after the rest
        value = length(first.symbol)
        for event in events:
            if not event.is_note or event.symbol.rhythm != "note_4":
                continue
            same_position = event.symbol.position == first.symbol.position
            crosses = is_lower_position(event.symbol.position) != is_lower_position(
                first.symbol.position
            )
            if same_position and any(
                e.symbol.position == event.symbol.position and event.start < e.start < first.start
                for e in events
            ):
                continue
            # The notes of a position wait for each other
            waits = same_position and first.start == event.end
            if not waits and not (
                (same_position or crosses) and first.start == event.start + value
            ):
                continue
            trial = _replace(
                measure,
                target,
                event.symbol,
                [_with(event.symbol, first.symbol.rhythm, "beamStart")],
            )
            is_better = len(_beams_without_start(_events(trial))) < len(
                _beams_without_start(events)
            )
            if waits:
                is_better = is_better and trial.end == target != measure.end
            elif trial.end != measure.end:
                continue
            if is_better:
                return trial
    return None


def _lengthen_last_of_beam(measure: Measure, target: Fraction | None) -> Measure | None:
    """The last note of a beam of equal notes isn't half as long if that leaves a gap."""
    before: dict[str, _Event] = {}
    for event in _events(measure):
        position = event.symbol.position
        previous = before.get(position)
        before[position] = event
        if not event.is_note or event.beam != "beamStop" or previous is None:
            continue
        if previous.beam != "beamContinue" or length(previous.symbol) != 2 * length(event.symbol):
            continue
        trial = _replace(
            measure, target, event.symbol, [_with(event.symbol, previous.symbol.rhythm)]
        )
        if trial.breaks < measure.breaks and trial.end == measure.end:
            return trial
    return None


def _is_continued(event: _Event, events: list[_Event]) -> bool:
    """
    The voice goes on after the event if a rest follows, or more notes than the other voices
    need. These can have the position of another voice.
    """
    others = [
        e
        for e in events
        if e is not event
        and is_lower_position(e.symbol.position) == is_lower_position(event.symbol.position)
    ]
    following = [e for e in others if e.start == event.end]
    ending = [e for e in others if e.end == event.end]
    has_more_notes = len(following) > len(ending)
    return has_more_notes or any(e.symbol.rhythm.startswith("rest") for e in following)


def _starts_dotted_pair(event: _Event, events: list[_Event]) -> bool:
    """A single note of half the value which follows in a beam is the short one of a pair."""
    following = [
        e
        for e in events
        if e.symbol.position == event.symbol.position and e.start > event.start and e.is_note
    ]
    values = [length(next(chord).symbol) for _, chord in groupby(following, key=lambda e: e.start)]
    half = length(event.symbol) / 2
    is_short = event.symbol.get_duration().dots == 0 and event.beam in ("beamStart", "beamContinue")
    return is_short and values[:1] == [half] and values[1:2] != [half]


def _add_missing_dot(measure: Measure, target: Fraction) -> Measure | None:
    events = _events(measure)
    for event in events:
        rhythm = event.symbol.rhythm + "."
        if not event.is_note or rhythm not in _VALUES:
            continue
        if not _starts_dotted_pair(event, events):
            # In a beam a gap can also be a missing note, except for a second dot
            is_beamed = event.beam not in (empty, nonote)
            if is_beamed and event.symbol.get_duration().dots != 1:
                continue
            if _is_continued(event, events):
                continue
        chord = {
            id(e.symbol)
            for e in events
            if e.start == event.start
            and (e.symbol.position, e.symbol.rhythm) == (event.symbol.position, event.symbol.rhythm)
        }
        symbols = [_with(s, rhythm) if id(s) in chord else s for s in measure.symbols]
        trial = fit_measure(Measure(symbols, measure.clefs), target)
        if trial.breaks < measure.breaks and trial.end == measure.end:
            return trial
    return None


def _add_shared_note(measure: Measure, target: Fraction | None) -> Measure | None:
    """
    Two voices of a staff can share a notehead. If only one of them has it, the beam of the
    other one has no start and there is a gap before it.
    """
    events = _events(measure)
    for first in _beams_without_start(events):
        position = first.symbol.position
        start = first.start - length(first.symbol)
        own_end = max(
            (e.end for e in events if e.symbol.position == position and e.start < first.start),
            default=None,
        )
        if own_end != start:
            continue
        for event in events:
            is_shared = (
                event.is_note
                and event.start == start
                and event.symbol.position != position
                and is_lower_position(event.symbol.position) == is_lower_position(position)
                and event.symbol.rhythm == first.symbol.rhythm
            )
            if not is_shared:
                continue
            shared = _with(event.symbol, event.symbol.rhythm)
            shared.position = position
            shared.slur = "beamStart"
            shared.articulation = empty
            trial = _replace(
                measure, target, event.symbol, [event.symbol, EncodedSymbol("chord"), shared]
            )
            if trial.breaks < measure.breaks and trial.end == measure.end:
                return trial
    return None


def drop_false_octave_shifts(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """
    A tie can't lead into or out of an octave line: the notes would be on the same line of
    the staff but sound an octave apart.
    """
    dropped: set[int] = set()
    for index, symbol in enumerate(symbols):
        if symbol.rhythm.startswith("octaveShift_"):
            is_lower = is_lower_position(symbol.position)
            end = _end_of_octave_shift(symbols, index, is_lower)
            if any(_is_tied_across(symbols, i, is_lower) for i in (index, end)):
                dropped |= {index, end}
    result: list[EncodedSymbol] = []
    skip_chord = False
    for index, symbol in enumerate(symbols):
        if index in dropped and symbol.rhythm.startswith("octaveShift"):
            # The token which joins it to its neighbor has to go with it
            if result and result[-1].rhythm == "chord":
                result.pop()
            else:
                skip_chord = True
        elif not (symbol.rhythm == "chord" and skip_chord):
            result.append(symbol)
            skip_chord = False
        else:
            skip_chord = False
    return result


def _end_of_octave_shift(symbols: list[EncodedSymbol], start: int, is_lower: bool) -> int:
    """The index of its stop or of the end of the staff."""
    for index in range(start + 1, len(symbols)):
        symbol = symbols[index]
        is_stop = symbol.rhythm == OCTAVE_SHIFT_STOP and _on_staff(symbol, is_lower)
        if is_stop or symbol.rhythm == "newline":
            return index
    return len(symbols) - 1


def _is_tied_across(symbols: list[EncodedSymbol], index: int, is_lower: bool) -> bool:
    before = _next_chords(reversed(symbols[:index]), is_lower)
    after = _next_chords(symbols[index + 1 :], is_lower)
    return any(
        first.pitch == second.pitch
        and "slurStart" in first.slur
        and "slurStop" in second.slur
        and first.pitch not in (nonote, empty)
        for position, first in before.items()
        for second in [after.get(position)]
        if second is not None
    )


def _next_chords(symbols: Iterable[EncodedSymbol], is_lower: bool) -> dict[str, EncodedSymbol]:
    """The next symbol of every voice of a staff."""
    result: dict[str, EncodedSymbol] = {}
    for symbol in symbols:
        if is_timed(symbol) and _on_staff(symbol, is_lower):
            result.setdefault(symbol.position, symbol)
        elif "barline" in symbol.rhythm and result:
            break
    return result


def _on_staff(symbol: EncodedSymbol, is_lower: bool) -> bool:
    return is_lower_position(symbol.position) == is_lower


def repair_with_beams(measure: Measure, target: Fraction | None) -> Measure:
    """target is the usual length of the measures, if it's known"""
    repaired: Measure | None = fit_measure(measure, target)
    while repaired is not None:
        measure = repaired
        repaired = (
            repair_beam_over_rest(measure, target)
            or _shorten_quarter(measure, target)
            or _lengthen_last_of_beam(measure, target)
            or _add_shared_note(measure, target)
        )
    return measure


def add_missing_dots(measure: Measure, target: Fraction) -> Measure:
    """A dot is easily missed. It fits if its voice has a gap of the length of the dot."""
    if end_of(fit_measure(measure, target).groups, target) != target:
        return measure
    dotted: Measure | None = fit_measure(measure, target)
    while dotted is not None:
        measure = dotted
        dotted = _add_missing_dot(measure, target)
    return measure


def count_long_shared_notes(measure: Measure) -> int:
    """The notes with the notehead of a shorter note of another voice."""
    events = [e for e in _events(measure) if e.is_note]
    shorter = {(e.start, e.symbol.pitch): e.end for e in sorted(events, key=lambda e: -e.end)}
    return sum(e.end > shorter[e.start, e.symbol.pitch] for e in events)
