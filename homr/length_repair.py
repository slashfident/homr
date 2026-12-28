"""
Repairs measures of the wrong length by a single change.

If one change (another value of a note or chord, swapped values in a beam of
two notes or a triplet) gives the measure its right length and all voices carry on without
a gap, then it's likely what is printed. If several different changes do, nothing is changed.
"""

import copy
from collections.abc import Callable, Iterator
from fractions import Fraction
from itertools import chain, combinations, groupby, pairwise, product

from homr.music_xml.tokens import end_of, length
from homr.rereading import Measure, fit_measure
from homr.transformer.vocabulary import (
    EncodedSymbol,
    Vocabulary,
    empty,
    nonote,
    split_slur_and_beam,
)

# A shorter measure can be a part of one
_MAX_MISSING = Fraction(1, 16)
# A voice which starts late or ends early
_MAX_BREAKS = 1
_TRIPLET = 3
_SEXTUPLET = 6
_MIN_RUN = 4
_MAX_IN_RUN = Fraction(1, 8)
_MAX_IN_SEXTUPLET = Fraction(1, 32)
_VALUES = Vocabulary().rhythm

Changes = dict[int, str]  # The new rhythm by the id of a symbol


def _other_values(value: str) -> list[str]:
    """The values which are easily mixed up with this one, e.g. note_8 and note_8."""
    kind, number = value.rstrip(".").split("_")
    dots = "." if value.endswith(".") else ""
    if not number.isdigit() or int(number) == 0:
        return []
    candidates = [f"{kind}_{number}" if dots else f"{kind}_{number}."]
    candidates.append(f"{kind}_{int(number) * 2}{dots}")
    if int(number) % 2 == 0:
        candidates.append(f"{kind}_{int(number) // 2}{dots}")
    return [c for c in candidates if c in _VALUES]


def _triplet_value(value: str) -> list[str]:
    number = value.split("_")[1]
    return [f"note_{int(number) * 3 // 2}"] if number in ("8", "16", "32") else []


def _beam(symbol: EncodedSymbol) -> str:
    return split_slur_and_beam(symbol.slur)[1]


def _changes(measure: Measure) -> Iterator[Changes]:
    voices: dict[str, list[list[EncodedSymbol]]] = {}
    for group in measure.groups:
        timed = group.timed()
        for value in {s.rhythm for s in timed}:
            same = [s for s in timed if s.rhythm == value]
            choices = [same] if len(same) == 1 else [same, *([s] for s in same)]
            for symbols in choices:
                for other in _other_values(value):
                    yield {id(s): other for s in symbols}
        for position in {s.position for s in timed}:
            voices.setdefault(position, []).append([s for s in timed if s.position == position])
    yield from _triplets(measure, _triplet_value)
    for chords in voices.values():
        for first, second in zip(chords, chords[1:], strict=False):
            if _beam(first[0]) == "beamStart" and _beam(second[0]) == "beamStop":
                yield from _swap(first, second)


def _triplets(measure: Measure, other_values: Callable[[str], list[str]]) -> Iterator[Changes]:
    """The three equal notes of a beam"""
    for beam in _beams(measure):
        values = {c[0].rhythm for c in beam}
        if len(beam) == _TRIPLET and len(values) == 1:
            for other in other_values(values.pop()):
                yield {id(s): other for chord in beam for s in chord}


def _longer_triplet_value(value: str) -> list[str]:
    """That of a triplet which has a beam less than the plain notes"""
    number = value.split("_")[1]
    return [f"note_{int(number) * 3 // 4}"] if number in ("16", "32", "64") else []


def _runs(measure: Measure) -> Iterator[Changes]:
    """The value of all short notes of a voice can be wrong, e.g. 32nds instead of 16ths."""
    voices: dict[tuple[str, str], list[int]] = {}
    for group in measure.groups:
        for symbol in group.timed():
            if symbol.rhythm.startswith("note") and length(symbol) <= _MAX_IN_RUN:
                voices.setdefault((symbol.position, symbol.rhythm), []).append(id(symbol))
    changes = [
        [dict.fromkeys(run, other) for other in (*_other_values(value), *_triplet_value(value))]
        for (_, value), run in voices.items()
        if len(run) >= _MIN_RUN
    ]
    yield from chain.from_iterable(changes)
    # Or those of two voices
    for first, second in combinations(changes, 2):
        for a, b in product(first, second):
            yield {**a, **b}


def _rests_of_triplets(measure: Measure) -> Iterator[Changes]:
    """A rest which is the first or last part of a triplet is easily read as a plain one."""
    voices: dict[str, list[EncodedSymbol]] = {}
    for group in measure.groups:
        for symbol in group.timed():
            voices.setdefault(symbol.position, []).append(symbol)
    for voice in voices.values():
        for first, second in chain(pairwise(voice), pairwise(reversed(voice))):
            value = _triplet_value(first.rhythm)
            if first.rhythm.startswith("rest") and value == [second.rhythm]:
                yield {id(first): value[0].replace("note", "rest")}


def _swap(first: list[EncodedSymbol], second: list[EncodedSymbol]) -> Iterator[Changes]:
    """The short note of a dotted pair can come first or last."""
    short = second[0].rhythm.rstrip(".")
    long = first[0].rhythm.rstrip(".")
    if short != long:
        for value in (long, long + "."):
            yield {**{id(s): short for s in first}, **{id(s): value for s in second}}


def _beams(measure: Measure) -> Iterator[list[list[EncodedSymbol]]]:
    """The chords of every beam."""
    open_beams: dict[str, list[list[EncodedSymbol]]] = {}
    for group in measure.groups:
        for position in {s.position for s in group.timed()}:
            chord = [s for s in group.timed() if s.position == position]
            if _beam(chord[0]) == "beamStart":
                open_beams[position] = [chord]
            elif position in open_beams and _is_beamed(chord):
                open_beams[position].append(chord)
                if _beam(chord[0]) == "beamStop":
                    yield open_beams.pop(position)
            else:
                open_beams.pop(position, None)


def _with_sextuplet(measure: Measure) -> Iterator[Changes]:
    """
    The number of a sextuplet of 48ths is often left out. The other notes of its beam fill
    the rest of the quarter.
    """
    for beam in _beams(measure):
        others = len(beam) - _SEXTUPLET
        if others not in (2, 4) or any(length(c[0]) > _MAX_IN_SEXTUPLET for c in beam[:_SEXTUPLET]):
            continue
        rest = f"note_{8 * others}"
        if rest in _VALUES:
            changes = {id(s): "note_48" for chord in beam[:_SEXTUPLET] for s in chord}
            yield {**changes, **{id(s): rest for chord in beam[_SEXTUPLET:] for s in chord}}


def _sextuplets_with_rest(measure: Measure) -> Iterator[Changes]:
    """A sextuplet can start with a rest, then its beam has five notes."""
    before: dict[str, EncodedSymbol] = {}
    rests: dict[int, EncodedSymbol] = {}
    for group in measure.groups:
        for symbol in group.timed():
            rest = before.get(symbol.position)
            if rest is not None and rest.rhythm.startswith("rest"):
                rests[id(symbol)] = rest
        before.update({s.position: s for s in group.timed()})
    for beam in _beams(measure):
        rest = rests.get(id(beam[0][0]))
        if rest is None or len(beam) != _SEXTUPLET - 1 or len({c[0].rhythm for c in beam}) > 1:
            continue
        for value in ("24", "48"):
            changes = {id(s): f"note_{value}" for chord in beam for s in chord}
            yield {**changes, id(rest): f"rest_{value}"}


def restore_sextuplets_with_rest(measure: Measure, target: Fraction) -> Measure:
    for changes in _sextuplets_with_rest(measure):
        trial = fit_measure(_apply(measure, changes), target)
        if trial.end == target and trial.breaks < measure.breaks:
            return trial
    return measure


def _is_beamed(chord: list[EncodedSymbol]) -> bool:
    return all(s.rhythm.startswith("note") and _beam(s) not in (empty, nonote) for s in chord)


def _apply(measure: Measure, changes: Changes) -> Measure:
    symbols = []
    for symbol in measure.symbols:
        value = changes.get(id(symbol))
        if value is None:
            symbols.append(symbol)
            continue
        changed = copy.copy(symbol)
        changed.rhythm = value
        changed._duration = None
        symbols.append(changed)
    return Measure(symbols, measure.clefs)


def _halved_notes(measure: Measure) -> Iterator[Changes]:
    """
    Neighbours in a beam can have half of their value. Not a single note, because the gap can
    also be a missing dot or a missing note, and not if a dotted note of the beam can miss its
    second dot.
    """
    for beam in _beams(measure):
        if any("." in c[0].rhythm for c in beam):
            continue
        for value, chords in groupby(beam, key=lambda c: c[0].rhythm):
            run = list(chords)
            for other in _other_values(value):
                if len(run) > 1 and length(EncodedSymbol(other)) == 2 * length(run[0][0]):
                    yield {id(s): other for chord in run for s in chord}


def _fill_gap(measure: Measure, target: Fraction) -> Measure:
    """Many notes with a value which is too short leave a gap at the end of their beam."""
    for changes in chain(
        _rests_of_triplets(measure),
        _with_sextuplet(measure),
        _triplets(measure, _longer_triplet_value),
        _runs(measure),
    ):
        trial = fit_measure(_apply(measure, changes), target)
        if trial.end == target and trial.breaks < min(measure.breaks, _MAX_BREAKS + 1):
            return trial
    for changes in _halved_notes(measure):
        trial = fit_measure(_apply(measure, changes), target)
        if trial.end == target and trial.breaks < measure.breaks:
            return _fill_gap(trial, target)
    return measure


def repair_length(measure: Measure, target: Fraction) -> Measure:
    measure = fit_measure(measure, target)
    end = end_of(measure.groups, target)
    if end == target:
        return _fill_gap(measure, target)
    if end < target - _MAX_MISSING:
        return measure
    for candidates in (
        _rests_of_triplets(measure),
        _with_sextuplet(measure),
        _runs(measure),
        _changes(measure),
    ):
        results: dict[tuple, Measure] = {}
        for changes in candidates:
            trial = fit_measure(_apply(measure, changes), target)
            if trial.end == target and trial.breaks <= _MAX_BREAKS:
                notes = sorted(
                    (g.start, s.position, s.pitch, s.rhythm)
                    for g in trial.groups
                    for s in g.timed()
                )
                results.setdefault((trial.breaks, *notes), trial)
        if results:
            fewest = min(key[0] for key in results)
            best = [m for key, m in results.items() if key[0] == fewest]
            return best[0] if len(best) == 1 else measure
    return measure
