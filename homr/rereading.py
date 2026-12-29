"""
Reads a staff again if its first reading doesn't make sense.

A small shift or scale of the staff image changes how its symbols fall on the patches of
the encoder. That hardly changes a clear reading, but errors differ from one reading to the
next. So a staff with a measure which has the wrong length, or in which a voice doesn't
carry on where its last note ended, is read a few more times and every measure is taken
from the reading in which it makes the most sense. The accidentals and articulations are
decided by the majority of the readings.
"""

import copy
from collections import Counter, defaultdict
from collections.abc import Hashable, Iterable
from dataclasses import dataclass, field
from fractions import Fraction
from functools import cached_property
from typing import Protocol

import cv2
import numpy as np

from homr.double_flag import restore_double_flag
from homr.held_voice import restore_held_voice
from homr.model import BarLine, Staff
from homr.music_xml.tokens import (
    SymbolChord,
    fit_overfull_measures,
    group_into_chords,
    is_timed,
    length,
)
from homr.simple_logging import eprint
from homr.transformer.vocabulary import EncodedSymbol, empty, is_lower_position, nonote
from homr.type_definitions import NDArray

# Scale and shift in pixels (x, y) of the staff image for every further reading
VARIANTS = [
    (1.0, 5.0, 0.0),
    (0.9, 0.0, 0.0),
    (1.0, 9.0, 4.0),
    (0.94, 0.0, 0.0),
    (1.0, 3.0, -5.0),
    (0.97, 0.0, 0.0),
]
# The first readings are always taken, so that there is a majority
_MIN_READINGS = 4
# One break is common in correct measures: a voice which enters late or ends early
_SUSPICIOUS_BREAKS = 2
_WRONG_LENGTH = 3.0
_WRONG_HEAD = 1.0
_DISAGREEMENT = 2.0
# A measure is only replaced if another reading is better by this much
_MARGIN = 1.0

_DOUBTFUL_MARKS = ("trill", "fermata", "breathMark")
_MIN_SHARE_OF_MARKS = Fraction(2, 3)

_LETTERS = "CDEFGAB"
# The diatonic step of the bottom staff line, C0 is 0
_BOTTOM_LINE = {"clef_G2": 30, "clef_F4": 18, "clef_C3": 24, "clef_C4": 22, "clef_C1": 28}


class Inference(Protocol):
    def predict(self, image: NDArray) -> list[EncodedSymbol]: ...


Event = tuple[Fraction, bool, str, str]


@dataclass
class Measure:
    """The tokens of one measure, including the barline which ends it."""

    symbols: list[EncodedSymbol]
    # The clefs which hold at the start of the measure
    clefs: dict[bool, str] = field(default_factory=dict)

    @cached_property
    def groups(self) -> list[SymbolChord]:
        return [g for g in group_into_chords(self.symbols) if g.is_notes()]

    @cached_property
    def end(self) -> Fraction:
        ends = [g.start + length(s) for g in self.groups for s in g.timed()]
        return max(ends, default=Fraction(0))

    @cached_property
    def breaks(self) -> int:
        """The places where a voice doesn't carry on where its previous note ended."""
        free: dict[str, Fraction] = {}
        breaks = 0
        for group in self.groups:
            ends: dict[str, Fraction] = {}
            for s in group.timed():
                ends[s.position] = max(ends.get(s.position, Fraction(0)), group.start + length(s))
            breaks += sum(free.get(voice, Fraction(0)) != group.start for voice in ends)
            free.update(ends)
        return breaks + sum(end != self.end for end in free.values())

    @cached_property
    def events(self) -> Counter[Event]:
        return Counter(_event(g, s) for g in self.groups for s in g.timed() if _is_note(s))


def _is_note(symbol: EncodedSymbol) -> bool:
    return symbol.rhythm.startswith("note") and symbol.pitch not in (nonote, empty)


def _event(group: SymbolChord, symbol: EncodedSymbol) -> Event:
    return group.start, is_lower_position(symbol.position), symbol.pitch, symbol.rhythm


def _is_barline(symbol: EncodedSymbol) -> bool:
    return "barline" in symbol.rhythm or "repeat" in symbol.rhythm


def split_into_measures(symbols: list[EncodedSymbol]) -> list[Measure]:
    """A measure without notes or rests, e.g. before a repeat sign, joins the next one."""
    measures: list[Measure] = []
    clefs: dict[bool, str] = {}
    current = Measure([])
    has_notes = False
    for symbol in symbols:
        current.symbols.append(symbol)
        has_notes = has_notes or is_timed(symbol)
        if symbol.rhythm.startswith("clef"):
            clefs[is_lower_position(symbol.position)] = symbol.rhythm
            if not has_notes:
                current.clefs = dict(clefs)
        if _is_barline(symbol) and has_notes:
            measures.append(current)
            current = Measure([], dict(clefs))
            has_notes = False
    if current.symbols:
        if has_notes or not measures:
            measures.append(current)
        else:
            measures[-1].symbols.extend(current.symbols)
    return measures


def fit_measure(measure: Measure, target: Fraction | None) -> Measure:
    """The export moves the notes of a measure which is too long, so do it here as well."""
    fitted = Measure(measure.symbols, measure.clefs)
    if target is not None:
        fit_overfull_measures(fitted.groups, target, [])
    return fitted


def leading_key(symbols: list[EncodedSymbol]) -> str | None:
    return next((s for s in leading_signs(symbols) if s.startswith("keySignature")), None)


def leading_signs(symbols: list[EncodedSymbol]) -> tuple[str, ...]:
    """The clefs and the key at the start of a staff."""
    result = []
    for symbol in symbols:
        if is_timed(symbol):
            break
        if symbol.rhythm.startswith(("clef", "keySignature")):
            result.append(symbol.rhythm)
    return tuple(result)


def typical_measure_length(staffs: Iterable[list[EncodedSymbol]]) -> Fraction | None:
    """The most common length of the measures of a page, None if no length is common."""
    lengths = Counter(m.end for staff in staffs for m in split_into_measures(staff) if m.end > 0)
    if not lengths:
        return None
    result, count = lengths.most_common(1)[0]
    return result if count >= 3 and 2 * count >= lengths.total() else None  # noqa: PLR2004


def usual_key(staffs: list[list[EncodedSymbol]]) -> str | None:
    """The key at the start of most staffs of a part."""
    return Counter(leading_key(staff) for staff in staffs).most_common(1)[0][0]


def _target_lengths(lengths: list[Fraction], typical: Fraction | None) -> list[Fraction]:
    """
    The length every measure of a staff should have. A system can start or end within a
    measure, and a double barline can divide one, so both parts are shorter than others.
    """
    if typical is None:
        return lengths
    result = []
    for i, current in enumerate(lengths):
        neighbors = [*lengths[max(0, i - 1) : i], *lengths[i + 1 : i + 2]]
        is_edge = i in (0, len(lengths) - 1)
        is_part = current < typical and (is_edge or typical - current in neighbors)
        result.append(current if is_part else typical)
    return result


def is_suspicious(symbols: list[EncodedSymbol], typical: Fraction | None, key: str | None) -> bool:
    """key is the usual key of the part on the page, a different one can be a wrong reading"""
    if leading_key(symbols) != key:
        return True
    # Rare, and a wrong one moves all notes up to the end of the staff
    if any(s.rhythm.startswith("octaveShift") for s in symbols):
        return True
    measures = split_into_measures(symbols)
    targets = _target_lengths([m.end for m in measures], typical)
    return any(
        m.end != target or m.breaks >= _SUSPICIOUS_BREAKS
        for m, target in zip(measures, targets, strict=True)
    )


def _warp(image: NDArray, scale: float, dx: float, dy: float) -> tuple[NDArray, NDArray]:
    height, width = image.shape[:2]
    matrix = np.array([[scale, 0, dx], [0, scale, dy + (1 - scale) * height / 2]], np.float32)
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    warped = cv2.warpAffine(
        image, matrix, (width, height), flags=interpolation, borderValue=(255, 255, 255)
    )
    return warped, matrix


def _read_variant(
    image: NDArray, variant: tuple[float, float, float], inference: Inference, is_grandstaff: bool
) -> list[EncodedSymbol]:
    warped, matrix = _warp(image, *variant)
    symbols = inference.predict(warped)
    if not is_grandstaff:
        symbols = [s for s in symbols if not is_lower_position(s.position)]
    for symbol in symbols:
        if symbol.coordinates is not None:
            center = np.asarray(symbol.coordinates, dtype=np.float64).reshape(-1)
            if len(center) >= 2:  # noqa: PLR2004
                x, y = (center[:2] - matrix[:, 2]) / matrix[0, 0]
                symbol.coordinates = (float(x), float(y))
    return symbols


def _heads_per_measure(staff: Staff, count: int) -> list[dict[bool, Counter[int]]] | None:
    """The staff positions of the segmented noteheads, if the barlines match the measures."""
    pair = staff.split() if staff.is_grandstaff else (staff,)
    if pair is None:
        return None
    result: list[dict[bool, Counter[int]]] = [{} for _ in range(count)]
    for is_lower, single in zip((False, True), pair, strict=False):
        bars = sorted(s.center[0] for s in single.symbols if isinstance(s, BarLine))
        if len(bars) not in (count, count - 1):
            return None
        bounds = [-np.inf, *bars[: count - 1], np.inf]
        for i, (left, right) in enumerate(zip(bounds, bounds[1:], strict=False)):
            result[i][is_lower] = Counter(
                n.position for n in single.get_notes() if left < n.center[0] < right
            )
    return result


def _count_wrong_heads(measure: Measure, heads: dict[bool, Counter[int]]) -> int:
    """How many noteheads of the reading and of the segmentation have no counterpart."""
    read: dict[bool, Counter[int]] = defaultdict(Counter)
    clefs = dict(measure.clefs)
    for group in group_into_chords(measure.symbols):
        # Voices in unison share a notehead
        found: dict[bool, set[int]] = defaultdict(set)
        for symbol in group.symbols:
            is_lower = is_lower_position(symbol.position)
            if symbol.rhythm.startswith("clef"):
                clefs[is_lower] = symbol.rhythm
            elif _is_note(symbol):
                bottom = _BOTTOM_LINE.get(clefs.get(is_lower, ""))
                if bottom is None:
                    return 0
                step = int(symbol.pitch[1]) * 7 + _LETTERS.index(symbol.pitch[0])
                found[is_lower].add(step - bottom + 1)
        for is_lower, positions in found.items():
            read[is_lower].update(positions)
    return sum(
        ((read[is_lower] - seen) + (seen - read[is_lower])).total()
        for is_lower, seen in heads.items()
    )


def _majority(values: Iterable[Hashable], default: Hashable) -> Hashable:
    """The most common value. On a tie the default, or the value which came first."""
    counts = Counter(values)
    best = max(counts.values())
    return default if counts[default] == best else next(v for v in counts if counts[v] == best)


def _count_differences(a: Measure, b: Measure) -> int:
    return ((a.events - b.events) + (b.events - a.events)).total()


def _choose(readings: list[Measure], target: Fraction, heads: dict | None) -> int:
    scores = []
    for i, measure in enumerate(readings):
        others = [m for j, m in enumerate(readings) if j != i]
        size = max(1, measure.events.total())
        disagreement = np.median([_count_differences(measure, other) / size for other in others])
        score = measure.breaks + _DISAGREEMENT * min(1.0, float(disagreement))
        if measure.end != target:
            score += _WRONG_LENGTH
        if heads is not None:
            score += _WRONG_HEAD * _count_wrong_heads(measure, heads)
        scores.append(score)
    best = min(range(len(scores)), key=lambda i: scores[i])
    has_improved = scores[best] <= scores[0] - _MARGIN and readings[best].end == target
    return best if has_improved else 0


def _drop_doubtful_marks(articulation: str, votes: list[str], readings: int) -> str:
    """Fingerings and small notes are easily taken for these marks, so most must agree."""
    if articulation in (nonote, empty):
        return articulation
    needed = max(_MIN_SHARE_OF_MARKS * len(votes), Fraction(readings, 2))
    kept = [
        part
        for part in articulation.split("_")
        if part not in _DOUBTFUL_MARKS or sum(part in v.split("_") for v in votes) >= needed
    ]
    return "_".join(kept) or empty


def _tie_ends(measure: Measure) -> set[int]:
    """Same-pitch curves joining consecutive attacks in the same voice."""
    starts = set()
    ends = set()
    for group in measure.groups:
        for symbol in group.timed():
            if not _is_note(symbol):
                continue
            if "slurStop" in symbol.slur and (group.start, symbol.position, symbol.pitch) in starts:
                ends.add(id(symbol))
            if "slurStart" in symbol.slur:
                starts.add((group.start + length(symbol), symbol.position, symbol.pitch))
    return ends


def _repeated_notes(measure: Measure) -> dict[int, tuple[int, int]]:
    """Occurrence and count of each repeated pitch and duration on a staff."""
    groups: dict[tuple[bool, str, str], list[int]] = defaultdict(list)
    for group in measure.groups:
        for symbol in group.timed():
            if _is_note(symbol):
                groups[is_lower_position(symbol.position), symbol.pitch, symbol.rhythm].append(
                    id(symbol)
                )
    return {
        key: (index, len(keys))
        for keys in groups.values()
        if len(keys) > 1
        for index, key in enumerate(keys)
    }


def _vote_on_notes(measure: Measure, readings: list[Measure]) -> list[EncodedSymbol]:
    """
    Takes the accidental and the articulation of every note from the majority and drops
    notes of a chord which only few of the readings have.
    """
    votes: dict[Event, list[EncodedSymbol]] = defaultdict(list)
    lifts: dict[Event, list[str]] = defaultdict(list)
    # When a voice runs long, its last accidental can land on an earlier
    # occurrence of the same pitch in another reading. Do not mix those votes.
    tied = _tie_ends(measure)
    repeated = _repeated_notes(measure) if tied else {}
    selected = {
        _event(g, s): repeated[id(s)]
        for g in measure.groups
        for s in g.timed()
        if id(s) in tied and id(s) in repeated and measure.events[_event(g, s)] == 1
    }
    for reading in readings:
        other = _repeated_notes(reading) if selected and reading.end != measure.end else {}
        for group in reading.groups:
            for symbol in group.timed():
                if _is_note(symbol):
                    event = _event(group, symbol)
                    votes[event].append(symbol)
                    if event in selected and id(symbol) in other:
                        index, count = selected[event]
                        other_index, other_count = other[id(symbol)]
                        if count == other_count and index != other_index:
                            continue
                    lifts[event].append(symbol.lift)
    replacements: dict[int, EncodedSymbol | None] = {}
    for group in measure.groups:
        notes = [s for s in group.timed() if _is_note(s)]
        for symbol in notes:
            same = votes[_event(group, symbol)]
            in_chord = [
                len(votes[_event(group, s)])
                for s in notes
                if (s.position, s.rhythm) == (symbol.position, symbol.rhythm)
            ]
            # Half of the readings are enough if the first is among them
            is_new = readings[0].events[_event(group, symbol)] == 0
            if max(in_chord) > 2 * len(same) - is_new:
                replacements[id(symbol)] = None
                continue
            changed = copy.copy(symbol)
            accidentals = lifts[_event(group, symbol)]
            changed.lift = str(_majority(accidentals or [symbol.lift], symbol.lift))
            changed.articulation = _drop_doubtful_marks(
                str(_majority((s.articulation for s in same), symbol.articulation)),
                [s.articulation for s in same],
                len(readings),
            )
            replacements[id(symbol)] = changed
    return _replace(measure.symbols, replacements)


def _replace(
    symbols: list[EncodedSymbol], replacements: dict[int, EncodedSymbol | None]
) -> list[EncodedSymbol]:
    """Replaces symbols by their id, None drops them."""
    result: list[EncodedSymbol] = []
    # The token which joins a dropped first symbol to its chord has to go with it
    skip_chord = False
    for symbol in symbols:
        if symbol.rhythm == "chord" and skip_chord:
            skip_chord = False
            continue
        replacement = replacements.get(id(symbol), symbol)
        if replacement is not None:
            result.append(replacement)
            skip_chord = False
        elif result and result[-1].rhythm == "chord":
            result.pop()
        else:
            skip_chord = True
    return result


def _vote_on_signs(symbols: list[EncodedSymbol], readings: list[Measure]) -> list[EncodedSymbol]:
    """
    Drops time signatures and octave shifts which less than half of the readings have, or
    exactly half if the first reading isn't one of them. A double barline or repeat is
    easily missed but rarely made up, so the first reading or two others are enough for it.
    """
    rhythms = [{s.rhythm for s in reading.symbols} for reading in readings]
    replacements: dict[int, EncodedSymbol | None] = {}
    for symbol in symbols:
        if symbol.rhythm.startswith(("timeSignature", "octaveShift")):
            votes = 2 * sum(symbol.rhythm in r for r in rhythms)
            if votes < len(readings) + (symbol.rhythm not in rhythms[0]):
                replacements[id(symbol)] = None
    barlines = [r.symbols[-1].rhythm for r in readings if _is_barline(r.symbols[-1])]
    if barlines and symbols and _is_barline(symbols[-1]):
        special = Counter(b for b in barlines if b != "barline").most_common(1)
        barline = copy.copy(symbols[-1])
        barline.rhythm = barlines[0]
        if barlines[0] == "barline" and special and special[0][1] > 1:
            barline.rhythm = special[0][0]
        replacements[id(symbols[-1])] = barline
    return _replace(symbols, replacements)


def _keep_incoming_slurs(source: Measure, chosen: Measure) -> None:
    """The slurs which end on the first notes belong to the slurs of the measure before."""
    stops = {
        (s.position, s.pitch): "slurStop" in s.slur
        for g in source.groups
        if g.start == 0
        for s in g.timed()
        if _is_note(s)
    }
    for group in chosen.groups:
        for symbol in group.timed():
            stop = stops.get((symbol.position, symbol.pitch))
            if group.start != 0 or stop is None or stop == ("slurStop" in symbol.slur):
                continue
            parts = [p for p in symbol.slur.split("_") if p not in ("", nonote, "slurStop")]
            symbol.slur = "_".join([*parts, "slurStop"] if stop else parts) or empty


def combine(
    readings: list[list[EncodedSymbol]],
    staff: Staff,
    typical: Fraction | None,
    key: str | None = None,
) -> tuple[list[EncodedSymbol], bool]:
    """
    The best measures of the readings of a staff, the first reading is preferred. Also
    returns whether all of them make sense. key is the usual one of the part: if the first
    reading has it, too, the others can't change it.
    """
    is_usual = leading_key(readings[0]) == key
    signs = _majority(
        (leading_signs(r) for r in readings if not is_usual or leading_key(r) == key),
        leading_signs(readings[0]),
    )
    with_signs = [split_into_measures(r) for r in readings if leading_signs(r) == signs]
    count = _majority((len(r) for r in with_signs), len(with_signs[0]))
    measures = [r for r in with_signs if len(r) == count]
    if len(measures) < 2:  # noqa: PLR2004
        return readings[0], False
    heads = _heads_per_measure(staff, len(measures[0]))
    by_measure = [list(candidates) for candidates in zip(*measures, strict=True)]
    # A majority must agree that a measure is only a part of one
    lengths = [Counter(m.end for m in c).most_common(1)[0] for c in by_measure]
    targets = _target_lengths(
        [v if typical is None or 2 * n > len(measures) else typical for v, n in lengths], typical
    )
    result: list[EncodedSymbol] = []
    makes_sense = True
    previous = 0
    for i, (candidates, target) in enumerate(zip(by_measure, targets, strict=True)):
        chosen = _choose(candidates, target, heads[i] if heads else None)
        if chosen != previous and i > 0:
            _keep_incoming_slurs(measures[previous][i], candidates[chosen])
        measure = candidates[chosen]
        same = sum(_count_differences(measure, c) == 0 for c in candidates)
        is_clear = measure.breaks < _SUSPICIOUS_BREAKS or 2 * same > len(candidates)
        makes_sense = makes_sense and measure.end == target and is_clear
        groups = [c.groups for c in candidates]
        voted = restore_held_voice(_vote_on_notes(measure, candidates), groups)
        voted = restore_double_flag(voted, groups, target)
        result.extend(_vote_on_signs(voted, candidates))
        previous = chosen
    return result, makes_sense


def reread(
    symbols: list[EncodedSymbol],
    image: NDArray,
    staff: Staff,
    inference: Inference,
    typical: Fraction | None,
    key: str | None = None,
) -> list[EncodedSymbol]:
    """Reads the staff until every measure makes sense and returns the best measures."""
    readings = [symbols]
    result = symbols
    for variant in VARIANTS:
        readings.append(_read_variant(image, variant, inference, staff.is_grandstaff))
        if len(readings) < _MIN_READINGS:
            continue
        # Combining changes slurs
        result, makes_sense = combine(copy.deepcopy(readings), staff, typical, key)
        if makes_sense:
            break
    eprint("Read the staff", len(readings), "times")
    return result
