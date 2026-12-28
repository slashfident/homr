"""Cross-check suspect overfull tuplets against two offset readings and noteheads."""

from collections import Counter
from fractions import Fraction
from math import ceil, floor, isfinite

import cv2
import numpy as np

from homr.model import BarLine, Staff
from homr.music_xml.tokens import group_into_chords, length
from homr.transformer.staff2score import Staff2Score
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray


def _bars(tokens: list[EncodedSymbol]) -> list[tuple[int, int]]:
    start = 0
    result = []
    for i, t in enumerate(tokens):
        if "barline" in t.rhythm:
            result.append((start, i))
            start = i + 1
    return result


def _end(tokens: list[EncodedSymbol]) -> Fraction:
    return max(
        (g.start + length(s) for g in group_into_chords(tokens) for s in g.timed()),
        default=Fraction(0),
    )


def _readings(tokens: list[EncodedSymbol]) -> Counter[tuple[Fraction, str, str, str, str]]:
    return Counter(
        (g.start, s.position, s.pitch, s.lift, s.rhythm)
        for g in group_into_chords(tokens)
        for s in g.timed()
        if s.rhythm.startswith("note")
    )


def _verified(tokens: list[EncodedSymbol], heads: list[list[int]]) -> bool:
    # For untransposed treble and bass clefs count each unison head once.
    detected: list[list[int]] = [[], []]
    for g in group_into_chords(tokens):
        positions: list[set[int]] = [set(), set()]
        for s in g.timed():
            if not s.rhythm.startswith("note"):
                continue
            if len(s.pitch) != 2 or not s.pitch[1].isdigit() or s.pitch[0] not in "CDEFGAB":
                return False
            index = int(s.position.startswith("lower"))
            bottom_line = (30, 18)[index]
            pitch = int(s.pitch[1]) * 7 + "CDEFGAB".index(s.pitch[0])
            positions[index].add(pitch - bottom_line + 1)
        for staff in range(2):
            detected[staff].extend(sorted(positions[staff], reverse=True))
    return detected == heads


def _pitches(tokens: list[EncodedSymbol]) -> Counter[str]:
    return Counter(s.pitch for s in tokens if s.rhythm.startswith("note"))


def _keep_incoming_slurs(source: list[EncodedSymbol], trial: list[EncodedSymbol]) -> None:
    """The preceding bar is unchanged. Preserve its endpoints on unchanged opening notes.

    Only the first simultaneous attacks can have no preceding attack in this bar.
    A retry may add a new outgoing arc on that same note, so keep its start and beam.
    """
    original = {
        (s.position, s.pitch, s.rhythm): "slurStop" in s.slur
        for g in group_into_chords(source)
        if g.start == 0
        for s in g.timed()
        if s.rhythm.startswith("note") and s.slur != "."
    }
    for group in group_into_chords(trial):
        if group.start != 0:
            break
        for symbol in group.timed():
            stop = original.get((symbol.position, symbol.pitch, symbol.rhythm))
            if stop is None or stop == ("slurStop" in symbol.slur):
                continue
            fields = [v for v in symbol.slur.split("_") if v not in {"", ".", "slurStop"}]
            if stop:
                fields.append("slurStop")
            symbol.slur = "_".join(fields) or "_"


def _simple(tokens: list[EncodedSymbol]) -> bool:
    return all(
        t.rhythm == "chord"
        or (
            t.rhythm.startswith(("note", "rest"))
            and not t.rhythm.endswith(("m", "G"))
            and t.lift == "_"
            and t.articulation == "_"
        )
        for t in tokens
    )


def _small_mark(image: NDArray, rest: EncodedSymbol, unit: float, staff: Staff) -> bool:
    """An isolated fingering between the staves is much shorter than a quarter rest."""
    if rest.rhythm != "rest_4" or rest.coordinates is None:
        return False
    x, y = rest.coordinates
    if not isfinite(x) or not isfinite(y):
        return False
    point = staff.get_at(x)
    if point is None or min(abs(y - v) for v in point.y) < 3 * unit:
        return False
    radius = ceil(2 * unit)
    if not (radius <= x < image.shape[1] - radius and radius <= y < image.shape[0] - radius):
        return False
    crop = image[int(y) - radius : int(y) + radius, int(x) - radius : int(x) + radius]
    _, _, stats, centers = cv2.connectedComponentsWithStats((crop < 145).astype(np.uint8))
    central = [
        (w, h)
        for (_, _, w, h, _), (cx, cy) in zip(stats[1:], centers[1:], strict=True)
        if abs(cx - radius) < unit and abs(cy - radius) < unit
    ]
    return (
        len(central) == 1
        and 0.4 * unit < central[0][0] < 1.2 * unit
        and unit < central[0][1] < 1.8 * unit
    )


def retry_overfull(
    tokens: list[EncodedSymbol],
    image: NDArray,
    staff: Staff,
    inference: Staff2Score,
) -> list[EncodedSymbol]:
    """Retry a dense final bar only if the previous two agree on the meter.

    A shift relative to the encoder patch boundaries can change tuplet predictions.
    Require two shifted passes to agree on all pitched attacks and their timing,
    and the segmented noteheads to agree independently on pitches and staves.
    """
    pair = staff.split() if staff.is_grandstaff else None
    if pair is None:
        return tokens
    bars = _bars(tokens)
    if len(bars) < 3:
        return tokens
    clefs = [s.rhythm for s in tokens if s.rhythm.startswith("clef")]
    if clefs != ["clef_G2", "clef_F4"] or any(s.rhythm.startswith("octaveShift") for s in tokens):
        return tokens
    start, end = bars[-1]
    source = tokens[start:end]
    if not _simple(source) or not any(
        t.rhythm.startswith("note") and t.is_tuplet() for t in source
    ):
        return tokens
    times = [_end(tokens[a:b]) for a, b in bars[-3:]]
    if times[-1] <= times[-2] or times[-2] != times[-3] or not times[-2]:
        return tokens
    heads = []
    for single in pair:
        if not isfinite(single.average_unit_size) or single.average_unit_size < 1:
            return tokens
        marks = sorted(s.center[0] for s in single.symbols if isinstance(s, BarLine))
        if len(marks) != len(bars):
            return tokens
        heads.append([
            n.position
            for n in sorted(single.get_notes(), key=lambda n: n.center[0])
            if marks[-2] < n.center[0] < marks[-1]
        ])
    unit = float(pair[0].average_unit_size)
    if unit >= min(image.shape):
        return tokens
    dy = floor(unit)
    dx = ceil(2 * unit)
    if dx + 1 >= image.shape[1]:
        return tokens
    if image[-dy:].min() < 225 or image[:, -dx - 1 :].min() < 225:
        return tokens
    candidates = []
    for offset in (dx, dx + 1):
        moved = np.full_like(image, 255)
        moved[dy:, offset:] = image[:-dy, :-offset]
        alternative = inference.predict(moved)
        bounds = _bars(alternative)
        if len(bounds) != len(bars):
            return tokens
        first, last = bounds[-1]
        trial = alternative[first:last]
        if not _simple(trial) or _end(trial) != times[-2] or not _verified(trial, heads):
            return tokens
        if not _pitches(source) <= _pitches(trial):
            return tokens
        for t in trial:
            if t.coordinates is not None:
                x, y = t.coordinates
                if not (offset <= x < image.shape[1] and dy <= y < image.shape[0]):
                    return tokens
                t.coordinates = (x - offset, y - dy)
        candidates.append(trial)
    a, b = map(_readings, candidates)
    if a != b:
        return tokens
    for trial in candidates:
        _keep_incoming_slurs(source, trial)
    # Keep existing rests unless both readings reproduce all pitched events and
    # one rejects a tiny isolated mark which cannot span a quarter rest.
    rests = [t for t in source if t.rhythm.startswith("rest")]
    if (
        len(rests) == 1
        and any(not any(t.rhythm.startswith("rest") for t in c) for c in candidates)
        and _small_mark(image, rests[0], unit, staff)
    ):
        # A rest inside a chord can be left out without changing the beams
        # of the surrounding notes. Verify the resulting onsets again.
        first_trial = candidates[0]
        for i, s in enumerate(first_trial):
            if s.rhythm == "rest_4" and i and first_trial[i - 1].rhythm == "chord":
                without = first_trial[: i - 1] + first_trial[i + 1 :]
                if _readings(without) == a and _end(without) == times[-2]:
                    return tokens[:start] + without + tokens[end:]
        rests = []
    for trial in candidates:
        if (
            [(t.position, t.rhythm) for t in trial if t.rhythm.startswith("rest")]
            == [(t.position, t.rhythm) for t in rests]
        ):
            return tokens[:start] + trial + tokens[end:]
    return tokens
