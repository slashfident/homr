"""Joins the two halves of a measure which is split by a system break or a double barline."""

from fractions import Fraction

from homr.music_xml import model as m
from homr.music_xml.tokens import time_signature_length

_THIN_DOUBLE = [m.BarStyle("light-light")]


def join_split_measures(parts: list[m.Part]) -> None:
    """
    A measure can continue on the next system, where the recognized barline is only the
    end of the staff, and a thin double barline can separate sections within a measure.
    Two such neighbors are one measure if both are too short and together exactly as
    long as the time signature asks for, in every part.

    The first measure of a page stays: it can be a pickup, or complete the last measure
    of the previous page.
    """
    count = len(parts[0].measures) if parts else 0
    if any(len(part.measures) != count or part.divisions <= 0 for part in parts):
        return
    expected: list[Fraction | None] = [None] * len(parts)
    index = 0
    while index < len(parts[0].measures):
        for number, part in enumerate(parts):
            for time in (i for i in part.measures[index].items if isinstance(i, m.Time)):
                length = time_signature_length((time.beats, time.beat_type))
                expected[number] = None if time.is_estimated else length
        if index > 0 and index + 1 < len(parts[0].measures):
            halves = _find_halves(parts, index, expected)
            if halves is not None:
                for part in parts:
                    _join(part, index, halves)
        index += 1


def _find_halves(
    parts: list[m.Part], index: int, expected: list[Fraction | None]
) -> tuple[Fraction, Fraction] | None:
    """The lengths of the halves in whole notes, None if the measures are separate."""
    pairs = [(part.measures[index], part.measures[index + 1]) for part in parts]
    if not all(_is_split_boundary(left, right) for left, right in pairs):
        return None
    lengths = set(expected)
    length = lengths.pop()
    if length is None or lengths:
        return None
    ends = [
        {
            Fraction(end, 4 * part.divisions)
            for part, pair in zip(parts, pairs, strict=True)
            for end in _staff_ends(pair[side])
        }
        for side in (0, 1)
    ]
    if len(ends[1]) != 1:
        return None
    second = ends[1].pop()
    first = length - second
    if min(first, second) <= 0:
        return None
    if ends[0] != {first} and not all(
        _has_held_notes(left, int(first * 4 * part.divisions), int(length * 4 * part.divisions))
        for part, (left, _) in zip(parts, pairs, strict=True)
    ):
        return None
    return first, second


def _is_split_boundary(left: m.Measure, right: m.Measure) -> bool:
    if any(isinstance(i, m.MultipleRest) for i in left.items + right.items):
        return False
    # A new key or meter starts with a measure, and a staff is shown or hidden per system
    if any(isinstance(i, m.Key | m.Time | m.StaffDetails | m.NewPage) for i in right.items):
        return False
    if any(isinstance(i, m.Barline) and i.location == "left" for i in right.items):
        return False  # a repeat or volta starts
    signs = [
        sign
        for i in left.items
        if isinstance(i, m.Barline) and i.location == "right"
        for sign in i.children
    ]
    if signs:
        return signs == _THIN_DOUBLE
    return any(isinstance(i, m.NewSystem) and i.time == 0 for i in right.items)


def _staff_ends(measure: m.Measure) -> set[int]:
    """Where the staves end, without those which rest for the whole measure."""
    ends: dict[int, int] = {}
    for note in measure.notes():
        if not note.is_measure_rest:
            ends[note.staff] = max(ends.get(note.staff, 0), note.end)
    return set(ends.values())


def _has_held_notes(measure: m.Measure, split: int, length: int) -> bool:
    """
    Whether each staff ends at a double barline at split, except for notes of another
    voice which are held beyond it.
    """
    if not any(isinstance(i, m.Barline) and i.location == "right" for i in measure.items):
        return False
    notes = [note for note in measure.notes() if not note.is_measure_rest]
    ending = {note.staff for note in notes if note.end == split}
    return {note.staff for note in notes} == ending and all(
        note.end <= split or (note.start < split and note.end <= length and not note.is_rest)
        for note in notes
    )


def _resting_staves(measure: m.Measure) -> set[int]:
    return {note.staff for note in measure.notes() if note.is_measure_rest}


def _fit_measure_rests(measure: m.Measure, resting: set[int], length: int) -> None:
    """A rest which filled only this half is as long as the half."""
    for note in measure.notes():
        if note.is_measure_rest and note.staff not in resting:
            note.is_measure_rest = False
            note.type = None
            note.duration = length


def _join(part: m.Part, index: int, halves: tuple[Fraction, Fraction]) -> None:
    left, right = part.measures[index : index + 2]
    split, rest = (int(half * 4 * part.divisions) for half in halves)
    resting = _resting_staves(left) & _resting_staves(right)
    _fit_measure_rests(left, resting, split)
    _fit_measure_rests(right, resting, rest)
    for barline in (i for i in left.items if isinstance(i, m.Barline)):
        if barline.location == "right":
            barline.location = "middle"
            barline.time = split
    for item in right.items:
        if isinstance(item, m.Note):
            if item.is_measure_rest:
                continue  # the rest in the first half fills the whole measure
            item.start += split
        elif isinstance(item, m.NewSystem):
            # A system can only start with a measure, so it starts with the first half
            if any(isinstance(i, m.NewSystem) for i in left.items):
                continue
            item.time = 0
        else:
            item.time += split
        left.items.append(item)
    del part.measures[index + 1]
    for measure in part.measures[index + 1 :]:
        measure.number -= 1
