"""Resolve duplicate phrase endpoints and ties obscured by other voices."""

from itertools import pairwise

from homr.music_xml import model as m


def _single(note: m.Note, kind: str) -> bool:
    return len(note.slurs) == 1 and note.slurs[0].type == kind


def _opening(notes: list[m.Note]) -> None:
    """Keep the incoming end on the sustained voice when a new beam starts."""
    for note in notes:
        if (
            note.start
            or note.is_rest
            or note.beam_state != "begin"
            or [s.type for s in note.slurs] != ["stop", "start"]
        ):
            continue
        stop, start = note.slurs
        if stop.number != start.number:
            continue
        if any(
            not other.start
            and other.staff == note.staff
            and other.voice != note.voice
            and not other.is_rest
            and not other.beams
            and other.end > note.end
            and other.slurs == [stop]
            for other in notes
        ):
            note.slurs.remove(stop)


def _ornament(notes: list[m.Note]) -> None:
    """A tie on the other stem of a shared head can duplicate the open slur."""
    for note in notes:
        if (
            note.time_modification != (3, 2)
            or note.beam_state != "begin"
            or not note.start
            or note.pitch is None
            or not _single(note, "start")
        ):
            continue
        if not any(
            other.staff == note.staff
            and other.voice != note.voice
            and other.pitch == note.pitch
            and other.start == note.start
            and other.end > note.end
            and "start" in other.ties
            for other in notes
        ):
            continue
        before = [
            n
            for n in notes
            if n.staff == note.staff and n.voice == note.voice and n.start < note.start
        ]
        if (
            len(before) >= 6
            and before[0].slurs == note.slurs
            and not any(n.slurs for n in before[1:])
            and all(n.time_modification == (3, 2) and n.duration == note.duration for n in before)
            and all(a.end == b.start for a, b in pairwise([*before, note]))
        ):
            note.slurs.clear()


def _tie(left: m.Note, right: m.Note) -> None:
    # The writer emits both the sounding tie and the printed tied notation.
    left.slurs.clear()
    right.slurs.clear()
    left.ties.append("start")
    right.ties.insert(0, "stop")


def _across_bar(before: m.Measure, after: m.Measure) -> None:
    """Recover a missing endpoint only with a matching pitch and independent evidence."""
    end = before.end()
    following = after.notes()
    paired = []
    for left in before.notes():
        if (
            left.end != end
            or left.pitch is None
            or left.dots != 1
            or left.is_chord
            or "start" in left.ties
            or left.is_grace
        ):
            continue
        matches = [
            n
            for n in following
            if n.start == 0
            and n.staff == left.staff
            and n.pitch == left.pitch
            and not n.is_grace
            and not n.is_chord
            and "stop" not in n.ties
        ]
        same = [n for n in matches if n.voice == left.voice]
        if len(same or matches) != 1:
            continue
        right = (same or matches)[0]
        if (right.duration or 0) >= (left.duration or 0):
            continue
        if _single(right, "stop"):
            # A change in the voice number at the barline can keep the
            # normal same-voice tie conversion from recognizing the pair.
            if (
                len(matches) == 1
                and left.voice != right.voice
                and _single(left, "start")
                and left.slurs[0].number == right.slurs[0].number
            ) or (
                left.voice == right.voice
                and not left.slurs
                and "start" in right.ties
                and right.dots == 1
            ):
                _tie(left, right)
        elif (
            left.voice == right.voice
            and not right.slurs
            and right.beam_state == "begin"
            and (not left.slurs or _single(left, "start"))
            and any(
                n.staff == right.staff
                and n.voice == right.voice
                and n.start == right.end
                and _single(n, "start")
                for n in following
            )
        ):
            paired.append((left, right))
    # Both hands hold a note to the next bar, release it on a short
    # repeated pitch, and begin a new phrase on the next beamed note.
    if (
        len(paired) == 2
        and len({a.staff for a, _ in paired}) == 2
        and len({(a.start, b.end) for a, b in paired}) == 1
        and any(a.slurs for a, _ in paired)
    ):
        for left, right in paired:
            _tie(left, right)


def recover_phrase_evidence(part: m.Part) -> None:
    if part.measures:
        _opening(part.measures[0].notes())
    for measure in part.measures:
        _ornament(measure.notes())
    for left, right in pairwise(part.measures):
        _across_bar(left, right)
