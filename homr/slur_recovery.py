"""Recover a slur split between staves in a continuous beamed scale."""

from itertools import pairwise

from homr.music_xml import model as m


def _plain(note: m.Note) -> bool:
    return not (note.is_chord or note.is_grace or note.is_hidden or note.ties or note.tied)


def _ascending(notes: list[m.Note]) -> bool:
    steps = []
    for note in notes:
        pitch = note.pitch
        if pitch is None or pitch.step not in tuple("CDEFGAB") or not pitch.octave.isdecimal():
            return False
        steps.append(int(pitch.octave) * 7 + "CDEFGAB".index(pitch.step))
    return all(b == a + 1 for a, b in pairwise(steps))


def _crosses_up(notes: list[m.Note]) -> bool:
    # convert_beams has already joined voices within individual beams.
    # Require an actual beam crossing between the two staves, not just
    # adjacent scale fragments in independent voices.
    crossings = [(a, b) for a, b in pairwise(notes) if a.staff != b.staff]
    if len(crossings) != 1:
        return False
    a, b = crossings[0]
    return (
        a.staff == 2
        and b.staff == 1
        and a.voice == b.voice
        and a.end == b.start
        and bool({(1, "begin"), (1, "continue")}.intersection(a.beams))
        and bool({(1, "continue"), (1, "end")}.intersection(b.beams))
    )


def _recover_run(
    measure: m.Measure, target: m.Note, next_bar: bool, next_bass_slur: m.Slur | None
) -> None:
    # A short rest followed by a gap in the upper voice identifies exactly
    # which interval would have to be played on the lower staff.
    notes = measure.notes()
    voice = sorted((n for n in notes if n.voice == target.voice), key=lambda n: n.start)
    if len(voice) < 4 or not _plain(target) or target.is_rest:
        return
    rest, *upper = voice
    if not rest.is_rest or rest.start or not rest.duration or not _plain(rest):
        return
    if upper[-1].end != measure.end() or (not next_bar and upper[-1] is not target):
        return
    sources = [n for n in notes if n.staff == 2 and n.start == rest.end and not n.is_rest]
    if len(sources) != 1:
        return
    lower = sorted(
        (n for n in notes if n.voice == sources[0].voice and rest.end <= n.start < upper[0].start),
        key=lambda n: n.start,
    )
    if len(lower) < 3:
        return
    run = lower + upper
    if not _crosses_up(run):
        return
    if any(not _plain(n) or not n.beams or n.duration != rest.duration for n in run):
        return
    if any(a.end != b.start for a, b in pairwise(run)) or not _ascending(lower + upper[:1]):
        return
    if any(n.slurs for n in run if n is not target):
        return

    # At the downbeat the model can put the start on an adjacent repeated
    # pitch, or lose it after absorbing the previous phrase's endpoint.
    pickup = [n for n in notes if n.staff == 2 and n.start == 0 and not n.is_rest]
    if len(pickup) != 1 or not _plain(pickup[0]):
        return
    before = pickup[0]
    if before.slurs == [m.Slur("start", 2)]:
        if (
            before.pitch != lower[0].pitch
            or before.end != lower[0].start
            or before.voice != lower[0].voice
            or any(n.slurs for n in notes if n.staff == 2 and n is not before)
            or next_bass_slur != m.Slur("start", 2)
        ):
            return
        before.slurs.clear()
    elif before.slurs != [m.Slur("stop", 2)] or not _ascending([before, lower[0]]):
        return
    lower[0].slurs.append(m.Slur("start", 1))


def _recover_return(measure: m.Measure, target: m.Note) -> None:
    # After the cross-staff beam a rest separates the new bass phrase
    # from the scale that moved up into the treble.
    voice = sorted((n for n in measure.notes() if n.voice == target.voice), key=lambda n: n.start)
    rests = [i for i, n in enumerate(voice) if n.is_rest]
    if len(rests) != 1 or not _plain(target):
        return
    i = rests[0]
    rest, *run = voice[i:]
    if not _crosses_up(voice[:i]) or voice[i - 1].end != rest.start:
        return
    if len(run) < 3 or not rest.duration or run[-1].end != measure.end():
        return
    if any(
        n.staff != 2 or not _plain(n) or n.duration != rest.duration for n in [rest, *run, target]
    ):
        return
    if any(not n.beams or n.slurs for n in run) or (1, "begin") not in run[0].beams:
        return
    if any(a.end != b.start for a, b in pairwise([rest, *run])):
        return
    if _ascending([target, *reversed(run)]):
        run[0].slurs.append(m.Slur("start", 2))


def recover_cross_staff_slurs(part: m.Part) -> None:
    """Run after beam conversion. Never consume a stop with a possible open start."""
    if not part.has_two_staves:
        return
    pending = {1: 0, 2: 0}
    for index, measure in enumerate(part.measures):
        following = part.measures[index + 1].notes() if index + 1 < len(part.measures) else []
        notes = sorted(measure.notes(), key=lambda n: n.start)
        upper = [n for n in notes if n.staff == 1 and n.slurs]
        if not pending[1]:
            candidates = upper or [
                n for n in following if n.staff == 1 and n.start == 0 and n.slurs
            ]
            if len(candidates) == 1 and candidates[0].slurs == [m.Slur("stop", 1)]:
                bass = sorted((n for n in following if n.staff == 2), key=lambda n: n.start)
                next_slur = next((s for n in bass for s in n.slurs), None)
                _recover_run(measure, candidates[0], not upper, next_slur)
        if not pending[2] and not any(s.number == 2 for n in notes for s in n.slurs):
            stops = [n for n in following if n.staff == 2 and n.start == 0 and n.slurs]
            if len(stops) == 1 and stops[0].slurs == [m.Slur("stop", 2)]:
                _recover_return(measure, stops[0])
        for n in notes:
            for slur in n.slurs:
                number = slur.number
                if number in (1, 2):
                    pending[number] = max(0, pending[number] + (1 if slur.type == "start" else -1))
