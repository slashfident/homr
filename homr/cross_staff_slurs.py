"""Pair decoded slur endpoints across a staff or voice change in a beamed line."""

from itertools import pairwise

from homr.music_xml import model as m


def _step(a: m.Note, b: m.Note) -> bool:
    heights = []
    for pitch in (a.pitch, b.pitch):
        if pitch is None or pitch.step not in tuple("CDEFGAB") or not pitch.octave.isdecimal():
            return False
        heights.append(7 * int(pitch.octave) + "CDEFGAB".index(pitch.step))
    return abs(heights[0] - heights[1]) == 1


def _beam(group: list[m.Note]) -> bool:
    return (
        len(group) >= 3
        and (1, "begin") in group[0].beams
        and (1, "end") in group[-1].beams
        and all((1, "continue") in n.beams for n in group[1:-1])
        and all(n.voice == group[0].voice for n in group)
        and all(a.end == b.start for a, b in pairwise(group))
    )


def _run(measure: m.Measure, start: m.Note) -> list[m.Note]:
    # A change in the majority staff of consecutive beams can switch XML
    # voices. Work in musical time, even if the stop is written first.
    notes = measure.notes()
    run = sorted(
        (n for n in notes if n.start >= start.start and n.duration == start.duration and n.beams),
        key=lambda n: n.start,
    )
    ends = [i + 1 for i, n in enumerate(run) if (1, "end") in n.beams]
    if len(ends) != 2 or run[0] is not start:
        return []
    # Joining a printed measure split across systems can leave the end of
    # the crossing in mid-measure. Require an explicit stop before the clef
    # change, never look ahead to the following bar for such a run.
    last = run[-1]
    if last.end != measure.end() and not (
        last.staff != start.staff
        and last.slurs == [m.Slur("stop", last.staff)]
        and any(
            isinstance(i, m.Clef) and i.staff == start.staff and i.time == last.end
            for i in measure.items
        )
    ):
        return []
    left, right = run[: ends[0]], run[ends[0] :]
    if not _beam(left) or not _beam(right):
        return []
    crossing = any(a.staff != b.staff for group in (left, right) for a, b in pairwise(group))
    if not crossing and len({n.staff for n in run}) != 1:
        return []
    # The first head in the new voice can lose its beam when the next
    # note switches staves. Require a unique stepwise link on both sides.
    if left[-1].end != right[0].start:
        if not crossing:
            return []
        links = [
            n
            for n in notes
            if n.start == left[-1].end and n.end == right[0].start and n.duration == start.duration
        ]
        if len(links) != 1 or links[0].voice != right[0].voice or links[0].beams:
            return []
        if not _step(left[-1], links[0]) or not _step(links[0], right[0]):
            return []
        run.insert(len(left), links[0])
    elif left[-1].voice != right[0].voice and not _step(left[-1], right[0]):
        return []
    if any(n.is_chord or n.is_hidden or n.is_grace or n.is_rest for n in run):
        return []
    if any(n.slurs or n.ties or n.tied for n in run[1:-1]):
        return []
    if "start" in start.ties or run[-1].ties or run[-1].tied:
        return []
    return run


def _stop(run: list[m.Note], following: list[m.Note]) -> m.Slur | None:
    first, last = run[0], run[-1]
    if last.slurs:
        if last.staff != first.staff and last.slurs == [m.Slur("stop", last.staff)]:
            return last.slurs[0]
        return None

    # A scale returning to the lower staff can close on the next downbeat,
    # even as a different slur opens there. Do not invent a missing stop.
    downbeat = [n for n in following if n.start == 0]
    if any(n.staff != first.staff for n in run):
        destination = last.staff
    else:
        # If the crossing is at the barline, require an uninterrupted
        # scale and a stop/start on the other staff.
        destination = 3 - last.staff
        if not all(_step(a, b) for a, b in pairwise(run)):
            return None
        if any(m.Slur("stop", last.staff) in n.slurs for n in downbeat):
            return None
    downbeat = [n for n in downbeat if n.staff == destination]
    if not any(m.Slur("start", destination) in n.slurs for n in downbeat):
        return None
    if not all(_step(a, b) for a, b in pairwise(run[-3:])):
        return None
    stops = [
        s
        for n in downbeat
        if not (n.ties or n.tied or n.is_chord or n.is_hidden or n.is_grace) and _step(last, n)
        for s in n.slurs
        if s == m.Slur("stop", destination)
    ]
    return stops[0] if len(stops) == 1 else None


def _shared_start(
    measure: m.Measure, start: m.Note, following: list[m.Note]
) -> tuple[m.Note, m.Note] | None:
    # At a unison two voices share one head. The sustained upper voice
    # can absorb the start belonging to a scale in the lower voice.
    if start.staff != 1 or start.stem != "up" or start.ties or start.end != measure.end():
        return None
    unison = [
        n for n in following if not n.start and n.staff == start.staff and n.pitch == start.pitch
    ]
    if len(unison) != 2 or {n.stem for n in unison} != {"up", "down"}:
        return None
    target = next(n for n in unison if n.stem == "down")
    if target.slurs != [m.Slur("stop", target.staff)] or target.ties:
        return None
    pickups = [
        n
        for n in measure.notes()
        if n.start == start.start and n.ties == ["stop"] and (1, "begin") in n.beams
    ]
    if len(pickups) != 1 or pickups[0].slurs or pickups[0].staff != start.staff:
        return None
    run = _run(measure, pickups[0])
    if not run or run[1].staff != 2 or run[-1].voice != target.voice or run[-1].slurs:
        return None
    if not all(_step(a, b) for a, b in pairwise([*run[1:], target])):
        return None
    return run[1], target


def pair_cross_staff_slurs(part: m.Part) -> None:
    """Reserve independent numbers for crossing arcs; keep simultaneous slurs intact."""
    if not part.has_two_staves:
        return
    used = {s.number for measure in part.measures for n in measure.notes() for s in n.slurs}
    available = iter(i for i in range(3, 17) if i not in used)
    for index, measure in enumerate(part.measures):
        following = part.measures[index + 1].notes() if index + 1 < len(part.measures) else []
        notes = measure.notes()
        for start in notes:
            if start.slurs != [m.Slur("start", start.staff)]:
                continue
            if any(n.start > start.start and m.Slur("stop", start.staff) in n.slurs for n in notes):
                continue
            source = start
            if not start.beams:
                shared = _shared_start(measure, start, following)
                if shared is None:
                    continue
                source, target = shared
                stop = target.slurs[0]
            elif start.duration and (1, "begin") in start.beams:
                run = _run(measure, start)
                if not run:
                    continue
                matched = _stop(run, following)
                if matched is None:
                    continue
                stop = matched
            else:
                continue
            number = next(available, None)
            if number is None:
                return
            if source is not start:
                source.slurs.append(start.slurs.pop())
            source.slurs[0].number = stop.number = number
