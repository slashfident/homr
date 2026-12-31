"""Reconcile a triplet ornament and paired notes against a sustained voice."""

from copy import copy

from homr.music_xml.tokens import length
from homr.rereading import Measure, split_into_measures
from homr.transformer.vocabulary import EncodedSymbol, is_lower_position
from homr.triplet_restoration import _as_triplet


def _one_beam(notes: list[EncodedSymbol]) -> bool:
    return (
        len(notes) >= 2
        and "beamStart" in notes[0].slur
        and "beamStop" in notes[-1].slur
        and all("beamContinue" in n.slur for n in notes[1:-1])
    )


def _repair(measure: Measure) -> list[EncodedSymbol]:
    """The next simultaneous attack must coincide with the held note's end."""
    groups = measure.groups
    if not groups or len(groups[0].timed()) != 3:
        return measure.symbols
    fast, pulse, held = sorted(groups[0].timed(), key=length)
    if (
        fast.rhythm not in ("note_16", "note_32")
        or pulse.rhythm not in ("note_8", "note_16")
        or not held.rhythm.startswith("note")
        or length(pulse) != 2 * length(fast)
        or is_lower_position(fast.position) != is_lower_position(held.position)
        or is_lower_position(pulse.position) == is_lower_position(held.position)
    ):
        return measure.symbols
    voices = {fast.position, pulse.position, held.position}
    if len(voices) != 3:
        return measure.symbols
    # Find the point where all three voices enter together again. Each
    # preceding column must have exactly one attack in the moving hand.
    melody = []
    bass = []
    columns = []
    for i, group in enumerate(groups):
        notes = group.timed()
        if i and {n.position for n in notes} == voices:
            break
        moving = [
            n for n in notes if n is not held and n.position in (fast.position, held.position)
        ]
        other = [n for n in notes if n.position == pulse.position]
        if len(moving) != 1 or len(other) > 1 or len(notes) != len(other) + 1 + (i == 0):
            return measure.symbols
        melody.extend(moving)
        if other:
            bass.extend(other)
            columns.append(i)
    else:
        return measure.symbols
    if len(bass) * length(pulse) != length(held):
        return measure.symbols
    # The accompaniment marks every third attack in the ornament and
    # every attack after it. Solve for the number of triplets from the
    # excess attacks, then verify the complete alignment and all beams.
    triples, remainder = divmod(len(melody) - len(bass), 2)
    boundary = 3 * triples
    if (
        remainder
        or triples < 2
        or columns != [*range(0, boundary, 3), *range(boundary, len(melody))]
    ):
        return measure.symbols
    run, tail = melody[:boundary], melody[boundary:]
    if not all(_one_beam(g) for g in (run, tail, bass[:triples], bass[triples:])):
        return measure.symbols
    if (
        any(n.rhythm != fast.rhythm or n.position != fast.position for n in run)
        or any(n.rhythm != pulse.rhythm for n in bass[:triples])
        or any(n.rhythm not in (pulse.rhythm, fast.rhythm) for n in tail + bass[triples:])
        or any(n.rhythm != pulse.rhythm or n.position != fast.position for n in (tail[0], tail[-1]))
        or not any(n.position == held.position for n in tail[1:-1])
    ):
        return measure.symbols
    fixes = {id(n): _as_triplet(n) for n in run}
    for index, n in enumerate(tail + bass[triples:]):
        if n.position != held.position and n.rhythm == pulse.rhythm:
            continue
        changed = copy(n)
        changed.rhythm = pulse.rhythm
        changed._duration = None
        if n.position == held.position:
            changed.position = fast.position
            # Attention can follow the accompanying note onto the wrong staff.
            # Interpolate between the two neighbors on the continuing beam.
            a, b = tail[index - 1].image_coordinates, tail[index + 1].image_coordinates
            if a and b and n.image_coordinates:
                changed.image_coordinates = (n.image_coordinates[0], (a[1] + b[1]) / 2)
        fixes[id(n)] = changed
    trial = Measure([fixes.get(id(s), s) for s in measure.symbols], measure.clefs)
    if trial.groups[len(melody)].start == length(held) and trial.breaks < measure.breaks:
        return trial.symbols
    return measure.symbols


def restore_ornament_groups(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    """Restore only when beam groups and the independent held voice agree."""
    return [s for measure in split_into_measures(symbols) for s in _repair(measure)]
