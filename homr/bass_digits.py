"""Use the printed order to locate fingerings on displaced beamed runs."""

from dataclasses import replace
from itertools import pairwise
from math import isfinite
from statistics import median
from typing import TYPE_CHECKING

from homr.digit_check import _heads, _pitch
from homr.type_definitions import NDArray

if TYPE_CHECKING:
    from homr.performance import Anchor


def _displaced_run(group: list["Anchor"], unit: float) -> bool:
    # A backwards jump in a single regular voice contradicts the onset order.
    if len(group) < 8 or not any(a.x - b.x > unit for a, b in pairwise(group)):
        return False
    first = group[0]
    notes = [n for n in first.measure.findall("note") if n.findtext("staff", "1") == first.staff]
    duration = first.note.findtext("duration", "")
    return (
        notes == [a.note for a in group]
        and duration.isdecimal()
        and int(duration) > 0
        and len({n.findtext("voice", "1") for n in notes}) == 1
        and sum(n.find("beam") is None for n in notes) <= 1
        and all(
            n.findtext("duration") == duration
            and n.find("chord") is None
            and n.find("grace") is None
            and n.findtext("pitch/step") in tuple("CDEFGAB")
            and n.findtext("pitch/octave", "").isdecimal()
            for n in notes
        )
    )


def align_digit_runs(row: list["Anchor"], image: NDArray, top: int, unit: float) -> list["Anchor"]:
    """Return digit-only positions when every pitch agrees with one ordered head."""
    if not isfinite(unit) or unit < 8 or not image.size:
        return row
    groups: dict[tuple[object, str], list[Anchor]] = {}
    for a in row:
        groups.setdefault((a.measure, a.staff), []).append(a)
    heads = None
    aligned = {}
    for group in groups.values():
        if not _displaced_run(group, unit):
            continue
        if heads is None:
            heads = _heads(image, top, unit)
        left, right = group[0].x - 2 * unit, group[-1].x + 2 * unit
        upper = min(a.y for a in group) - 4 * unit
        lower = max(a.y for a in group) + 4 * unit
        points = sorted((x, y) for x, y in heads if left < x < right and upper < y < lower)
        if len(points) != len(group):
            continue
        gaps = [b[0] - a[0] for a, b in pairwise(points)]
        gap = median(gaps)
        if min(gaps) < max(unit, 0.6 * gap) or max(gaps) > 1.65 * gap:
            continue
        pairs = list(zip(group, points, strict=True))
        if any(abs(a.x - x) > 2.25 * gap or abs(a.y - y) > 4 * unit for a, (x, y) in pairs):
            continue
        # A diatonic step moves a head by half a staff space. The resulting
        # reference must agree across the entire run, independent of clef.
        refs = [2 * y / unit + _pitch(a) for a, (_, y) in pairs]
        if max(refs) - min(refs) < 0.48 and len({_pitch(a) for a in group}) >= 3:
            aligned.update({a: replace(a, x=x, y=y) for a, (x, y) in pairs})
    return [aligned.get(a, a) for a in row] if aligned else row
