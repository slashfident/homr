"""Check whether a decoded flat really cancels an earlier printed natural."""

from homr.performance import Anchor
from homr.type_definitions import NDArray


def _follows_natural(anchor: Anchor) -> bool:
    """Only repair the final occurrence, without changing later notes or ties."""
    note = anchor.note
    fields = ("staff", "pitch/step", "pitch/octave")
    same = [
        n
        for n in anchor.measure.findall("note")
        if all(n.findtext(field) == note.findtext(field) for field in fields)
    ]
    if len(same) < 2 or same[-1] is not note:
        return False
    previous = same[-2]
    return (
        previous.findtext("accidental") == "natural"
        and previous.findtext("pitch/alter", "0") == "0"
        and all(n.findtext("voice") == note.findtext("voice") for n in same)
        and not any(n.find(tag) is not None for n in (previous, note) for tag in ("tie", "chord"))
    )


def _clear_gap(
    ink: NDArray, heads: list[tuple[float, float]], x: float, y: float, unit: float
) -> bool:
    # Bound the search by another nearby head. With open space or a chord,
    # the accidental could be farther left than the expected sign position.
    neighbors = [hx for hx, hy in heads if hx < x and abs(hy - y) < 1.2 * unit]
    if not neighbors or not 2.2 * unit < x - max(neighbors) < 3.5 * unit:
        return False
    left = round(max(neighbors) + 0.65 * unit)
    right = round(x - 0.65 * unit)
    top, bottom = round(y - 1.4 * unit), round(y + 0.5 * unit)
    if top < 0 or bottom > len(ink) or right <= left:
        return False
    # Horizontal staff lines contribute only a few pixels per column. Even
    # a partially printed flat has a tall vertical stroke or a dark bowl.
    gap = ink[top:bottom, left:right]
    return bool(gap.size and gap.sum(axis=0).max() < 0.6 * unit)


def restore_carried_naturals(
    notes: list[Anchor],
    ink: NDArray,
    heads: list[tuple[float, float]],
    unit: float,
    origin: tuple[int, int],
    line: float,
    top_pitch: int,
) -> None:
    """Use the verified staff geometry and heads from the printed-natural pass."""
    left, top = origin
    for anchor in notes:
        note = anchor.note
        accidental, alter = note.find("accidental"), note.find("pitch/alter")
        if accidental is None or accidental.text != "flat" or alter is None or alter.text != "-1":
            continue
        if not _follows_natural(anchor):
            continue
        matches = [
            (x, y)
            for x, y in heads
            if abs(anchor.x - left - x) < unit and abs(anchor.y - top - y) < 4 * unit
        ]
        if len(matches) != 1:
            continue
        x, y = matches[0]
        position = (line - y) * 2 / unit
        if abs(position - round(position)) > 0.35:
            continue
        octave, step = divmod(top_pitch + round(position), 7)
        if (
            note.findtext("pitch/step") == "CDEFGAB"[step]
            and note.findtext("pitch/octave") == str(octave)
            and _clear_gap(ink, heads, x, y, unit)
        ):
            alter.text = "0"
            note.remove(accidental)
