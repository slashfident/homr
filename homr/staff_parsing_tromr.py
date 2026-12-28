import math
from collections import Counter
from fractions import Fraction

from homr.beam_retry import retry_overfull
from homr.model import BarLine, Note, Staff, note_names
from homr.rereading import reread
from homr.transformer.configs import Config
from homr.transformer.staff2score import Staff2Score
from homr.transformer.vocabulary import (
    EncodedSymbol,
    is_upper_or_has_no_position,
    nonote,
)
from homr.type_definitions import NDArray

inference: Staff2Score | None = None


def parse_staff_tromr(staff: Staff, staff_image: NDArray, config: Config) -> list[EncodedSymbol]:
    symbols = predict_best(staff_image, staff=staff, config=config)
    if inference is not None:
        symbols = retry_overfull(symbols, staff_image, staff, inference)
    _recover_staff_pitches(staff, symbols)
    return symbols


def reread_staff_tromr(
    symbols: list[EncodedSymbol],
    staff: Staff,
    staff_image: NDArray,
    typical: Fraction | None,
    key: str | None,
) -> list[EncodedSymbol]:
    """
    Reads a staff again whose symbols from parse_staff_tromr don't make sense.
    typical is the usual length of a measure, key the usual key of the part.
    """
    if inference is None:
        return symbols
    symbols = reread(symbols, staff_image, staff, inference, typical, key)
    _recover_staff_pitches(staff, symbols)
    return symbols


def _recover_staff_pitches(staff: Staff, symbols: list[EncodedSymbol]) -> None:
    if not staff.is_grandstaff:
        _recover_pitches(staff, symbols, "upper")
    elif pair := staff.split():
        _recover_pitches(pair[0], symbols, "upper")
        _recover_pitches(pair[1], symbols, "lower")


def _recover_pitches(staff: Staff, symbols: list[EncodedSymbol], position: str) -> None:
    """Align the transformer's notes to independent segmentation detections by bar."""
    bars = sorted(s.center[0] for s in staff.symbols if isinstance(s, BarLine))
    ends = [i for i, s in enumerate(symbols) if "barline" in s.rhythm or "repeat" in s.rhythm]
    if not bars or len(bars) != len(ends):
        return
    first = 0
    left = -math.inf
    heads = sorted(staff.get_notes(), key=lambda n: n.center[0])
    for end, right in zip(ends, bars, strict=True):
        notes = [
            s
            for s in symbols[first:end]
            if s.position.startswith(position) and s.rhythm.startswith(("note", "rest"))
        ]
        if all(n.position == position and n.rhythm.startswith("note") for n in notes):
            detected = [n for n in heads if left < n.center[0] < right]
            _recover_run(notes, detected, float(staff.average_unit_size))
        first = end + 1
        left = right


def _recover_run(notes: list[EncodedSymbol], heads: list[Note], unit: float) -> None:
    """Only repair missing pitch or repeated attention in an unambiguous single voice."""
    if len(notes) < 6 or len(notes) != len(heads) or not math.isfinite(unit) or unit <= 0:
        return
    if any(b.center[0] - a.center[0] < unit for a, b in zip(heads, heads[1:], strict=False)):
        return
    # A staff step is one diatonic pitch. Infer the clef offset from independent
    # agreements, so a clef or octave change cannot silently shift an entire run.
    offsets: list[int | None] = []
    xs = []
    for note, head in zip(notes, heads, strict=True):
        if note.coordinates is None:
            return
        x = float(note.coordinates[0])
        if not math.isfinite(x) or abs(x - head.center[0]) > 3 * unit:
            return
        xs.append(x)
        p = note.pitch
        if p == nonote:
            offsets.append(None)
        elif len(p) == 2 and p[0] in note_names and p[1].isdecimal():
            offsets.append(7 * int(p[1]) + note_names.index(p[0]) - head.position)
        else:
            return
    consensus = Counter(v for v in offsets if v is not None).most_common(1)
    if not consensus or consensus[0][1] < 0.8 * len(notes):
        return
    offset = consensus[0][0]
    for i in range(1, len(notes) - 1):
        if offsets[i - 1] != offset or offsets[i + 1] != offset:
            continue
        if abs(xs[i] - heads[i].center[0]) > 1.5 * unit:
            continue
        if offsets[i] is not None and not (
            notes[i].pitch == notes[i - 1].pitch
            and abs(xs[i] - xs[i - 1]) < 0.2 * unit
            and abs(heads[i].position - heads[i - 1].position) == 1
        ):
            continue
        octave, step = divmod(offset + heads[i].position, 7)
        if 0 <= octave <= 9:
            notes[i].pitch = note_names[step] + str(octave)
            notes[i].coordinates = heads[i].center


def predict_best(org_image: NDArray, staff: Staff, config: Config) -> list[EncodedSymbol]:
    global inference  # noqa: PLW0603
    if inference is None:
        inference = Staff2Score(config)

    result = inference.predict(org_image)
    if staff.is_grandstaff:
        return result
    return [r for r in result if is_upper_or_has_no_position(r.position)]
