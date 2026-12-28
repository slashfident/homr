"""
Plays notes at their plain value which were read as a triplet by mistake.

The transformer sometimes takes a fingering 3 for a triplet, e.g. in three eighths of a 12/8
measure. The triplet is shorter than the notes, so the voice stops before its next note. If
that gap closes with the plain values and the measure keeps its length, it wasn't a triplet.
"""

from fractions import Fraction

from homr.music_xml.tokens import is_timed
from homr.rereading import Measure, fit_measure
from homr.transformer.vocabulary import EncodedSymbol


def _is_triplet(symbol: EncodedSymbol) -> bool:
    return is_timed(symbol) and symbol.get_duration().actual_notes == 3  # noqa: PLR2004


def _runs_of_triplets(measure: Measure) -> list[set[int]]:
    """The triplet notes (by id) of chords which follow each other in their voices."""
    runs: list[set[int]] = [set()]
    positions: set[str] = set()
    for group in measure.groups:
        timed = group.timed()
        triplets = [s for s in timed if _is_triplet(s)]
        if any(s.position in positions and not _is_triplet(s) for s in timed):
            runs.append(set())
            positions = set()
        runs[-1] |= {id(s) for s in triplets}
        positions |= {s.position for s in triplets}
    return [run for run in runs if run]


def remove_false_triplets(measure: Measure, target: Fraction | None) -> Measure:
    """target is the usual length of the measures, if it's known"""
    measure = fit_measure(measure, target)
    # The runs know the symbols by their ids, the position in the measure stays the same
    places = {id(s): i for i, s in enumerate(measure.symbols)}
    for run in _runs_of_triplets(measure):
        indices = {places[symbol] for symbol in run}
        trial = fit_measure(
            Measure(
                [s.remove_tuplet() if i in indices else s for i, s in enumerate(measure.symbols)],
                measure.clefs,
            ),
            target,
        )
        if trial.breaks < measure.breaks and trial.end == measure.end:
            measure = trial
    return measure
