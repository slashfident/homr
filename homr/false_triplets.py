"""
Plays notes at their plain value which were read as a triplet by mistake.

The transformer sometimes takes a fingering 3 for a triplet, e.g. in three eighths of a 12/8
measure. The triplet is shorter than the notes, so the voice stops before its next note. If
that gap closes with the plain values and the measure keeps its length, it wasn't a triplet.
"""

from homr.music_xml.tokens import is_timed
from homr.rereading import Measure, split_into_measures
from homr.transformer.vocabulary import EncodedSymbol


def _is_triplet(symbol: EncodedSymbol) -> bool:
    return is_timed(symbol) and symbol.get_duration().actual_notes == 3  # noqa: PLR2004


def _runs_of_triplets(measure: Measure) -> list[set[int]]:
    """The triplet notes (by id) of chords which follow each other."""
    runs: list[set[int]] = [set()]
    for group in measure.groups:
        triplets = {id(s) for s in group.timed() if _is_triplet(s)}
        if triplets:
            runs[-1] |= triplets
        elif runs[-1]:
            runs.append(set())
    return [run for run in runs if run]


def _remove_from_measure(measure: Measure) -> list[EncodedSymbol]:
    # The runs know the symbols by their ids, the position in the measure stays the same
    places = {id(s): i for i, s in enumerate(measure.symbols)}
    for run in _runs_of_triplets(measure):
        indices = {places[symbol] for symbol in run}
        trial = Measure(
            [s.remove_tuplet() if i in indices else s for i, s in enumerate(measure.symbols)]
        )
        if trial.breaks < measure.breaks and trial.end == measure.end:
            measure = trial
    return measure.symbols


def remove_false_triplets(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    return [s for m in split_into_measures(symbols) for s in _remove_from_measure(m)]
