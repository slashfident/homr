"""Repairs the measures of a part which don't make sense after all readings are combined."""

from collections import Counter
from fractions import Fraction

from homr.beam_repair import (
    add_missing_dots,
    drop_false_octave_shifts,
    repair_with_beams,
)
from homr.false_triplets import remove_false_triplets
from homr.length_repair import repair_length, restore_sextuplets_with_rest
from homr.music_xml.tokens import end_of
from homr.rereading import Measure, fit_measure, split_into_measures
from homr.transformer.vocabulary import EncodedSymbol

# Music in a free or changing meter has no usual length
_MIN_SHARE = 0.65
_MIN_MEASURES = 4


def _usual_length(measures: list[Measure]) -> Fraction | None:
    lengths = Counter(m.end for m in measures if m.end > 0)
    if lengths.total() < _MIN_MEASURES:
        return None
    result = lengths.most_common(1)[0][0]
    # The export can fit measures in which only the voices overlap
    fits = sum(end_of(fit_measure(m, result).groups, result) == result for m in measures)
    return result if fits >= _MIN_SHARE * lengths.total() else None


def _split_by_time_signature(measures: list[Measure]) -> list[list[Measure]]:
    sections: list[list[Measure]] = [[]]
    for measure in measures:
        if any(s.rhythm.startswith("timeSignature") for s in measure.symbols):
            sections.append([])
        sections[-1].append(measure)
    return sections


def repair_measures(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    symbols = drop_false_octave_shifts(symbols)
    result: list[EncodedSymbol] = []
    for section in _split_by_time_signature(split_into_measures(symbols)):
        target = _usual_length(section)
        for read in section:
            measure = read if target is None else restore_sextuplets_with_rest(read, target)
            repaired = repair_with_beams(remove_false_triplets(measure, target), target)
            if target is not None:
                repaired = add_missing_dots(repair_length(repaired, target), target)
            result.extend(repaired.symbols)
    return result
