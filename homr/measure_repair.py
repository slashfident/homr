"""Repairs the measures of a part which don't make sense after all readings are combined."""

from collections import Counter
from fractions import Fraction

from homr.beam_repair import (
    add_missing_dots,
    count_long_shared_notes,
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
# Fewer notes than this which miss a dot at a shared notehead are misread
_MIN_MARKED = 3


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


def _with_missing_dots(measures: list[Measure], target: Fraction) -> list[Measure]:
    """
    Some editions mark notes of a beam with a longer note of a second voice and leave out its
    rests. Then these notes miss a dot all over the page, but none is printed.
    """
    dotted = [add_missing_dots(m, target) for m in measures]
    marked = sum(
        count_long_shared_notes(a)
        for a, b in zip(measures, dotted, strict=True)
        if a.symbols != b.symbols
    )
    return measures if marked >= _MIN_MARKED else dotted


def repair_measures(symbols: list[EncodedSymbol]) -> list[EncodedSymbol]:
    symbols = drop_false_octave_shifts(symbols)
    result: list[EncodedSymbol] = []
    for section in _split_by_time_signature(split_into_measures(symbols)):
        target = _usual_length(section)
        measures = []
        for read in section:
            measure = read if target is None else restore_sextuplets_with_rest(read, target)
            repaired = repair_with_beams(remove_false_triplets(measure, target), target)
            measures.append(repaired if target is None else repair_length(repaired, target))
        if target is not None:
            measures = _with_missing_dots(measures, target)
        result.extend(symbol for measure in measures for symbol in measure.symbols)
    return result
