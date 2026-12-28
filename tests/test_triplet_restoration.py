import unittest

from homr.transformer.vocabulary import EncodedSymbol
from homr.triplet_restoration import restore_unmarked_triplets
from training.transformer.training_vocabulary import read_token_lines

HEADER = """clef_G2 _ _ _ _ upper&clef_F4 _ _ _ _ lower
keySignature_0 . . . . .
timeSignature/4 . . . . ."""

BARLINE = "barline . . . . ."

# Two beats: three eighths in the right hand against one quarter in the left, twice.
THREES_AGAINST_QUARTERS = """note_8 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 F5 _ _ _ upper&note_4 G2 _ _ _ lower
note_8 E5 _ _ _ upper
note_8 D5 _ _ _ upper
barline . . . . ."""


# Two beats that add up as they are: two eighths in the right hand against each quarter in the left.
PAIRS_AGAINST_QUARTERS = """note_8 C5 _ _ _ upper&note_4 C3 _ _ _ lower
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper&note_4 G2 _ _ _ lower
note_8 F5 _ _ _ upper
barline . . . . ."""

# As THREES_AGAINST_QUARTERS, with the hands swapped.
THREES_IN_THE_LEFT_HAND = """note_4 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 E3 _ _ _ lower
note_8 G3 _ _ _ lower
note_4 D5 _ _ _ upper&note_8 B2 _ _ _ lower
note_8 D3 _ _ _ lower
note_8 G3 _ _ _ lower
barline . . . . ."""


# As THREES_AGAINST_QUARTERS, with a second voice in the right hand moving along in thirds.
THREES_IN_TWO_VOICES = """note_8 E5 _ _ _ upper&note_8 C5 _ _ _ upper2&note_4 C3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 D5 _ _ _ upper2
note_8 G5 _ _ _ upper&note_8 E5 _ _ _ upper2
note_8 A5 _ _ _ upper&note_8 F5 _ _ _ upper2&note_4 G2 _ _ _ lower
note_8 G5 _ _ _ upper&note_8 E5 _ _ _ upper2
note_8 F5 _ _ _ upper&note_8 D5 _ _ _ upper2
barline . . . . ."""


# Six eighths in the right hand against one half note in the left: one triplet alone would not
# make the hands meet, two do.
SIX_AGAINST_A_HALF = """note_8 C5 _ _ _ upper&note_2 C3 _ _ _ lower
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 F5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 D5 _ _ _ upper
barline . . . . ."""


# The right hand on its own: nothing in the measure says how long its six eighths take.
SIX_ALONE = """note_8 C5 _ _ _ upper
note_8 D5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 F5 _ _ _ upper
note_8 E5 _ _ _ upper
note_8 D5 _ _ _ upper
barline . . . . ."""


# Both hands play eighths together: the measure makes sense as it is, and it would as triplets too.
EIGHTHS_IN_BOTH_HANDS = """note_8 C5 _ _ _ upper&note_8 C3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 F5 _ _ _ upper&note_8 F3 _ _ _ lower
note_8 E5 _ _ _ upper&note_8 E3 _ _ _ lower
note_8 D5 _ _ _ upper&note_8 D3 _ _ _ lower
barline . . . . ."""


# As THREES_AGAINST_QUARTERS, but the right hand is silent.
THREE_RESTS_AGAINST_QUARTERS = """rest_8 _ _ _ _ upper&note_4 C3 _ _ _ lower
rest_8 _ _ _ _ upper
rest_8 _ _ _ _ upper
rest_8 _ _ _ _ upper&note_4 G2 _ _ _ lower
rest_8 _ _ _ _ upper
rest_8 _ _ _ _ upper
barline . . . . ."""


def _voice(*parts: str) -> list[EncodedSymbol]:
    return read_token_lines("\n".join(parts).splitlines())


def _rhythms(symbols: list[EncodedSymbol], position: str) -> list[str]:
    return [
        s.rhythm
        for s in symbols
        if s.position == position and s.rhythm.startswith(("note", "rest"))
    ]


def _against_eighths(note: str, count: int, eighths: int) -> str:
    """So many notes in the right hand, in groups of three against eighths in the left."""
    lines = [
        f"{note} C5 _ _ _ upper"
        + ("&note_8 C3 _ _ _ lower" if i % 3 == 0 and i // 3 < eighths else "")
        for i in range(count)
    ]
    return "\n".join([*lines, BARLINE])


def _against_a_quarter_and_a_half(last_note: str) -> str:
    """
    Three beats of 9/16: the right hand holds a note for two beats and then plays
    last_note, which is a dotted eighth, against three sixteenths per beat.
    """
    beat = "note_16 C3 _ _ _ lower\n" * 2
    return (
        "note_4. C5 _ _ _ upper&note_16 C3 _ _ _ lower\n"
        + beat
        + "note_16 C3 _ _ _ lower\n"
        + beat
        + f"{last_note} C5 _ _ _ upper&note_16 C3 _ _ _ lower\n"
        + beat
        + BARLINE
    )


class TestTripletRestoration(unittest.TestCase):
    def test_three_equal_notes_against_one_beat_become_a_triplet(self) -> None:
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 6)

    def test_notes_that_fill_their_beats_are_left_alone(self) -> None:
        voice = _voice(HEADER, *[PAIRS_AGAINST_QUARTERS] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_8"] * 12)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 6)

    def test_triplets_are_found_in_either_hand(self) -> None:
        voice = _voice(HEADER, *[THREES_IN_THE_LEFT_HAND] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_4"] * 6)
        self.assertEqual(_rhythms(result, "lower"), ["note_12"] * 18)

    def test_voices_which_move_together_become_triplets_together(self) -> None:
        voice = _voice(HEADER, *[THREES_IN_TWO_VOICES] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "upper2"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 6)

    def test_threes_in_a_row_against_one_long_note_become_triplets_together(self) -> None:
        voice = _voice(HEADER, *[SIX_AGAINST_A_HALF] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)
        self.assertEqual(_rhythms(result, "lower"), ["note_2"] * 3)

    def test_a_page_with_triplets_in_only_two_places_is_left_alone(self) -> None:
        # One or two odd measures are more likely misread in some other way
        voice = _voice(
            HEADER,
            THREES_AGAINST_QUARTERS,
            PAIRS_AGAINST_QUARTERS,
            THREES_AGAINST_QUARTERS,
            PAIRS_AGAINST_QUARTERS,
        )

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_8"] * 20)

    def test_triplets_which_were_read_as_such_count_for_the_page(self) -> None:
        printed = THREES_AGAINST_QUARTERS.replace("note_8", "note_12")
        voice = _voice(HEADER, printed, *[THREES_AGAINST_QUARTERS] * 2)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 18)

    def test_on_a_page_in_triplets_a_measure_which_makes_sense_is_left_alone(self) -> None:
        # Nothing in the measure says how long the six eighths take, so they stay as read
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 6, SIX_ALONE)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 36 + ["note_8"] * 6)

    def test_on_a_page_in_triplets_hands_moving_together_are_left_alone(self) -> None:
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 6, EIGHTHS_IN_BOTH_HANDS)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 36 + ["note_8"] * 6)
        self.assertEqual(_rhythms(result, "lower"), ["note_4"] * 12 + ["note_8"] * 6)

    def test_on_a_page_in_triplets_notes_that_fill_their_beats_are_still_left_alone(self) -> None:
        voice = _voice(HEADER, *[THREES_AGAINST_QUARTERS] * 6, PAIRS_AGAINST_QUARTERS)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_12"] * 36 + ["note_8"] * 4)

    def test_music_without_barlines_is_left_alone(self) -> None:
        # Without barlines there are no measures to make sense of
        without_barline = THREES_AGAINST_QUARTERS.removesuffix("\n" + BARLINE)
        voice = _voice(HEADER, *[without_barline] * 6, BARLINE)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_8"] * 36)

    def test_three_rests_are_not_a_triplet(self) -> None:
        voice = _voice(HEADER, *[THREE_RESTS_AGAINST_QUARTERS] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["rest_8"] * 18)

    def test_a_long_run_of_triplets_which_fits_the_meter_needs_no_others(self) -> None:
        header = HEADER.replace("timeSignature/4", "timeSignature12/8")
        voice = _voice(header, _against_eighths("note_16", 36, 12))

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_24"] * 36)
        self.assertEqual(_rhythms(result, "lower"), ["note_8"] * 12)

    def test_the_other_measures_tell_the_meter_too(self) -> None:
        plain = "\n".join(["note_1. C5 _ _ _ upper&note_1. C3 _ _ _ lower", BARLINE])
        voice = _voice(HEADER, *[plain] * 3, _against_eighths("note_16", 36, 12))

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_1."] * 3 + ["note_24"] * 36)

    def test_a_long_run_which_does_not_fit_the_meter_is_left_alone(self) -> None:
        header = HEADER.replace("timeSignature/4", "timeSignature4/4")
        voice = _voice(header, _against_eighths("note_16", 36, 12))

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "upper"), ["note_16"] * 36)

    def test_a_missed_dot_makes_no_triplets_where_the_measure_has_its_length(self) -> None:
        header = HEADER.replace("timeSignature/4", "timeSignature9/16")
        voice = _voice(header, *[_against_a_quarter_and_a_half("note_8")] * 3)

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "lower"), ["note_16"] * 27)

    def test_most_measures_tell_the_length_if_no_meter_is_printed(self) -> None:
        voice = _voice(
            HEADER,
            *[_against_a_quarter_and_a_half("note_8.")] * 5,
            *[_against_a_quarter_and_a_half("note_8")] * 3,
        )

        result = restore_unmarked_triplets(voice)

        self.assertEqual(_rhythms(result, "lower"), ["note_16"] * 72)
