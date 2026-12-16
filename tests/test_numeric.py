import time
from decimal import Decimal

from hybrid_rag.numeric import figures, found_in, matches


def test_figures_scale_units() -> None:
    found = figures("Capex was $1,577.00 million, or 1.58 billion, and margin 12.5%.")
    values = [(f.value, f.percent) for f in found]
    assert (Decimal("1577000000.00"), False) in values
    assert (Decimal("1580000000"), False) in values
    assert (Decimal("12.5"), True) in values


def test_answer_matching_reference_after_units_and_rounding() -> None:
    assert matches("1.58 billion", "Capital expenditure was $1,577.00 million [1].") is True


def test_percent_must_match_to_reference_precision() -> None:
    assert matches("12.5%", "The margin was 12% [2].") is False
    assert matches("12.5%", "The margin was 12.50% [2].") is True


def test_percent_is_not_compared_with_plain_numbers() -> None:
    assert matches("12.5%", "There were 12.5 thousand stores [1].") is False


def test_negative_and_parentheses() -> None:
    assert matches("-$45 million", "a loss of $(45) million [3]") is True


def test_non_numeric_reference_returns_none() -> None:
    assert matches("Yes, it paid dividends.", "Yes [1].") is None


def test_years_are_not_figures() -> None:
    assert matches("$5 million", "In 2022 revenue grew [1].") is False


def test_prose_reference_with_incidental_numbers_returns_none() -> None:
    ref = "The Consumer Health segment will be treated as a discontinued operation from 30 June."
    assert matches(ref, "It becomes a discontinued operation [1].") is None


def test_unit_stated_in_the_question_applies_to_a_bare_reference() -> None:
    q = "What is the FY2018 capital expenditure amount (in USD millions) for 3M?"
    assert matches("$1577.00", "It was $1,577 million [4].", q) is True
    assert matches("$1577.00", "It was $1,577 [4].", q) is True  # the unit may stay implicit
    assert matches("$1577.00", "It was $1,577 billion [4].", q) is False


def test_padding_zeros_are_not_precision() -> None:
    q = "How much (in USD billions) was paid in dividends?"
    assert matches("$0.40", "It paid $389 million [3].", q) is True
    assert matches("$8.70", "It was $8,738 million [1].", q) is True
    assert matches("$8.70", "It was $8,790 million [1].", q) is False


def test_answer_rounded_to_three_digits_matches_a_longer_reference() -> None:
    assert matches("$32,502 million", "The notional was $32.5 billion [3].") is True
    assert matches("$32,502 million", "The notional was $33 billion [3].") is False


def test_found_in_source_allows_table_units_and_signs() -> None:
    table = "(in millions) | Revenue | 1,577 | (203.1) | 12.6%"
    assert found_in(
        "Revenue was $1,577 million, a loss of $203.1 million, 12.6% up [1].", table
    ) == (
        3,
        3,
    )
    assert found_in("Revenue was $1.58 billion.", table) == (1, 1)


def test_found_in_source_counts_what_is_missing() -> None:
    assert found_in("It rose from 10.0% to 12.6% in 2022 [1].", "12.6% | 2022") == (1, 2)
    assert found_in("Revenue was 12.6 million.", "12.6%") == (0, 1)
    assert found_in("No figures here [1].", "12.6%") == (0, 0)


def test_padded_tables_do_not_stall_the_parser() -> None:
    row = "| Revenue" + " " * 1500 + "| 1,577" + " " * 1500 + "|\n"
    start = time.perf_counter()
    assert found_in("Revenue was $1,577.", row * 3) == (1, 1)
    assert time.perf_counter() - start < 1


def test_period_and_form_names_are_not_figures_to_find() -> None:
    assert found_in("In Q2 of FY22 the 10-K and 10K show 12.6%.", "12.6%") == (1, 1)
