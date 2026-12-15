from decimal import Decimal

from hybrid_rag.numeric import figures, matches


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
