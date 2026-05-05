from decimal import Decimal

from utils import answers_match, normalize_numeric_answer, parse_final_answer


def test_parse_prefers_hash_answer() -> None:
    output = "We compute 6 * 2 = 12.\n#### 12"

    assert parse_final_answer(output) == "12"


def test_parse_recovers_answer_when_repeated_hash_tail_is_truncated() -> None:
    output = (
        "120 raspberries + 67 raspberries = <<120+67=187>>187 raspberries\n"
        "#### 187\n"
        "#### 187\n"
        "#### 18"
    )

    assert parse_final_answer(output) == "187"


def test_parse_recovers_answer_when_final_hash_is_a_prefix_of_previous_number() -> None:
    output = (
        "His car payment is $500 and he made $750 so he has "
        "750-500 = $<<750-500=250>>250\n"
        "#### 25"
    )

    assert parse_final_answer(output) == "250"


def test_parse_handles_commas_currency_and_decimals() -> None:
    output = "The final cost is $1,200.00.\n#### $1,200.00"

    assert parse_final_answer(output) == "1200.00"
    assert normalize_numeric_answer("$1,200.00") == Decimal("1200.00")


def test_parse_falls_back_to_last_number() -> None:
    output = "First try gives 8, but correcting the arithmetic gives 15."

    assert parse_final_answer(output) == "15"


def test_parse_returns_none_when_no_number_exists() -> None:
    assert parse_final_answer("I cannot determine the answer.") is None


def test_numeric_answer_matching_allows_decimal_equivalence() -> None:
    assert answers_match("12.0", "12")
    assert answers_match("$1,200", "1200")
    assert not answers_match("11.9", "12")
