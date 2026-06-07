from pbias.parsing import normalize_answer


def test_normalize_equal_answer():
    assert normalize_answer("They are the same length.") == "same"


def test_normalize_grouping_answer():
    assert normalize_answer("The objects group by similarity.") == "grouped_by_similarity"


def test_normalize_numeric_answer():
    assert normalize_answer("11") == "11"
