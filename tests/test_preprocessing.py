from src.preprocessing import parse_categories


def test_parse_categories_string():
    assert parse_categories(
        "Restaurants, Italian, Pizza"
    ) == ["Restaurants", "Italian", "Pizza"]


def test_parse_categories_missing():
    assert parse_categories(None) == []


def test_parse_categories_list():
    assert parse_categories(
        ["Restaurants", "Pizza"]
    ) == ["Restaurants", "Pizza"]


def test_parse_categories_whitespace():
    assert parse_categories(
        " Restaurants, Pizza, "
    ) == ["Restaurants", "Pizza"]


def test_parse_categories_empty():
    assert parse_categories("") == []
