from src.labels import AAMI_CLASSES, AAMI_MAP, map_symbol


def test_all_five_classes_are_covered():
    assert set(AAMI_MAP.values()) == set(AAMI_CLASSES)


def test_known_mappings():
    assert map_symbol("N") == "N"
    assert map_symbol("L") == "N"
    assert map_symbol("A") == "S"
    assert map_symbol("V") == "V"
    assert map_symbol("E") == "V"
    assert map_symbol("F") == "F"
    assert map_symbol("/") == "Q"


def test_non_beat_symbols_are_excluded():
    for symbol in ["+", "~", "|", "x", "[", "]", '"', "!"]:
        assert map_symbol(symbol) is None
