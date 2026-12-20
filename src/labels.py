"""AAMI EC57 five-class heartbeat mapping for MIT-BIH annotation symbols.

Only symbols that appear in AAMI_MAP are treated as heartbeats. All other
WFDB annotation symbols (rhythm changes, signal-quality markers, comments,
etc.) are excluded and reported by the inventory script.
"""

AAMI_CLASSES = ["N", "S", "V", "F", "Q"]

AAMI_MAP = {
    # N: normal and related beats
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    # S: supraventricular ectopic beats
    "A": "S", "a": "S", "J": "S", "S": "S",
    # V: ventricular ectopic beats
    "V": "V", "E": "V",
    # F: fusion beats
    "F": "F",
    # Q: unknown and paced beats
    "/": "Q", "f": "Q", "Q": "Q",
}


def map_symbol(symbol: str):
    """Return the AAMI class for a WFDB beat symbol, or None if excluded."""
    return AAMI_MAP.get(symbol)
