import unicodedata

import pytest

from cool_qul.buckwalter import from_buckwalter, is_buckwalter, to_buckwalter
from cool_qul.labels import text_to_sounds


@pytest.mark.parametrize("arabic, bw", [
    ("كَتَبَ", "kataba"),
    ("قَالَتْ", "qaAlato"),
    ("فِيهِمْ", "fiyhimo"),
    ("رَبّ", "rab~"),
    ("يَفْعَلُ", "yafoEalu"),
    ("إِنَّ", "<in~a"),
    ("صَبَرَ", "Sabara"),
    ("كَتَبَ أَحْمَدُ", "kataba >aHomadu"),
])
def test_round_trip(arabic, bw):
    assert to_buckwalter(arabic) == bw
    nfc = lambda s: unicodedata.normalize("NFC", s)
    assert nfc(from_buckwalter(bw)) == nfc(arabic)


def test_sounds_from_buckwalter():
    assert text_to_sounds(from_buckwalter("yafoEalu")) == "y a f ʕ a l u".split()


def test_rejects_unknown():
    with pytest.raises(ValueError):
        from_buckwalter("qola!")
    assert not is_buckwalter("qola!")
    assert is_buckwalter("qaAla")
