import pytest

from cool_qul.labels import CONSONANTS, JOINT, VOWELS, text_to_labels, text_to_sounds


@pytest.mark.parametrize("text, sounds", [
    ("بَ", "b a"),
    ("هِمْ", "h i m"),
    ("مَا", "m ā"),
    ("بَيْ", "b a y"),
    ("رَبّ", "r a b b"),
    ("إِنَّ", "ʔ i n ñ a"),
    ("قَالَ", "q ā l a"),
    ("قَالَتْ", "q ā l a t"),
    ("فِيهِمْ", "f ī h i m"),
    ("هُمَا", "h u m ā"),
    ("فَعَلَ", "f a ʕ a l a"),
    ("يَفْعَلُ", "y a f ʕ a l u"),
    ("يَعْمَلُ", "y a ʕ m a l u"),
    ("كَتَبَ", "k a t a b a"),
    ("كَتَبَ أَحْمَدُ", "k a t a b a | ʔ a ḥ m a d u"),
])
def test_text_to_sounds(text, sounds):
    assert text_to_sounds(text) == sounds.split()


def test_head_sizes():
    assert (len(CONSONANTS), len(VOWELS), len(JOINT)) == (31, 7, 38)


def test_labels_split_by_head():
    lab = text_to_labels("كَتَبَ")
    assert [CONSONANTS[i] for i in lab["consonant"]] == ["k", "t", "b"]
    assert [VOWELS[i] for i in lab["vowel"]] == ["a", "a", "a"]
    assert [JOINT[i] for i in lab["joint"]] == list("kataba")
