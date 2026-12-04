from helpers import mn

from mn_orthography.translit import LATIN, tr


def test_look_alike_vowels_get_distinct_latin_letters():
    assert tr("\u1823\u1824\u1825\u1826") == "ouöü"
    assert tr(mn("qoni")) == "qoni" and tr(mn("quni")) == "quni"
    assert tr(mn("üge öge")) == "üge öge"


def test_separators_variation_selectors_and_other_characters():
    assert tr(mn("qol-a mori_du")) == "qol-a mori_du"
    assert tr("\u180b\u180c\u180d\u180f") == "¹²³⁴"
    assert tr("ab 1«同") == "ab 1··"


def test_every_letter_maps_to_a_distinct_string():
    latin = [LATIN[cp] for cp in range(0x1820, 0x1843)]
    assert len(set(latin)) == len(latin) == 35
