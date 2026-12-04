"""Latin transliteration of traditional Mongolian code points, so look-alike letters stay distinguishable."""

LATIN = dict(zip(range(0x1820, 0x1843), [
    "a", "e", "i", "o", "u", "ö", "ü", "ē", "n", "ŋ", "b", "p", "q", "g", "m", "l", "s", "š", "t", "d",
    "č", "j", "y", "r", "w", "f", "k", "K", "c", "z", "h", "Z", "L", "Ž", "Č"]))
LATIN.update({0x180E: "-", 0x202F: "_", 0x180B: "¹", 0x180C: "²", 0x180D: "³", 0x180F: "⁴"})


def tr(text):
    """Letters U+1820-U+1842 as Latin, MVS as "-", NNBSP as "_", FVS1-4 as superscript digits; ASCII is kept
    and any other character becomes "·"."""
    return "".join(LATIN.get(ord(ch), ch if ch.isascii() else "·") for ch in text)
