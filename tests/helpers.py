"""Test strings in traditional Mongolian, written in Latin and mapped through explicit code points."""

import json

CODE = {
    "a": "\u1820", "e": "\u1821", "i": "\u1822", "o": "\u1823", "u": "\u1824", "ö": "\u1825", "ü": "\u1826",
    "n": "\u1828", "b": "\u182a", "q": "\u182c", "g": "\u182d", "m": "\u182e", "l": "\u182f", "s": "\u1830",
    "t": "\u1832", "d": "\u1833", "y": "\u1836", "r": "\u1837",
    "-": "\u180e",  # MVS
    "_": "\u202f",  # NNBSP
}
O, U, OE, UE = CODE["o"], CODE["u"], CODE["ö"], CODE["ü"]


def mn(latin):
    """Map Latin letters, "-" and "_" through CODE (unknown letters raise KeyError); keep other characters."""
    return "".join(CODE[ch] if ch.isalpha() or ch in CODE else ch for ch in latin)


def write_jsonl(path, rows):
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
