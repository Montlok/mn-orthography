"""Look-alike spelling classes of traditional Mongolian units and their standard spellings.

o (U+1823) / u (U+1824) and ö (U+1825) / ü (U+1826) render alike, so spellings that differ only by these
letters form one class.  Units are the pieces of the text between whitespace, MVS (U+180E), NNBSP (U+202F)
and NBSP (a stem and each attached particle separately), with edge characters outside U+1820-U+18AA
stripped.  A class is decidable when it has at least ``min_count`` occurrences and its most frequent
spelling holds at least ``share`` of them; that spelling is the class's standard.
"""

import argparse
import collections
import json
import re

O, U, OE, UE = "\u1823", "\u1824", "\u1825", "\u1826"
FOLD = str.maketrans({U: O, UE: OE})
EDGE = re.compile(r"^[^\u1820-\u18aa]+|[^\u1820-\u18aa]+$")
GROUP = {O, U, OE, UE}
SEPARATORS = re.compile(r"([\s\u180e\u202f\u00a0]+)")


def core(token):
    """The token without leading and trailing characters outside U+1820-U+18AA."""
    return EDGE.sub("", token)


def units(text):
    """Non-empty pieces of the text between separators."""
    return [part for part in SEPARATORS.split(text)[::2] if part]


def build(paths, min_count, share):
    """Return ``standard`` {folded spelling: standard spelling} and ``classes`` {folded spelling: Counter}.

    Counts the cores of units that contain o, u, ö or ü in the ``text`` field of each JSONL file.
    """
    counts = collections.Counter()
    for path in paths:
        with open(path, encoding="utf-8") as reader:
            for line in reader:
                for token in units(json.loads(line)["text"]):
                    word = core(token)
                    if word and GROUP & set(word):
                        counts[word] += 1
    classes = collections.defaultdict(collections.Counter)
    for word, n in counts.items():
        classes[word.translate(FOLD)][word] = n
    standard = {}
    for key, spellings in classes.items():
        top, n = spellings.most_common(1)[0]
        total = sum(spellings.values())
        if total >= min_count and n / total >= share:
            standard[key] = top
    return standard, classes


def main(argv=None):
    ap = argparse.ArgumentParser(description="Build the standard-spelling table from JSONL text.")
    ap.add_argument("--text", nargs="+", required=True, help="JSONL files with a text field")
    ap.add_argument("--out", required=True, help="output JSON table")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--share", type=float, default=0.95)
    args = ap.parse_args(argv)
    standard, classes = build(args.text, args.min_count, args.share)
    multi = sum(1 for spellings in classes.values() if len(spellings) > 1)
    tokens = sum(sum(s.values()) for s in classes.values())
    decided = sum(sum(classes[k].values()) for k in standard)
    with open(args.out, "w", encoding="utf-8") as writer:
        json.dump({"min_count": args.min_count, "share": args.share, "standard": standard}, writer,
                  ensure_ascii=False)
    print(json.dumps({"classes": len(classes), "classes_with_several_spellings": multi,
                      "decidable_classes": len(standard), "word_tokens": tokens,
                      "word_tokens_in_decidable_classes": round(decided / max(1, tokens), 4)}))


if __name__ == "__main__":
    main()
