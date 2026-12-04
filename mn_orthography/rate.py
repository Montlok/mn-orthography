"""Reference-aligned look-alike misuse rate (同字异码率) of page OCR output.

Words of the output are aligned to the reference with difflib, then letters inside replaced words by minimum
edit distance; an o/u or ö/ü occurrence is misused when the reference letter is aligned to the other letter
of its pair.  Rates are per 100 Mongolian letters of the reference.
"""

import argparse
import collections
import difflib
import json
import unicodedata

from .classes import O, OE, U, UE

PAIR = {O: U, U: O, OE: UE, UE: OE}
KIND = {O: "ou", U: "ou", OE: "oeue", UE: "oeue"}
DROP = dict.fromkeys(map(ord, "\u180b\u180c\u180d\u180f\u200c\u200d"))  # FVS1-4, ZWNJ, ZWJ
SPACE = dict.fromkeys(map(ord, "\u180e\u202f\u00a0"), " ")  # MVS, NNBSP, NBSP
FORMAT = {"\u180b", "\u180c", "\u180d", "\u180e", "\u180f"}


def is_letter(ch):
    return "\u1820" <= ch <= "\u18aa" and ch not in FORMAT


def words(text):
    """NFC words without variation selectors and joiners, split at whitespace, MVS, NNBSP and NBSP."""
    return unicodedata.normalize("NFC", text).translate(DROP).translate(SPACE).split()


def char_pairs(ref, hyp):
    """Aligned (ref, hyp) letter pairs of a minimum edit-distance alignment."""
    n, m = len(ref), len(hyp)
    dist = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dist[i][0] = i
    for j in range(m + 1):
        dist[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            dist[i][j] = min(dist[i - 1][j] + 1, dist[i][j - 1] + 1,
                             dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    i, j, pairs = n, m, []
    while i and j:
        if dist[i][j] == dist[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            pairs.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif dist[i][j] == dist[i - 1][j] + 1:
            i -= 1
        else:
            j -= 1
    return pairs


def score_page(ref_text, hyp_text, counts):
    """Add the page's reference letters, o/u and ö/ü occurrences and misuses to the Counter ``counts``."""
    ref, hyp = words(ref_text), words(hyp_text)
    for word in ref:
        for ch in word:
            counts["letters"] += is_letter(ch)
            if ch in KIND:
                counts[f"occ_{KIND[ch]}"] += 1
    matcher = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        if op != "replace":
            continue
        if i2 - i1 == j2 - j1:
            spans = list(zip(ref[i1:i2], hyp[j1:j2]))
        else:
            spans = [(" ".join(ref[i1:i2]), " ".join(hyp[j1:j2]))]
        for r, h in spans:
            if max(len(r), len(h)) > 400:
                counts["skipped_spans"] += 1
                continue
            for a, b in char_pairs(r, h):
                if a in PAIR and b == PAIR[a]:
                    counts[f"mis_{KIND[a]}"] += 1
                    counts[f"{a}>{b}"] += 1


def ocr_rates(counts):
    """Rates per 100 reference letters and per occurrence; ``direction`` keys are ``reference>output``."""
    letters = counts["letters"]
    per_letter = max(1, letters)
    out = {"letters": letters}
    for kind in ("ou", "oeue"):
        out[f"{kind}_per_100_letters"] = round(100 * counts[f"mis_{kind}"] / per_letter, 4)
        out[f"{kind}_per_occurrence"] = round(counts[f"mis_{kind}"] / max(1, counts[f"occ_{kind}"]), 4)
        out[f"{kind}_misused"] = counts[f"mis_{kind}"]
        out[f"{kind}_occurrences"] = counts[f"occ_{kind}"]
    out["rate_per_100_letters"] = round(100 * (counts["mis_ou"] + counts["mis_oeue"]) / per_letter, 4)
    out["direction"] = {k: v for k, v in counts.items() if ">" in k}
    if counts["skipped_spans"]:
        out["skipped_spans"] = counts["skipped_spans"]
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="Look-alike misuse rate of OCR output against references.")
    sub = ap.add_subparsers(dest="mode", required=True)
    ocr = sub.add_parser("ocr", help="page OCR output against references")
    ocr.add_argument("--pages", required=True, help="reference JSONL with id and text")
    ocr.add_argument("--pred", required=True, nargs="+", help="name=path of JSONL with id and hypothesis")
    args = ap.parse_args(argv)
    with open(args.pages, encoding="utf-8") as reader:
        refs = {row["id"]: row["text"] for row in map(json.loads, reader) if row.get("text")}
    for spec in args.pred:
        name, path = spec.split("=", 1)
        counts, pages = collections.Counter(), 0
        with open(path, encoding="utf-8") as reader:
            for row in map(json.loads, reader):
                if row["id"] in refs:
                    score_page(refs[row["id"]], row["hypothesis"], counts)
                    pages += 1
        print(json.dumps({"name": name, "pages": pages, **ocr_rates(counts)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
