#!/usr/bin/env python3
"""词干级和谐类：从分写词缀的阴阳形式反推每个词身的实际和谐类，并在两份语料上验证。

产出三份表：
  harmony_class.tsv     表面元音推不出、或与表面元音相反的稳定词干（中性词干的类别、真例外）
  misspelled_stems.tsv  表面类与观测类相反，且字形混淆变体（ᠠ/ᠡ、ᠤ/ᠦ、ᠣ/ᠥ、ᠬ/ᠭ、词尾 ᠨ→ᠠ）
                        在词表里更常见且类别吻合的词干——即带语料证据的纠错对

用法:
  python3 scripts/morph_harmony_class.py --discover /tmp/morph/A --validate /tmp/morph/B --types /tmp/morph/AB_types.tsv --out data/morph
"""
from __future__ import annotations

import argparse
import collections
import itertools
import os

PAIRS = {
    "ᠤᠨ": "back", "ᠦᠨ": "front", "ᠤ": "back", "ᠦ": "front", "ᠳᠤ": "back", "ᠳᠦ": "front",
    "ᠲᠤ": "back", "ᠲᠦ": "front", "ᠠᠴᠠ": "back", "ᠡᠴᠡ": "front", "ᠪᠠᠷ": "back", "ᠪᠡᠷ": "front",
    "ᠢᠶᠠᠷ": "back", "ᠢᠶᠡᠷ": "front", "ᠪᠠᠨ": "back", "ᠪᠡᠨ": "front", "ᠢᠶᠠᠨ": "back", "ᠢᠶᠡᠨ": "front",
    "ᠲᠠᠢ": "back", "ᠲᠡᠢ": "front", "ᠳᠠᠭᠠᠨ": "back", "ᠳᠡᠭᠡᠨ": "front", "ᠲᠠᠭᠠᠨ": "back", "ᠲᠡᠬᠡᠨ": "front",
    "ᠨᠠᠷ": "back", "ᠨᠡᠷ": "front", "ᠤᠳ": "back", "ᠦᠳ": "front",
}
SWAP = {"ᠤ": "ᠦ", "ᠦ": "ᠤ", "ᠣ": "ᠥ", "ᠥ": "ᠣ", "ᠬ": "ᠭ", "ᠭ": "ᠬ", "ᠠ": "ᠡ", "ᠡ": "ᠠ"}


def surface(h: str) -> str:
    for ch in reversed(h):
        if ch in "ᠠᠣᠤ":
            return "back"
        if ch in "ᠡᠥᠦᠧ":
            return "front"
    return "neutral"


def observed(d: str):
    out = collections.defaultdict(collections.Counter)
    with open(os.path.join(d, "head_suffix.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            h, s, c = line.rstrip("\n").split("\t")
            if s in PAIRS:
                out[h][PAIRS[s]] += int(c)
    return out


def variants(w: str) -> set[str]:
    out = set()
    if w[-1] in "ᠠᠡ":
        out.add(w[:-1] + "ᠨ")
    idx = [i for i, ch in enumerate(w) if ch in SWAP]
    for k in (1, 2, 3):
        for comb in itertools.combinations(idx, k):
            v = list(w)
            for i in comb:
                v[i] = SWAP[v[i]]
            out.add("".join(v))
            if v[-1] in "ᠠᠡ":
                out.add("".join(v[:-1]) + "ᠨ")
    out.discard(w)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--discover", required=True)
    ap.add_argument("--validate", required=True)
    ap.add_argument("--types", required=True, help="合并词形频表（词形\\t词次…）")
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-n", type=int, default=50)
    ap.add_argument("--min-rate", type=float, default=0.9)
    args = ap.parse_args()

    A, B = observed(args.discover), observed(args.validate)
    types = {}
    with open(args.types, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            types[p[0]] = int(p[1])

    stable = []
    for h in set(A) & set(B):
        a, b = A[h], B[h]
        na, nb = sum(a.values()), sum(b.values())
        if na < args.min_n or nb < args.min_n:
            continue
        fa, fb = a["front"] / na, b["front"] / nb
        oa = "front" if fa >= 0.5 else "back"
        ob = "front" if fb >= 0.5 else "back"
        if oa == ob and max(fa, 1 - fa) >= args.min_rate and max(fb, 1 - fb) >= args.min_rate:
            stable.append((h, surface(h), oa, na, fa, nb, fb))

    exceptions, misspelled = [], []
    for row in stable:
        h, sc, oc = row[0], row[1], row[2]
        if sc == "neutral":
            exceptions.append(row)
            continue
        if sc == oc:
            continue
        best = None
        for v in variants(h):
            if v in types and surface(v) == oc and types[v] > types.get(h, 0):
                if best is None or types[v] > types[best]:
                    best = v
        if best:
            misspelled.append((h, best, types.get(h, 0), types[best], oc))
        else:
            exceptions.append(row)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "harmony_class.tsv"), "w", encoding="utf-8") as f:
        f.write("stem\tsurface_class\tobserved_class\tA_n\tA_front_rate\tB_n\tB_front_rate\n")
        for h, sc, oc, na, fa, nb, fb in sorted(exceptions, key=lambda r: -r[3]):
            f.write(f"{h}\t{sc}\t{oc}\t{na}\t{fa:.2f}\t{nb}\t{fb:.2f}\n")
    with open(os.path.join(args.out, "misspelled_stems.tsv"), "w", encoding="utf-8") as f:
        f.write("wrong\tright\twrong_count\tright_count\tsuffix_class\n")
        for h, b, ch, cb, oc in sorted(misspelled, key=lambda r: -r[2]):
            f.write(f"{h}\t{b}\t{ch}\t{cb}\t{oc}\n")
    n_neu = sum(1 for r in exceptions if r[1] == "neutral")
    print(f"stable={len(stable)} neutral_classified={n_neu} true_exceptions={len(exceptions) - n_neu} misspelled={len(misspelled)}")


if __name__ == "__main__":
    main()
