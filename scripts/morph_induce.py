#!/usr/bin/env python3
"""从语料归纳传统蒙古文词缀清单与接续关系。

思路：人工总结的词缀只作种子；真正的清单、接续转移和计数都从语料学出来。
输出"种子外但高频"的候选词缀，供人工复核后收进规则或留给模型。

用法:
  python3 scripts/morph_induce.py --corpus corpus.jsonl --out /tmp/morph --max-docs 50000
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import re
import sys
import unicodedata

LETTER_RANGE = range(0x1820, 0x1879)
NNBSP = "\u202f"
MVS = "\u180e"
FVS = {"\u180b", "\u180c", "\u180d", "\u180f"}
ZW = {"\u200c", "\u200d"}

# 种子：论文位置分类 + 我们已有的 32 条（阳性形式，阴性靠折叠合并）
SEED_SUFFIXES = {
    # 动词词尾形式
    "ᠬᠤ", "ᠭᠰᠠᠨ", "ᠪᠠ", "ᠯᠠ", "ᠨᠠ", "ᠵᠠᠢ", "ᠴᠠᠢ", "ᠳᠠᠭ", "ᠮᠤᠢ", "ᠬᠤᠢ",
    "ᠭᠠᠳ", "ᠵᠤ", "ᠴᠤ", "ᠨ", "ᠪᠠᠯ", "ᠪᠠᠴᠤ", "ᠮᠠᠭᠴᠠ", "ᠲᠠᠯ", "ᠷᠤᠨ", "ᠩᠭᠤᠲᠠ",
    "ᠭᠠᠷᠠᠢ", "ᠰᠤᠭᠠᠢ", "ᠲᠤᠭᠠᠢ", "ᠭᠲᠤᠨ", "ᠶᠠ", "ᠭ", "ᠭᠴᠢ", "ᠭᠠᠴᠢ", "ᠭᠤᠰᠢ",
    # 动词词中形式（态、体）
    "ᠭᠳᠠ", "ᠭᠤᠯ", "ᠯᠭᠠ", "ᠯᠴᠠ", "ᠯᠳᠤ", "ᠴᠠᠭᠠ", "ᠰᠬᠢ", "ᠵᠠᠭᠠ",
    # 名词构词（高产）
    "ᠯᠲᠠ", "ᠪᠤᠷᠢ", "ᠴᠢᠨ", "ᠲᠠᠢ", "ᠲᠤ", "ᠲᠠᠭ", "ᠯᠢᠭ", "ᠯᠠᠩ", "ᠭᠠᠷ", "ᠳᠤᠭᠠᠷ",
}


# 分写词缀（格/领属/复数）封闭集，阳性折叠形式
DETACHED = {
    "ᠤᠨ", "ᠤ", "ᠢᠢᠨ", "ᠢ", "ᠢᠢ", "ᠳᠤ", "ᠲᠤ", "ᠳᠤᠷ", "ᠲᠤᠷ", "ᠠᠴᠠ", "ᠢᠢᠠᠷ", "ᠪᠠᠷ",
    "ᠲᠠᠢ", "ᠲᠠᠢᠭᠠᠨ", "ᠢᠢᠠᠨ", "ᠪᠠᠨ", "ᠳᠠᠭᠠᠨ", "ᠲᠠᠭᠠᠨ", "ᠠᠴᠠᠭᠠᠨ", "ᠨᠢ", "ᠮᠢᠨᠢ",
    "ᠴᠢᠨᠢ", "ᠮᠠᠨᠢ", "ᠲᠠᠨᠢ", "ᠨᠠᠷ", "ᠨᠤᠭᠤᠳ", "ᠤᠳ", "ᠳᠤᠨᠢ", "ᠲᠤᠨᠢ", "ᠴᠤ", "ᠤᠤ", "ᠢᠢᠨᠢ",
}


VOWEL_FINAL = set("ᠠᠡᠢᠣᠤᠥᠦᠧᠶᠸ")
D_LETTERS = set("ᠠᠡᠢᠣᠤᠥᠦᠧᠨᠩᠮᠯᠶᠸ")
T_LETTERS = set("ᠪᠬᠭᠰᠲᠳᠷᠺ")


def suffix_consistent(head: str, sfx: str) -> bool:
    """分写词缀的变体是否与词尾字母、阴阳类相容（已在双语料上验证的选择规则）。"""
    last = head[-1]
    if sfx in ("ᠶᠢᠨ", "ᠶᠢ", "ᠪᠠᠷ", "ᠪᠡᠷ", "ᠪᠠᠨ", "ᠪᠡᠨ"):
        if last not in VOWEL_FINAL:
            return False
    elif sfx in ("ᠤ", "ᠦ"):
        if last != "ᠨ":
            return False
    elif sfx in ("ᠤᠨ", "ᠦᠨ"):
        if last in VOWEL_FINAL or last == "ᠨ":
            return False
    elif sfx in ("ᠢ", "ᠢᠶᠠᠷ", "ᠢᠶᠡᠷ", "ᠢᠶᠠᠨ", "ᠢᠶᠡᠨ"):
        if last in VOWEL_FINAL:
            return False
    elif sfx in ("ᠳᠤ", "ᠳᠦ", "ᠳᠠᠭᠠᠨ", "ᠳᠡᠭᠡᠨ"):
        if last not in D_LETTERS:
            return False
    elif sfx in ("ᠲᠤ", "ᠲᠦ", "ᠲᠠᠭᠠᠨ", "ᠲᠡᠬᠡᠨ", "ᠲᠡᠭᠡᠨ"):
        if last not in T_LETTERS:
            return False
    # 阴阳：词缀含定类元音时须与词身一致
    sg = None
    for ch in sfx:
        if ch in "ᠠᠣᠤ":
            sg = "back"
            break
        if ch in "ᠡᠥᠦ":
            sg = "front"
            break
    hg = None
    for ch in reversed(head):
        if ch in "ᠠᠣᠤ":
            hg = "back"
            break
        if ch in "ᠡᠥᠦᠧ":
            hg = "front"
            break
    if sg and hg and sg != hg:
        return False
    return True


def fold(ch: str) -> str:
    """阴阳性与形近折叠，使 -ᠭᠰᠠᠨ/-ᠭᠰᠡᠨ 归为同一词缀。"""
    return {"ᠡ": "ᠠ", "ᠣ": "ᠤ", "ᠥ": "ᠤ", "ᠦ": "ᠤ", "ᠶ": "ᠢ"}.get(ch, ch)


def strip_controls(w: str) -> str:
    return "".join(c for c in w if c not in FVS and c not in ZW)


def is_letter_word(w: str) -> bool:
    return bool(w) and all(ord(c) in LETTER_RANGE for c in w)


def load_detached_forms(path: str) -> tuple[set[str], set[str]]:
    """从显性词缀表读取全部分写词缀形式（含异体）及其中的小品词形式。

    小品词（ᠤᠤ/ᠴᠤ/ᠳᠠ…）可跟在任何词后，不作为"该词是名词性"的范式证据。"""
    import csv
    forms: set[str] = set()
    particles: set[str] = set()
    if not os.path.exists(path):
        return forms, particles
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            if row.get("position") != "detached":
                continue
            cands = [row.get("masculine", ""), row.get("feminine", "")]
            cands += [a.split("(")[0] for a in row.get("allomorphs", "").split(",")]
            for c in cands:
                c = "".join(ch for ch in c if 0x1820 <= ord(ch) <= 0x1878)
                if c:
                    forms.add(c)
                    if row.get("category") == "particle":
                        particles.add(c)
    return forms, particles


def iter_tokens(path: str, max_docs: int):
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= max_docs:
                break
            try:
                text = json.loads(line).get("text", "")
            except json.JSONDecodeError:
                continue
            for tok in text.split():
                yield tok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-docs", type=int, default=50000)
    ap.add_argument("--min-stem-len", type=int, default=2)
    ap.add_argument("--max-suffix-len", type=int, default=6)
    ap.add_argument("--min-type-count", type=int, default=3)
    ap.add_argument("--rules", default=os.path.join(os.path.dirname(__file__), "..", "data", "morph", "suffixes.tsv"))
    args = ap.parse_args()
    detached_forms, particle_forms = load_detached_forms(args.rules)
    # 三字母以上的小品词（ᠦᠭᠡᠢ、ᠪᠤᠰᠤ、ᠰᠢᠭ…）独立成词，不按分写词缀归并到前一个词
    detached_forms -= {f for f in particle_forms if len(f) >= 3}
    os.makedirs(args.out, exist_ok=True)

    # 1. 词频：主干词 / 分写词缀分别统计；主干末尾 MVS 片段并回主干
    word_freq: collections.Counter[str] = collections.Counter()
    detached_freq: collections.Counter[str] = collections.Counter()
    detached_after: collections.Counter[tuple[str, str]] = collections.Counter()
    nominal_evidence: collections.Counter[str] = collections.Counter()
    head_cells: dict[str, set[str]] = collections.defaultdict(set)
    head_suffix: collections.Counter[tuple[str, str]] = collections.Counter()
    inconsistent: collections.Counter[tuple[str, str]] = collections.Counter()
    prev_head: str | None = None
    for tok in iter_tokens(args.corpus, args.max_docs):
        tok = strip_controls(tok)
        tok = re.sub(r"[^\u1820-\u1878\u202f\u180e]", "", tok)
        if not tok:
            prev_head = None
            continue
        # 旧规范语料用 MVS 作分写符；单个 ᠠ/ᠡ 片段是词尾分写元音，并回词身
        parts = re.split(f"[{NNBSP}{MVS}]", tok)
        head = parts[0]
        rest = []
        for seg in parts[1:]:
            if seg in ("ᠠ", "ᠡ") and not rest:
                head += seg
            elif seg:
                rest.append(seg)
        # 分写符退化成普通空格的语料：整个 token 是分写词缀形式时归到前一个词
        if not rest and head in detached_forms and prev_head is not None:
            detached_freq[head] += 1
            detached_after[(prev_head[-1], head)] += 1
            head_suffix[(prev_head, head)] += 1
            if head not in particle_forms:
                if suffix_consistent(prev_head, head):
                    nominal_evidence[prev_head] += 1
                    head_cells[prev_head].add(head)
                else:
                    inconsistent[(prev_head, head)] += 1
            continue
        prev_head = head if is_letter_word(head) else None
        if is_letter_word(head):
            word_freq[head] += 1
        if rest and is_letter_word(head):
            if is_letter_word(rest[0]):
                head_suffix[(head, rest[0])] += 1
            if rest[0] not in particle_forms:
                if suffix_consistent(head, rest[0]):
                    nominal_evidence[head] += 1
                    head_cells[head].add(rest[0])
                else:
                    inconsistent[(head, rest[0])] += 1
        for sfx in rest:
            if is_letter_word(sfx):
                detached_freq[sfx] += 1
                if is_letter_word(head):
                    detached_after[(head[-1], sfx)] += 1

    types = {w: c for w, c in word_freq.items() if c >= args.min_type_count}
    # 列：词身、词次、后接过的不同分写词缀数、带分写词缀出现的次数
    with open(os.path.join(args.out, "types.tsv"), "w", encoding="utf-8") as f:
        for w, c in sorted(types.items(), key=lambda kv: -kv[1]):
            f.write(f"{w}\t{c}\t{len(head_cells.get(w, ()))}\t{nominal_evidence.get(w, 0)}\n")
    print(f"tokens types={len(word_freq)} kept={len(types)}", file=sys.stderr)
    folded_types: dict[str, int] = collections.Counter()
    for w, c in types.items():
        folded_types["".join(fold(ch) for ch in w)] += c
    vocab = set(folded_types)

    # 2. 签名法归纳词缀：候选词缀 s 的支持度 = 词干 t 使得 t+s 与 t（或 t+s'）都在词表中
    sfx_stems: dict[str, set[str]] = collections.defaultdict(set)
    sfx_tok: collections.Counter[str] = collections.Counter()
    for w, c in folded_types.items():
        for k in range(1, min(args.max_suffix_len, len(w) - args.min_stem_len) + 1):
            stem, sfx = w[:-k], w[-k:]
            if stem in vocab:
                sfx_stems[sfx].add(stem)
                sfx_tok[sfx] += c
    # 去掉被更长词缀完全解释的短词缀（如 ᠠᠨ 被 ᠭᠰᠠᠨ 覆盖的部分）
    rows = []
    seed_fold = {"".join(fold(c) for c in s) for s in SEED_SUFFIXES}
    det_fold = {"".join(fold(c) for c in d) for d in DETACHED}
    for sfx, stems in sfx_stems.items():
        n = len(stems)
        if n < 20:
            continue
        if any(sfx.endswith(d) and (len(sfx) == len(d) or sfx[:-len(d)] in det_fold or sfx[-len(d)-1] == "ᠨ") for d in det_fold):
            # 连写的分写词缀（含隐 n + 格），不计入词内词缀
            continue
        # 该词缀作为更长词缀尾部出现的比例
        longer = sum(len(sfx_stems[o]) for o in sfx_stems if o != sfx and o.endswith(sfx) and len(o) == len(sfx) + 1)
        rows.append((sfx, n, sfx_tok[sfx], longer))
    # 签名一致性：该词缀的词干中，还能接其他多字母候选词缀的比例
    multi = {r[0] for r in rows if len(r[0]) >= 2 and r[1] >= 50}
    stem_sigs: dict[str, set[str]] = collections.defaultdict(set)
    for sfx in multi:
        for st in sfx_stems[sfx]:
            stem_sigs[st].add(sfx)
    coh = {}
    for sfx, n, _, _ in rows:
        others = sum(1 for st in sfx_stems[sfx] if (stem_sigs.get(st, set()) - {sfx}))
        coh[sfx] = others / n
    rows.sort(key=lambda r: -r[1])
    with open(os.path.join(args.out, "suffix_candidates.tsv"), "w", encoding="utf-8") as f:
        f.write("suffix\tn_stems\ttokens\tn_stems_of_len+1\tin_seed\tcoherence\n")
        for sfx, n, tk, longer in rows:
            f.write(f"{sfx}\t{n}\t{tk}\t{longer}\t{int(sfx in seed_fold)}\t{coh[sfx]:.2f}\n")

    # 2b. 词中词缀归纳：stem+m+f 与 stem+f 同现，f 为高支持词尾，m 为候选词中词缀
    final_set = {r[0] for r in rows if r[1] >= 100 and coh[r[0]] >= 0.5 and len(r[0]) >= 2} | seed_fold
    med_stems: dict[str, set[str]] = collections.defaultdict(set)
    for w in vocab:
        for f in final_set:
            if not w.endswith(f) or len(w) - len(f) < args.min_stem_len + 1:
                continue
            body = w[: -len(f)]
            for k in range(1, 5):
                if len(body) - k < args.min_stem_len:
                    break
                stem, m = body[:-k], body[-k:]
                if (m + f) in final_set or (m + f) in sfx_stems and len(sfx_stems[m + f]) >= 50:
                    continue
                if stem in vocab and (stem + f) in vocab:
                    med_stems[m].add(stem)
    with open(os.path.join(args.out, "medial_candidates.tsv"), "w", encoding="utf-8") as f:
        f.write("medial\tn_stems\tin_seed\n")
        for m, st in sorted(med_stems.items(), key=lambda kv: -len(kv[1])):
            if len(st) >= 20:
                f.write(f"{m}\t{len(st)}\t{int(m in seed_fold)}\n")

    # 2c. 位置分类：按词干的动词性/名词性判定词缀类别
    VERB_PROBE = ("ᠬᠤ", "ᠵᠤ", "ᠭᠰᠠᠨ", "ᠨᠠ", "ᠪᠠ", "ᠳᠠᠭ")
    nom_fold: collections.Counter[str] = collections.Counter()
    for w, c in nominal_evidence.items():
        nom_fold["".join(fold(ch) for ch in w)] += c

    def verbal(stem: str) -> bool:
        return sum(folded_types.get(stem + p, 0) for p in VERB_PROBE) > 0

    def nominal(stem: str) -> bool:
        return nom_fold.get(stem, 0) > 0

    VOWELS = set("ᠠᠢᠤ")
    with open(os.path.join(args.out, "suffix_inventory.tsv"), "w", encoding="utf-8") as f:
        f.write("suffix\tposition\tn_stems\tcoherence\tverbal_stem_frac\tnominal_stem_frac\tresult_verbal_frac\tconnect_variant\tin_seed\n")
        final_names = {r[0] for r in rows}
        med_only = {m: st for m, st in med_stems.items() if len(st) >= 20 and m not in final_names}
        items = [(sfx, sfx_stems[sfx], "final") for sfx, n, _, _ in rows if n >= 50 and coh[sfx] >= 0.5]
        items += [(m, st, "medial") for m, st in med_only.items()]
        for sfx, stems, pos in items:
            n = len(stems)
            vf = sum(1 for st in stems if verbal(st)) / n
            nf = sum(1 for st in stems if nominal(st)) / n
            # 加缀后的结果是否仍为动词干（词中词缀/态体的特征）
            rv = sum(1 for st in stems if verbal(st + sfx)) / n
            connect = ""
            if sfx[0] not in VOWELS:
                for v in VOWELS:
                    if v + sfx in sfx_stems and len(sfx_stems[v + sfx]) >= 20:
                        connect = v + sfx
            f.write(f"{sfx}\t{pos}\t{n}\t{coh.get(sfx, 0):.2f}\t{vf:.2f}\t{nf:.2f}\t{rv:.2f}\t{connect}\t{int(sfx in seed_fold)}\n")

    # 3. 用高支持词缀贪心剥离，得到词缀链与接续计数
    strong = {r[0] for r in rows if r[1] >= 100 and coh[r[0]] >= 0.5 and (len(r[0]) >= 2 or r[0] in seed_fold)}
    strong |= seed_fold
    chain_bigram: collections.Counter[tuple[str, str]] = collections.Counter()
    chain_first: collections.Counter[str] = collections.Counter()
    stem_set: collections.Counter[str] = collections.Counter()

    def peel(w: str, depth: int = 0) -> list[str]:
        if depth >= 4:
            return []
        best = None
        for k in range(min(args.max_suffix_len, len(w) - args.min_stem_len), 0, -1):
            sfx = w[-k:]
            if sfx in strong and (w[:-k] in vocab or depth > 0):
                best = sfx
                break
        if best is None:
            return []
        return peel(w[: -len(best)], depth + 1) + [best]

    with open(os.path.join(args.out, "segmentations.tsv"), "w", encoding="utf-8") as f:
        for w, c in folded_types.items():
            chain = peel(w)
            stem = w[: len(w) - sum(map(len, chain))] if chain else w
            stem_set[stem] += c
            f.write(f"{w}\t{stem}\t{'+'.join(chain)}\t{c}\n")
            if chain:
                chain_first[chain[0]] += c
            for a, b in zip(chain, chain[1:]):
                chain_bigram[(a, b)] += c
    with open(os.path.join(args.out, "continuations.tsv"), "w", encoding="utf-8") as f:
        f.write("prev\tnext\ttokens\n")
        for (a, b), c in chain_bigram.most_common():
            f.write(f"{a}\t{b}\t{c}\n")
    with open(os.path.join(args.out, "detached.tsv"), "w", encoding="utf-8") as f:
        f.write("suffix\ttokens\n")
        for s, c in detached_freq.most_common():
            f.write(f"{s}\t{c}\n")
    with open(os.path.join(args.out, "detached_after_letter.tsv"), "w", encoding="utf-8") as f:
        f.write("prev_letter\tsuffix\ttokens\n")
        for (l, s), c in detached_after.most_common():
            f.write(f"{l}\t{s}\t{c}\n")
    # 词身与分写词缀变体不相容的组合：词身或词缀至少有一方拼错，是拼写检查的直接信号
    with open(os.path.join(args.out, "inconsistent.tsv"), "w", encoding="utf-8") as f:
        f.write("head\tsuffix\ttokens\n")
        for (h, sfx), c in inconsistent.most_common():
            if c >= 2:
                f.write(f"{h}\t{sfx}\t{c}\n")
    with open(os.path.join(args.out, "head_suffix.tsv"), "w", encoding="utf-8") as f:
        f.write("head\tsuffix\ttokens\n")
        for (h, sfx), c in head_suffix.most_common():
            if c >= 2:
                f.write(f"{h}\t{sfx}\t{c}\n")
    with open(os.path.join(args.out, "stems.tsv"), "w", encoding="utf-8") as f:
        for s, c in stem_set.most_common():
            f.write(f"{s}\t{c}\n")

    n_seed_hit = sum(1 for r in rows if r[0] in seed_fold)
    print(f"candidate suffixes={len(rows)} seed-covered={n_seed_hit}/{len(seed_fold)} "
          f"strong={len(strong)} stems={len(stem_set)} continuations={len(chain_bigram)}", file=sys.stderr)


if __name__ == "__main__":
    main()
