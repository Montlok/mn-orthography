#!/usr/bin/env python3
"""用 Beta-Binomial 后验上界从多分片语料归纳传统蒙古文高置信纯不及物动词词根表。

用法:
  python3 scripts/grammar_valency.py \
    --shards ~/Downloads/mn_traditional.active-00000-of-00021.jsonl \
             /tmp/mncorpus/data/mn_traditional.active-00005-of-00021.jsonl \
             /tmp/mncorpus/data/mn_traditional.active-00011-of-00021.jsonl \
             /tmp/mncorpus/data/mn_traditional.active-00017-of-00021.jsonl \
    --out data/morph/valency.tsv
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import os
import re
import subprocess
import sys

NNBSP = "\u202f"
MVS = "\u180e"
FVS = set("\u180b\u180c\u180d\u180f\u200c\u200d")
SPLIT_PUNCT = re.compile(r"[᠃᠂᠄᠁!?;；，。！？\n\r]+")
EDGE_PUNCT = "«»《》〈〉「」『』()（）[]【】\"'“”‘’—…·:：,，.。᠂᠃᠄᠁"

ACC_DETACHED = {"ᠶᠢ", "ᠢ", "ᠭᠢ", "ᠶᠢᠭᠢ", "ᠶ᠋ᠢ"}
DAT_DETACHED = {"ᠳᠤ", "ᠳᠦ", "ᠲᠤ", "ᠲᠦ", "ᠳᠤᠷ", "ᠳᠦᠷ", "ᠲᠤᠷ", "ᠲᠦᠷ", "ᠳᠠᠭᠠᠨ", "ᠳᠡᠭᠡᠨ", "ᠲᠠᠭᠠᠨ", "ᠲᠡᠬᠡᠨ", "ᠲᠡᠭᠡᠨ"}
ABL_DETACHED = {"ᠠᠴᠠ", "ᠡᠴᠡ", "ᠠᠴᠠᠭᠠᠨ", "ᠡᠴᠡᠭᠡᠨ"}
REFL_DETACHED = {"ᠪᠠᠨ", "ᠪᠡᠨ", "ᠢᠶᠠᠨ", "ᠢᠶᠡᠨ", "ᠶᠤᠭᠠᠨ", "ᠶᠦᠭᠡᠨ"}

CAUS_IDS = {"caus_ga", "caus_qa", "caus_gul", "caus_lga", "caus_aga", "caus_l"}
PASS_IDS = {"pass_gda", "pass_da", "pass_ta"}
VERB_HEAD_CATS = {"verb_finite_tense", "verb_mood", "converb", "participle"}


def clean_letters(s: str) -> str:
    return "".join(c for c in s if 0x1820 <= ord(c) <= 0x1878)


def norm_iy_ou(w: str) -> str:
    """将词尾双元音 -ay/-ey/-oy/-uy 归一为标准 -ai/-ei/-oi/-ui，便于匹配 morph 词缀表。"""
    if len(w) >= 2 and w[-1] == "ᠶ" and w[-2] in "ᠠᠡᠢᠣᠤᠥᠦ":
        return w[:-1] + "ᠢ"
    return w


def split_token(tok: str) -> list[str]:
    tok = tok.strip(EDGE_PUNCT)
    if not tok:
        return []
    tok = "".join(c for c in tok if c not in FVS)
    raw_parts = [p for p in re.split(r"[\u202f\u180e]", tok) if p]
    if not raw_parts:
        return []
    out = [raw_parts[0]]
    for p in raw_parts[1:]:
        # 词尾分写元音 -a/-e 并回词干，其余作为附加成分
        if p in ("ᠠ", "ᠡ") and len(out) == 1:
            out[0] = out[0] + p
        else:
            out.append(p)
    return out


def beta_Regularized_inc(a: float, b: float, x: float) -> float:
    """计算正则化不完全 Beta 函数 I_x(a, b)，用于求解 Beta 后验分位数。"""
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    lbeta = math.lgamma(a) + math.lgamma(b) - math.lgamma(a + b)
    front = math.exp(a * math.log(x) + b * math.log(1.0 - x) - lbeta)
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def _betacf(a: float, b: float, x: float) -> float:
    max_it = 200
    eps = 3e-12
    fpmin = 1e-30
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_it + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delt = d * c
        h *= delt
        if abs(delt - 1.0) < eps:
            break
    return h


def beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(52):
        mid = 0.5 * (lo + hi)
        if beta_Regularized_inc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def load_verb_stems(stems_gz: str) -> set[str]:
    verbs: set[str] = set()
    with gzip.open(stems_gz, "rt", encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) >= 3 and parts[1] == "V" and int(parts[2]) >= 5:
                verbs.add(parts[0])
    return verbs


def analyze_verb_types(bin_path: str, types: list[str], verb_stems: set[str]) -> dict[str, tuple[str, str, bool, bool]]:
    """返回 word -> (stem, final_cat, has_caus, has_pass)；若存名词/非动词歧义则跳过。"""
    result: dict[str, tuple[str, str, bool, bool]] = {}
    for i in range(0, len(types), 600):
        batch = types[i : i + 600]
        proc = subprocess.run(
            [bin_path, "morph", "--json", *batch],
            capture_output=True,
            text=True,
            check=True,
        )
        items = json.loads(proc.stdout)
        for word, info in zip(batch, items):
            if not info.get("accepted"):
                continue
            analyses = [a for a in info.get("analyses", []) if a.get("stem_known") and not any(s.get("glued") for s in a.get("chain", []))]
            if not analyses:
                continue
            top = analyses[0]
            chain = top["chain"]
            if not chain:
                continue
            last_cat = chain[-1]["category"]
            if last_cat not in VERB_HEAD_CATS:
                continue
            # 若存在得分接近的静词词干或零词缀读法，说明词形有词类歧义，不用于统计配价
            top_score = top["score"]
            ambig = False
            for alt in analyses[1:]:
                if top_score - alt["score"] <= 2.0:
                    alt_chain = alt["chain"]
                    if not alt_chain or alt_chain[-1]["category"] not in VERB_HEAD_CATS:
                        ambig = True
                        break
            if ambig:
                continue
            stem = top["stem"]
            if stem not in verb_stems:
                continue
            # 若存在动词转静词再转回的派生，跳过，只统计基础动词根 + 态/体/屈折
            if any(s["category"].startswith("deriv_") for s in chain):
                continue
            ids = {s["id"] for s in chain}
            has_caus = bool(ids & CAUS_IDS)
            has_pass = bool(ids & PASS_IDS)
            result[word] = (stem, last_cat, has_caus, has_pass)
    return result


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shards", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default="target/release/mn-orthography")
    ap.add_argument("--stems", default="data/morph/stems.tsv.gz")
    ap.add_argument("--max-docs-per-shard", type=int, default=25000)
    args = ap.parse_args()

    verb_stems = load_verb_stems(args.stems)
    print(f"loaded {len(verb_stems)} candidate verb stems", file=sys.stderr)

    # 第一遍：收集各分片中句块词频较高的实词词形，批量交由 morph 解析
    word_freq: collections.Counter[str] = collections.Counter()
    for sp in args.shards:
        with open(sp, encoding="utf-8") as f:
            for di, line in enumerate(f):
                if di >= args.max_docs_per_shard:
                    break
                text = json.loads(line).get("text", "")
                for tok in text.split():
                    parts = split_token(tok)
                    if len(parts) == 1:
                        w = norm_iy_ou(clean_letters(parts[0]))
                        if len(w) >= 3:
                            word_freq[w] += 1

    cand_words = [w for w, c in word_freq.items() if c >= 8]
    print(f"analyzing {len(cand_words)} frequent surface forms via morph...", file=sys.stderr)
    verb_map = analyze_verb_types(args.bin, cand_words, verb_stems)
    print(f"identified {len(verb_map)} unambiguous inflected verb forms", file=sys.stderr)

    # 第二遍：按小句块（标点或副动词切分）统计基础态（无使动、无被动）动词左侧直接论元格分布
    total_occ: collections.Counter[str] = collections.Counter()
    acc_occ: collections.Counter[str] = collections.Counter()
    dat_occ: collections.Counter[str] = collections.Counter()
    abl_occ: collections.Counter[str] = collections.Counter()
    caus_occ: collections.Counter[str] = collections.Counter()
    caus_acc_occ: collections.Counter[str] = collections.Counter()
    shard_sets: dict[str, set[int]] = collections.defaultdict(set)

    for si, sp in enumerate(args.shards):
        with open(sp, encoding="utf-8") as f:
            for di, line in enumerate(f):
                if di >= args.max_docs_per_shard:
                    break
                text = json.loads(line).get("text", "")
                for clause in SPLIT_PUNCT.split(text):
                    raw_toks = clause.split()
                    if not (2 <= len(raw_toks) <= 30):
                        continue
                    # 将独立成词的分写词缀并回前词
                    items: list[list[str]] = []
                    for rt in raw_toks:
                        ps = split_token(rt)
                        if not ps:
                            continue
                        w0 = norm_iy_ou(clean_letters(ps[0]))
                        if len(ps) == 1 and (w0 in ACC_DETACHED or w0 in DAT_DETACHED or w0 in ABL_DETACHED or w0 in REFL_DETACHED) and items:
                            items[-1].append(w0)
                        else:
                            cleaned = [norm_iy_ou(clean_letters(p)) for p in ps if clean_letters(p)]
                            if cleaned:
                                items.append(cleaned)
                    # 在小句块内按副动词/终结词尾切分子块，统计动词正前方紧邻论元的显式格
                    chunk_cases: list[str] = []
                    chunk_len = 0
                    for parts in items:
                        head = parts[0]
                        sufs = parts[1:]
                        if not sufs and head in verb_map:
                            stem, cat, has_caus, has_pass = verb_map[head]
                            if cat in ("verb_finite_tense", "verb_mood", "converb") and chunk_len >= 1:
                                # 仅看紧邻动词左侧直接论元（距离 1）的显式格，避免前序并列结构或主句宾语串入助动词/移动动词
                                win = set(chunk_cases[-1:])
                                if not has_caus and not has_pass:
                                    total_occ[stem] += 1
                                    shard_sets[stem].add(si)
                                    if "acc" in win:
                                        acc_occ[stem] += 1
                                    if "dat" in win:
                                        dat_occ[stem] += 1
                                    if "abl" in win:
                                        abl_occ[stem] += 1
                                elif has_caus and not has_pass:
                                    caus_occ[stem] += 1
                                    if "acc" in win:
                                        caus_acc_occ[stem] += 1
                            chunk_cases.clear()
                            chunk_len = 0
                        else:
                            chunk_len += 1
                            tag = "other"
                            for sf in sufs:
                                if sf in ACC_DETACHED:
                                    tag = "acc"
                                    break
                                if sf in DAT_DETACHED:
                                    tag = "dat"
                                elif sf in ABL_DETACHED:
                                    tag = "abl"
                            chunk_cases.append(tag)

    # 用 Beta(1, 9) 先验计算动词正前方 3 词窗口出现显式宾格率 p 的 99% 后验上界：
    # 及物动词该比例通常为 12%–55%，纯不及物动词接近 0（仅偶见时间/距离状语或长跨距宾语 < 2.5%）
    # 助动词、引用动词与轻动词排除表：这些动词可接在前序及物副动词后形成复合谓语，不单独锁死宾格槽
    AUX_OR_QUOTE = {
        "ᠪᠣᠯ", "ᠪᠤᠯ", "ᠪᠠᠶᠢ", "ᠭᠡ", "ᠬᠡᠮᠡ", "ᠥᠭ", "ᠥᠭᠦ", "ᠠᠪ", "ᠠᠪᠤ",
        "ᠢᠷᠡ", "ᠶᠠᠪᠤ", "ᠣᠴᠢ", "ᠣᠷᠣ", "ᠭᠠᠷ", "ᠰᠠᠭᠤ", "ᠡᠬᠢᠯᠡ", "ᠴᠢᠳᠠ", "ᠮᠡᠳᠡ", "ᠦᠵᠡ",
    }
    rows = []
    for stem, n in total_occ.items():
        if stem in AUX_OR_QUOTE:
            continue
        if stem.endswith(("ᠭᠳᠠ", "ᠭᠳᠡ", "ᠰᠳᠠ", "ᠰᠳᠡ", "ᠯᠳᠤ", "ᠯᠳᠦ", "ᠯᠴᠠ", "ᠯᠴᠡ")):
            continue
        if n < 120 or len(shard_sets[stem]) < min(3, len(args.shards)):
            continue
        k_acc = acc_occ[stem]
        upper99 = beta_ppf(0.99, 1.0 + k_acc, 9.0 + (n - k_acc))
        if upper99 < 0.012:
            dat_rate = dat_occ[stem] / n
            abl_rate = abl_occ[stem] / n
            c_n = caus_occ[stem]
            c_acc = caus_acc_occ[stem]
            kind = "intrans_abl" if abl_rate >= 0.45 else ("intrans_dat" if dat_rate >= 0.50 else "intrans")
            rows.append((stem, kind, n, k_acc, len(shard_sets[stem]), upper99, dat_rate, abl_rate, c_n, c_acc))

    rows.sort(key=lambda r: (-r[2], r[0]))
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        out.write("stem\tvalency\ttotal\tacc\tshards\tacc_upper99\tdat_rate\tabl_rate\tcaus_total\tcaus_acc\n")
        for r in rows:
            out.write(
                f"{r[0]}\t{r[1]}\t{r[2]}\t{r[3]}\t{r[4]}\t{r[5]:.5f}\t{r[6]:.3f}\t{r[7]:.3f}\t{r[8]}\t{r[9]}\n"
            )
    print(f"wrote {len(rows)} high-confidence intransitive verb stems to {args.out}", file=sys.stderr)


if __name__ == "__main__":
    main()
