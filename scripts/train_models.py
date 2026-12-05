#!/usr/bin/env python3
"""Offline LightGBM training and MNOR v1 binary model exporter for mn-orthography.

Builds a compact gzipped binary model (`data/orthography.bin.gz`) combining:
1. Front-coded Traditional Mongolian vocabulary with formal and contextual frequencies.
2. Standard spelling lookup entries for o/u and ö/ü equivalence classes.
3. Cyrillic-verified dictionary headwords and citation verb roots (`-qu/-kü`).
4. Empirically validated MVS/NNBSP vowel-harmony suffix pairs.
5. Contextual stem bigrams, preceding suffix transitions, and clause-boundary punctuation counts.
6. Two LightGBM binary tree ensembles:
   - `lgbm_oov`: 28-feature phonotactic and morphological slot classifier.
   - `lgbm_ctx`: 14-feature contextual homograph scorer.

Usage:
    python scripts/train_models.py \
        --corpus formal_and_web.jsonl \
        --dict-review dict_review.json \
        --cyrillic-tsv cyrillic_hudum.tsv \
        --exclude-jsonl dev.jsonl test.jsonl \
        --out data/orthography.bin.gz
"""

from __future__ import annotations

import argparse
import collections
import gzip
import json
import math
import random
import re
import struct
from pathlib import Path

import lightgbm as lgb
import mongol_norm
import numpy as np

MVS = "\u180e"
NNBSP = "\u202f"
VARIATION_SELECTORS = frozenset("\u180b\u180c\u180d\u180f\u200c\u200d")
BACK_VOWELS = frozenset("ᠠᠣᠤ")
FRONT_VOWELS = frozenset("ᠡᠥᠦᠧ")
VOWELS = frozenset("ᠠᠡᠢᠣᠤᠥᠦᠧ")
LOAN_LETTERS = frozenset("ᠧᠸᠹᠺᠻᠼᠽᠾᠿᡀᡁᡂ")
TO_FRONT = str.maketrans("ᠠᠣᠤ", "ᠡᠥᠦ")
FOLD_OU = str.maketrans({"ᠣ": "ᠤ", "ᠥ": "ᠦ", "ᢈ": "ᠬ", "ᢉ": "ᠭ"})
FOLD_ALL = str.maketrans({
    "ᠣ": "ᠤ", "ᠥ": "ᠤ", "ᠦ": "ᠤ", "ᠶ": "ᠢ",
    "ᠲ": "ᠳ", "ᠡ": "ᠠ", "ᠬ": "ᠭ", "ᢈ": "ᠭ", "ᢉ": "ᠭ",
})

LETTERS_RE = re.compile(r"[ᠠ-ᢪ]+")
WORD_RUN_RE = re.compile(r"[ᠠ-ᢪ\u180b-\u180f\u202f\u200c\u200d]+")
VOWEL_Y_RE = re.compile(r"(?<=[ᠠᠡᠣ-ᠧ])ᠶ(?![᠋-᠏]*[ᠠ-ᠧ])")
CONSONANT_I_RE = re.compile(r"(?<=[ᠠ-ᠧ])ᠢ(?=᠎?[ᠠ-ᠧ])")
WINDOW = 60

CONSONANT_CLASS = {
    "ᠪ": 1, "ᠫ": 1, "ᠮ": 1, "ᠹ": 1, "ᠸ": 1,
    "ᠲ": 2, "ᠳ": 2, "ᠨ": 2, "ᠰ": 2, "ᠯ": 2, "ᠷ": 2,
    "ᠴ": 3, "ᠵ": 3, "ᠱ": 3, "ᠶ": 3,
    "ᠬ": 4, "ᠭ": 4, "ᠩ": 4, "ᠺ": 4, "ᠻ": 4,
}
SLOT_KINDS = {"ou_init": 0, "oeue_init": 1, "ou_later": 2, "oeue_later": 3, "td_init": 4}

SHAPER = mongol_norm.MongolianShaper()


def skeleton(text: str) -> str:
    return "".join(LETTERS_RE.findall(text)).translate(FOLD_ALL)


def lookup_form(word: str) -> str:
    out = []
    for ch in word:
        if ch in VARIATION_SELECTORS:
            continue
        out.append("ᠬ" if ch == "ᢈ" else ("ᠭ" if ch == "ᢉ" else ch))
    return "".join(out)


def standard_iy(text: str) -> str:
    s = CONSONANT_I_RE.sub("ᠶ", VOWEL_Y_RE.sub("ᠢ", text))
    if len(s) >= 2 and s.endswith("ᠶ"):
        k = len(s) - 2
        while k >= 0 and s[k] in VARIATION_SELECTORS:
            k -= 1
        if k >= 0 and s[k] not in VOWELS and s[k] != MVS:
            s = s[:-1] + "ᠢ"
    return s


def definite_class(text: str) -> str | None:
    for ch in reversed(text):
        if ch in BACK_VOWELS:
            return "back"
        if ch in FRONT_VOWELS:
            return "front"
    return None


def split_word(word: str) -> tuple[str, list[str]]:
    parts = word.replace(NNBSP, MVS).split(MVS)
    stem, rest = parts[0], parts[1:]
    if rest and rest[0] in ("ᠠ", "ᠡ"):
        stem = stem + MVS + rest[0]
        rest = rest[1:]
    return stem, rest


def shape_str_word(word: str) -> str:
    w = word.replace("ᢈ", "ᠬ").replace("ᢉ", "ᠭ").replace(NNBSP, MVS)
    parts = w.split(MVS)
    if len(parts) > 1:
        stem, rest = parts[0], parts[1:]
        if rest and rest[0] in ("ᠠ", "ᠡ"):
            stem, rest = stem + MVS + rest[0], rest[1:]
        w = stem + "".join(NNBSP + s for s in rest if s)
    try:
        return SHAPER.shape_str(w)
    except Exception:
        return f"RAW:{w}"


def char_code(ch: str) -> int:
    return (ord(ch) - 0x1800) if (ch and "\u1800" <= ch <= "\u18aa") else (1 if ch else 0)


def folded_char_code(ch: str) -> int:
    return char_code(ch.translate(FOLD_ALL) if ch else "")


def extract_oov_slot_features(plain_word: str, pos: int, slot_kind: int) -> list[float]:
    n = len(plain_word)
    vowels = [i for i, c in enumerate(plain_word) if c in VOWELS]
    v_ord = vowels.index(pos) if pos in vowels else -1
    first_v_folded = plain_word[vowels[0]].translate(FOLD_OU) if vowels else ""
    ctx = [
        float(folded_char_code(plain_word[pos + off] if 0 <= pos + off < n else ""))
        for off in (-3, -2, -1, 1, 2, 3)
    ]
    consonants = [c.translate(FOLD_ALL) for c in plain_word if c not in VOWELS and c != MVS]
    c0 = folded_char_code(consonants[0]) if len(consonants) > 0 else 0
    c1 = folded_char_code(consonants[1]) if len(consonants) > 1 else 0
    c2 = folded_char_code(consonants[2]) if len(consonants) > 2 else 0
    c_last = folded_char_code(consonants[-1]) if consonants else 0
    prev_ch = plain_word[pos - 1] if pos > 0 else ""
    next_ch = plain_word[pos + 1] if pos + 1 < n else ""
    next2_ch = plain_word[pos + 2] if pos + 2 < n else ""
    bg_left = float(((folded_char_code(plain_word[pos - 2] if pos >= 2 else "") * 131) + folded_char_code(prev_ch)) & 1023)
    bg_right = float(((folded_char_code(next_ch) * 131) + folded_char_code(next2_ch)) & 1023)
    bg_mid = float(((folded_char_code(prev_ch) * 131) + folded_char_code(next_ch)) & 1023)
    return [
        float(slot_kind), float(n), float(pos), float(n - 1 - pos),
        float(len(vowels)), float(v_ord), float(char_code(first_v_folded)),
        1.0 if definite_class(plain_word) == "front" else 0.0,
        *ctx,
        float(CONSONANT_CLASS.get(prev_ch, 0)), float(CONSONANT_CLASS.get(next_ch, 0)),
        float(c0), float(c1), float(c2), float(c_last),
        1.0 if (prev_ch in "ᠬᠭ" and next_ch == "ᠯ") else 0.0,
        1.0 if plain_word.endswith(("ᠬᠤ", "ᠬᠦ", "ᠬᠣ", "ᠬᠥ")) else 0.0,
        1.0 if plain_word.endswith("ᠨ") else 0.0,
        1.0 if plain_word.endswith("ᠯ") else 0.0,
        1.0 if plain_word.endswith("ᠷ") else 0.0,
        bg_left, bg_right, bg_mid,
    ]


def flatten_lgbm_tree(node: dict, internal_out: list, leaf_out: list) -> int:
    if "leaf_value" in node:
        idx = len(leaf_out)
        leaf_out.append(float(node["leaf_value"]))
        return -(idx + 1)
    idx = len(internal_out)
    internal_out.append(None)
    feat = int(node["split_feature"])
    thr = float(node["threshold"])
    def_left = 1 if node.get("default_left", True) else 0
    left_ref = flatten_lgbm_tree(node["left_child"], internal_out, leaf_out)
    right_ref = flatten_lgbm_tree(node["right_child"], internal_out, leaf_out)
    internal_out[idx] = (feat, def_left, thr, left_ref, right_ref)
    return idx


def serialize_booster(booster: lgb.Booster) -> bytes:
    dump = booster.dump_model()
    sigmoid = float(dump.get("sigmoid", 1.0))
    trees = dump["tree_info"]
    buf = bytearray(struct.pack("<Id", len(trees), sigmoid))
    for t in trees:
        internals: list = []
        leaves: list = []
        root_ref = flatten_lgbm_tree(t["tree_structure"], internals, leaves)
        buf += struct.pack("<iII", root_ref, len(internals), len(leaves))
        for feat, def_left, thr, lref, rref in internals:
            buf += struct.pack("<HBdii", feat, def_left, thr, lref, rref)
        for lv in leaves:
            buf += struct.pack("<d", lv)
    return bytes(buf)


def pack_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<H", len(b)) + b


def pack_front_coded_strings(words: list[str]) -> bytes:
    buf = bytearray(struct.pack("<I", len(words)))
    prev = b""
    for w in words:
        cur = w.encode("utf-8")
        common = 0
        lim = min(len(prev), len(cur), 65535)
        while common < lim and prev[common] == cur[common]:
            common += 1
        suf = cur[common:]
        buf += struct.pack("<HH", common, len(suf)) + suf
        prev = cur
    return bytes(buf)


def build_exclusion_windows(paths: list[Path]) -> frozenset[str]:
    win = set()
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                row = json.loads(line)
                for field in ("text", "reference"):
                    val = row.get(field)
                    if not val:
                        continue
                    flat = skeleton(val)
                    if len(flat) < WINDOW:
                        if len(flat) >= 20:
                            win.add(flat)
                    else:
                        for start in range(0, len(flat) - WINDOW + 1):
                            win.add(flat[start:start + WINDOW])
    return frozenset(win)


def load_cyrillic_verified(tsv_path: Path) -> tuple[dict[str, str], dict[str, str], frozenset[str]]:
    cyr_v = re.compile(r"[аэиоуөүыеёюя]")
    trad_v = re.compile(r"[ᠠᠡᠢᠣᠤᠥᠦᠧ]")
    rc = {"о": "ᠣ", "ё": "ᠣ", "у": "ᠤ", "ө": "ᠥ", "ү": "ᠦ"}
    init_td = {"ᠲ": "т", "ᠳ": "д"}
    raw_pairs, attested = [], set()

    with open(tsv_path, encoding="utf-8") as f:
        for line in f:
            parts = line.rstrip("\n").split("\t")
            if len(parts) < 3:
                continue
            src, cyr, trad = parts[0], parts[1].strip().lower(), parts[2].strip()
            if src not in ("toli", "lexicon") or not trad or not cyr or " " in trad or " " in cyr:
                continue
            ns_att = standard_iy(lookup_form(trad))
            attested.add(ns_att)
            if MVS in ns_att:
                attested.add(ns_att.split(MVS)[0])
            raw_pairs.append((cyr, trad, False))
            plain = standard_iy(lookup_form(trad.split(MVS)[0]))
            if len(plain) >= 4 and (plain.endswith("ᠬᠤ") or plain.endswith("ᠬᠦ")) and cyr.endswith("х"):
                root = plain[:-2]
                if any(c in VOWELS for c in root):
                    raw_pairs.append((cyr[:-1], root, True))

    gf: dict[str, set[str]] = collections.defaultdict(set)
    gr: dict[str, set[str]] = collections.defaultdict(set)
    for cyr, trad, is_root in raw_pairs:
        if MVS in trad:
            _, tail = trad.split(MVS, 1)
            if tail not in ("ᠠ", "ᠡ"):
                continue
            spelling = standard_iy(lookup_form(trad)).split(MVS)[0]
        else:
            spelling = standard_iy(lookup_form(trad))
        if not spelling or not all("\u1820" <= c <= "\u18aa" for c in spelling):
            continue
        if spelling[0] in init_td and not cyr.startswith(init_td[spelling[0]]):
            continue
        mt = trad_v.search(spelling)
        if mt and mt.group() in "ᠣᠤᠥᠦ":
            mc = cyr_v.search(cyr)
            short = mc and cyr[mc.end():mc.end() + 1] != mc.group()
            if not short or rc.get(mc.group()) != mt.group():
                continue
        (gr if is_root else gf)[shape_str_word(spelling)].add(spelling)

    def resolve(grouped: dict[str, set[str]]) -> dict[str, str]:
        out = {}
        for vk, forms in grouped.items():
            if len(forms) == 1:
                out[vk] = next(iter(forms))
            else:
                inits = {w[0] if w[0] in "ᠲᠳ" else "" for w in forms}
                fvs = {trad_v.search(w).group() if trad_v.search(w) else "" for w in forms}
                if len(inits) == 1 and len(fvs) == 1:
                    out[vk] = sorted(forms)[0]
        return out

    return resolve(gf), resolve(gr), frozenset(attested)


def main():
    ap = argparse.ArgumentParser(description="Train LightGBM ensembles and export MNOR v1 binary model.")
    ap.add_argument("--corpus", type=Path, required=True, help="JSONL corpus with text field")
    ap.add_argument("--dict-review", type=Path, required=True, help="Vocabulary review JSON with word_uses and table_spelling")
    ap.add_argument("--cyrillic-tsv", type=Path, required=True, help="Tab-separated (source, cyrillic, traditional) lexicon")
    ap.add_argument("--exclude-jsonl", type=Path, nargs="*", default=[], help="Evaluation JSONL files excluded via 60-letter skeleton windows")
    ap.add_argument("--formal-max-docs", type=int, default=4250, help="Initial formal document block count")
    ap.add_argument("--out", type=Path, required=True, help="Output gzipped MNOR binary path")
    args = ap.parse_args()

    excl_win = build_exclusion_windows(args.exclude_jsonl)
    cyr_dict, cyr_roots, gege_set = load_cyrillic_verified(args.cyrillic_tsv)

    d2 = json.loads(args.dict_review.read_text(encoding="utf-8"))
    table_spellings: dict[str, str] = {}
    formal_stems: collections.Counter[str] = collections.Counter()
    retired: set[str] = set()
    for row in d2:
        if row.get("punctuation") or row.get("category") in ("含非字母字符", "单字母", "词典词中后部分", "词典词开头部分"):
            continue
        core = row.get("core", "")
        ts = row.get("table_spelling", "")
        uses = int(row.get("word_uses", 0))
        verdict = row.get("verdict") or ""
        if ts and len(ts) >= 2:
            ns_ts = standard_iy(lookup_form(ts))
            table_spellings[ns_ts.translate(FOLD_OU)] = ns_ts
            if MVS in ns_ts:
                b_ts = ns_ts.split(MVS)[0]
                table_spellings[b_ts.translate(FOLD_OU)] = b_ts
        if verdict.startswith("已退役：常用同形词") or verdict.startswith("疑似写错："):
            if core:
                retired.add(standard_iy(lookup_form(core)))
            continue
        if core and uses >= 1:
            ns = standard_iy(lookup_form(core))
            if len(ns) >= 2 and all(("\u1820" <= c <= "\u18aa") or c == MVS for c in ns):
                formal_stems[ns] += uses * 4

    ctx_stems: collections.Counter[str] = collections.Counter()
    suffix_harmony: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    bigrams: collections.Counter[tuple[str, str]] = collections.Counter()
    prev_suf: collections.Counter[tuple[str, str]] = collections.Counter()
    right_punct: collections.Counter[tuple[str, str]] = collections.Counter()

    with open(args.corpus, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            text = json.loads(line).get("text") or ""
            flat = skeleton(text)
            if len(flat) < 20:
                continue
            if excl_win and any(flat[p:p + WINDOW] in excl_win for p in range(0, max(1, len(flat) - WINDOW + 1), 10)):
                continue
            tokens = text.split()
            chk = mis = 0
            parsed = []
            for tok in tokens:
                m = WORD_RUN_RE.search(tok)
                if not m:
                    continue
                raw_core = m.group().strip(MVS + NNBSP)
                if not raw_core:
                    continue
                trail = tok[m.end():m.end() + 2]
                st, sf = split_word(raw_core)
                if not st:
                    continue
                ns = standard_iy(lookup_form(st))
                ref = table_spellings.get(ns.translate(FOLD_OU))
                if ref is not None:
                    chk += 1
                    mis += (ref != ns)
                parsed.append((ns, [standard_iy(lookup_form(p)) for p in sf if p], trail))
            if chk < 15 or mis / chk > 0.055:
                continue
            is_pure_formal = (line_no < args.formal_max_docs) and (mis / chk <= 0.005)
            prev_w, prev_s = "<s>", ""
            for ns, sf, trail in parsed:
                ctx_stems[ns] += 1
                if is_pure_formal and all(("\u1820" <= c <= "\u18aa") or c == MVS for c in ns):
                    formal_stems[ns] += 1
                    vcls = definite_class(ns) or "front"
                    for p in sf:
                        suffix_harmony[p][vcls] += 1
                bigrams[(prev_w, ns)] += 1
                if prev_s:
                    prev_suf[(prev_s, ns)] += 1
                if trail:
                    right_punct[(ns, trail[:1])] += 1
                prev_w = "</s>" if any(c in trail for c in "᠃᠉!?！？。") else ns
                prev_s = sf[-1] if sf else ""
            if prev_w != "</s>":
                bigrams[(prev_w, "</s>")] += 1

    for bad in retired:
        formal_stems.pop(bad, None)

    # Train lgbm_oov
    by_folded: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for stem, cnt in formal_stems.items():
        plain = stem.split(MVS)[0]
        if len(plain) >= 2 and not LOAN_LETTERS.intersection(plain):
            by_folded[plain.translate(FOLD_ALL)][plain] += cnt

    X_oov, y_oov, w_oov = [], [], []
    seen = set()
    for bag in by_folded.values():
        top, tc = bag.most_common(1)[0]
        if tc >= 10 and tc / sum(bag.values()) >= 0.94 and top not in seen:
            seen.add(top)
            wt = min(12.0, 1.0 + math.log1p(tc))
            vowels = [i for i, c in enumerate(top) if c in VOWELS]
            if not vowels:
                continue
            v0 = vowels[0]
            if top[v0] in "ᠣᠤ":
                X_oov.append(extract_oov_slot_features(top, v0, SLOT_KINDS["ou_init"]))
                y_oov.append(1 if top[v0] == "ᠤ" else 0)
                w_oov.append(wt)
            elif top[v0] in "ᠥᠦ":
                X_oov.append(extract_oov_slot_features(top, v0, SLOT_KINDS["oeue_init"]))
                y_oov.append(1 if top[v0] == "ᠦ" else 0)
                w_oov.append(wt)
            if top[v0] in "ᠣᠥᠢ":
                for idx in vowels[1:]:
                    if idx == v0 + 1:
                        continue
                    if top[idx] in "ᠣᠤ":
                        X_oov.append(extract_oov_slot_features(top, idx, SLOT_KINDS["ou_later"]))
                        y_oov.append(1 if top[idx] == "ᠤ" else 0)
                        w_oov.append(wt)
                    elif top[idx] in "ᠥᠦ":
                        X_oov.append(extract_oov_slot_features(top, idx, SLOT_KINDS["oeue_later"]))
                        y_oov.append(1 if top[idx] == "ᠦ" else 0)
                        w_oov.append(wt)

    Xo = np.array(X_oov, dtype=np.float32)
    yo = np.array(y_oov, dtype=np.int32)
    wo = np.array(w_oov, dtype=np.float32)
    perm = np.random.RandomState(42).permutation(len(yo))
    sp = int(0.9 * len(yo))
    dtr = lgb.Dataset(Xo[perm[:sp]], label=yo[perm[:sp]], weight=wo[perm[:sp]])
    dva = lgb.Dataset(Xo[perm[sp:]], label=yo[perm[sp:]], weight=wo[perm[sp:]], reference=dtr)
    lgbm_oov = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.06,
            "num_leaves": 63, "max_depth": 7, "min_data_in_leaf": 20,
            "feature_fraction": 0.85, "bagging_fraction": 0.85, "bagging_freq": 1,
            "lambda_l2": 2.0, "verbose": -1, "seed": 42,
        },
        dtr, num_boost_round=350, valid_sets=[dva], callbacks=[lgb.early_stopping(30, verbose=False)],
    )

    # Build visual classes & homograph groups
    classes: dict[str, collections.Counter[str]] = collections.defaultdict(collections.Counter)
    for stem, cnt in formal_stems.items():
        if cnt >= 3:
            classes[shape_str_word(stem)][stem] += cnt
    homograph_groups: dict[str, tuple[str, ...]] = {}
    for bag in classes.values():
        by_len = collections.defaultdict(list)
        for s, c in bag.most_common():
            if c >= 3 and MVS not in s:
                by_len[len(s)].append(s)
        for members in by_len.values():
            if len(members) >= 2:
                grp = tuple(members[:4])
                for m in grp:
                    homograph_groups[m] = grp

    ctx_total = max(1, sum(ctx_stems.values()))

    def ctx_feat(cand: str, grp: tuple[str, ...], pst: str, nst: str, pcue: str, tp: str) -> list[float]:
        f_tot = sum(formal_stems.get(m, 0) for m in grp) + len(grp) * 0.5
        c_tot = sum(ctx_stems.get(m, 0) for m in grp) + len(grp) * 0.5
        fc, cc = formal_stems.get(cand, 0) + 0.5, ctx_stems.get(cand, 0) + 0.5
        lc = bigrams.get((pst, cand), 0)
        pc = ctx_stems.get(pst, 0) + (50000 if pst == "<s>" else 1.0)
        p_cand = cc / ctx_total
        l_pmi = math.log(max(((lc + 0.2 * p_cand) / (pc + 0.2)) / max(p_cand, 1e-9), 1e-6))
        rc_v = bigrams.get((cand, nst), 0)
        nc = ctx_stems.get(nst, 0) + (50000 if nst == "</s>" else 1.0)
        p_next = nc / ctx_total
        r_pmi = math.log(max(((rc_v + 0.2 * p_next) / (cc + 0.2)) / max(p_next, 1e-9), 1e-6))
        gl = sum(bigrams.get((pst, m), 0) for m in grp) + len(grp) * 0.25
        gr = sum(bigrams.get((m, nst), 0) for m in grp) + len(grp) * 0.25
        psc = prev_suf.get((pcue, cand), 0) if pcue else 0
        gps = sum(prev_suf.get((pcue, m), 0) for m in grp) + len(grp) * 0.25 if pcue else 1.0
        pch = tp[:1] if tp else ""
        rpc = right_punct.get((cand, pch), 0) if pch else 0
        grp_p = sum(right_punct.get((m, pch), 0) for m in grp) + len(grp) * 0.25 if pch else 1.0
        ts = table_spellings.get(cand.translate(FOLD_OU))
        tflag = 1.0 if ts == cand else (-1.0 if ts in grp else 0.0)
        return [
            math.log(fc / f_tot), math.log(cc / c_tot), l_pmi, r_pmi,
            math.log1p(lc), math.log1p(rc_v), math.log((lc + 0.25) / gl), math.log((rc_v + 0.25) / gr),
            math.log((psc + 0.25) / gps) if pcue else 0.0,
            math.log((rpc + 0.25) / grp_p) if pch else 0.0,
            tflag, float(len(cand)), 1.0 if nst == "</s>" else 0.0, 1.0 if pst == "<s>" else 0.0,
        ]

    X_ctx, y_ctx = [], []
    rng = random.Random(42)
    cap: collections.Counter[str] = collections.Counter()
    with open(args.corpus, encoding="utf-8") as f:
        for line_no, line in enumerate(f):
            if line_no >= args.formal_max_docs or len(y_ctx) >= 120_000:
                break
            text = json.loads(line).get("text") or ""
            flat = skeleton(text)
            if len(flat) < 20 or (excl_win and any(flat[p:p + WINDOW] in excl_win for p in range(0, max(1, len(flat) - WINDOW + 1), 10))):
                continue
            parsed = []
            for tok in text.split():
                m = WORD_RUN_RE.search(tok)
                if not m:
                    continue
                c = m.group().strip(MVS + NNBSP)
                if not c:
                    continue
                st, sf = split_word(c)
                if st:
                    parsed.append((standard_iy(lookup_form(st)), [standard_iy(lookup_form(p)) for p in sf if p], tok[m.end():m.end() + 2]))
            for idx, (ns, sf, trail) in enumerate(parsed):
                if sf or ns not in homograph_groups:
                    continue
                grp = homograph_groups[ns]
                if cap[grp[0]] >= 500 and rng.random() > 0.15:
                    continue
                cap[grp[0]] += 1
                pst = "<s>" if idx == 0 or any(c in parsed[idx - 1][2] for c in "᠃᠉!?！？。") else parsed[idx - 1][0]
                pcue = parsed[idx - 1][1][-1] if (idx > 0 and parsed[idx - 1][1] and pst != "<s>") else (pst[-4:] if pst.endswith(("ᠭᠰᠠᠨ", "ᠭᠰᠡᠨ")) else "")
                nst = "</s>" if idx + 1 >= len(parsed) or any(c in trail for c in "᠃᠉!?！？。") else parsed[idx + 1][0]
                for cand in grp:
                    X_ctx.append(ctx_feat(cand, grp, pst, nst, pcue, trail))
                    y_ctx.append(1 if cand == ns else 0)

    Xc = np.array(X_ctx, dtype=np.float32)
    yc = np.array(y_ctx, dtype=np.int32)
    p2 = np.random.RandomState(42).permutation(len(yc))
    sp2 = int(0.9 * len(yc))
    dtr2 = lgb.Dataset(Xc[p2[:sp2]], label=yc[p2[:sp2]])
    dva2 = lgb.Dataset(Xc[p2[sp2:]], label=yc[p2[sp2:]], reference=dtr2)
    lgbm_ctx = lgb.train(
        {
            "objective": "binary", "metric": "binary_logloss", "learning_rate": 0.05,
            "num_leaves": 31, "max_depth": 6, "min_data_in_leaf": 20, "lambda_l2": 3.0, "verbose": -1, "seed": 42,
        },
        dtr2, num_boost_round=220, valid_sets=[dva2], callbacks=[lgb.early_stopping(25, verbose=False)],
    )

    # Suffix pairs
    suf_pairs_set = set()
    for back, uses in suffix_harmony.items():
        front = back.translate(TO_FRONT)
        if front != back and front in suffix_harmony:
            bt, ft = sum(uses.values()), sum(suffix_harmony[front].values())
            if min(bt, ft) >= 25 and uses["back"] / bt >= 0.95 and suffix_harmony[front]["front"] / ft >= 0.95:
                suf_pairs_set.add((standard_iy(back), standard_iy(front)))
    for b in [
        "ᠤᠨ", "ᠶᠢᠨ", "ᠤ", "ᠳᠤ", "ᠲᠤ", "ᠳᠤᠷ", "ᠲᠤᠷ", "ᠳᠠᠬᠢ", "ᠲᠠᠬᠢ", "ᠠᠴᠠ", "ᠪᠠᠷ", "ᠢᠶᠠᠷ",
        "ᠲᠠᠢ", "ᠯᠤᠭ᠎ᠠ", "ᠪᠠᠨ", "ᠢᠶᠠᠨ", "ᠶᠤᠭᠠᠨ", "ᠳᠠᠭᠠᠨ", "ᠲᠠᠭᠠᠨ", "ᠠᠴᠠᠭᠠᠨ", "ᠲᠠᠢᠭᠠᠨ", "ᠳᠤᠨᠢ", "ᠲᠤᠨᠢ",
        "ᠤᠳ", "ᠨᠤᠭᠤᠳ", "ᠨᠠᠷ",
    ]:
        bs = standard_iy(b)
        fs = "ᠯᠦᠭᠡ" if bs == "ᠯᠤᠭ᠎ᠠ" else bs.translate(TO_FRONT)
        if bs != fs:
            suf_pairs_set.add((bs, fs))
    suf_pairs = sorted(suf_pairs_set)

    # Pack MNOR v1 binary
    all_words = {"<s>", "</s>"}
    for w, c in formal_stems.items():
        if c >= 1 and len(w.encode("utf-8")) <= 240:
            all_words.add(w)
    for w, c in ctx_stems.items():
        if c >= 2 and len(w.encode("utf-8")) <= 240 and all(("\u1820" <= ch <= "\u18aa") or ch == MVS for ch in w):
            all_words.add(w)
    for w in gege_set:
        if len(w.encode("utf-8")) <= 240 and all(("\u1820" <= ch <= "\u18aa") or ch == MVS for ch in w):
            all_words.add(w)

    sorted_vocab = sorted(all_words, key=lambda s: s.encode("utf-8"))
    word_to_id = {w: i for i, w in enumerate(sorted_vocab)}

    vocab_buf = bytearray(struct.pack("<I", len(sorted_vocab)))
    prev_b = b""
    for w in sorted_vocab:
        cur_b = w.encode("utf-8")
        common = 0
        lim = min(len(prev_b), len(cur_b), 65535)
        while common < lim and prev_b[common] == cur_b[common]:
            common += 1
        suf_b = cur_b[common:]
        vocab_buf += struct.pack(
            "<HHIIB", common, len(suf_b),
            min(int(formal_stems.get(w, 0)), 0xFFFFFFFF),
            min(int(ctx_stems.get(w, 0)), 0xFFFFFFFF),
            1 if w in gege_set else 0,
        ) + suf_b
        prev_b = cur_b

    ts_items = sorted((k, v) for k, v in table_spellings.items() if len(k.encode("utf-8")) <= 240 and len(v.encode("utf-8")) <= 240)
    ts_buf = bytearray(struct.pack("<I", len(ts_items)))
    for k, v in ts_items:
        ts_buf += pack_str(k) + pack_str(v)

    cyr_full_buf = pack_front_coded_strings(sorted(set(cyr_dict.values()), key=lambda s: s.encode("utf-8")))
    cyr_root_buf = pack_front_coded_strings(sorted(set(cyr_roots.values()), key=lambda s: s.encode("utf-8")))

    suf_buf = bytearray(struct.pack("<I", len(suf_pairs)))
    for b, f in suf_pairs:
        suf_buf += pack_str(b) + pack_str(f)

    homo_members = set(homograph_groups.keys())
    top_stems = {w for w, _ in ctx_stems.most_common(4000)}
    by_left_top: dict[str, list[tuple[int, str]]] = collections.defaultdict(list)
    kept_bi: dict[tuple[int, int], int] = {}
    for (w1, w2), cnt in bigrams.items():
        if cnt < 3:
            continue
        id1, id2 = word_to_id.get(w1), word_to_id.get(w2)
        if id1 is None or id2 is None:
            continue
        if w1 in homo_members or w2 in homo_members:
            kept_bi[(id1, id2)] = cnt
        if w1 in top_stems and w2 not in ("<s>", "</s>"):
            by_left_top[w1].append((cnt, w2))
    for w1, lst in by_left_top.items():
        lst.sort(reverse=True)
        for cnt, w2 in lst[:8]:
            kept_bi[(word_to_id[w1], word_to_id[w2])] = cnt

    ctx_buf = bytearray(struct.pack("<QI", int(ctx_total), len(kept_bi)))
    for (id1, id2), cnt in sorted(kept_bi.items()):
        ctx_buf += struct.pack("<III", id1, id2, min(int(cnt), 0xFFFFFFFF))

    psuf_items = [(s, w, c) for (s, w), c in prev_suf.items() if c >= 3 and w in homo_members and word_to_id.get(w) is not None]
    ctx_buf += struct.pack("<I", len(psuf_items))
    for s, w, c in psuf_items:
        ctx_buf += pack_str(s) + struct.pack("<II", word_to_id[w], min(int(c), 0xFFFFFFFF))

    rp_items = [(w, ord(p[0]), c) for (w, p), c in right_punct.items() if c >= 3 and w in homo_members and p and word_to_id.get(w) is not None]
    ctx_buf += struct.pack("<I", len(rp_items))
    for w, cp, c in rp_items:
        ctx_buf += struct.pack("<III", word_to_id[w], cp, min(int(c), 0xFFFFFFFF))

    payload = (
        b"MNOR\x01\x00\x00\x00"
        + vocab_buf + ts_buf + cyr_full_buf + cyr_root_buf + suf_buf + ctx_buf
        + serialize_booster(lgbm_oov) + serialize_booster(lgbm_ctx)
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(args.out, "wb", compresslevel=9) as f:
        f.write(payload)
    print(f"Wrote {args.out} ({args.out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
