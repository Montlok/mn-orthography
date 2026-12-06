#!/usr/bin/env python3
"""训练拼写候选重排 LightGBM 模型并导出 `data/spell_ranker.bin`（MNSR v1）。

流程：
  1. 读取训练语料 JSONL（`text` 字段），以 60 字母骨架窗口剔除与评测集重叠的文档；
  2. 按文档划分训练/验证集，对词元注入合成拼写错误（训练噪声生成器独立于评测脚本）；
  3. 调用 `mn-orthography spell-features` 生成候选与特征；
  4. 训练二分类 LightGBM（候选是否为正确词形），以组内 Top-1 准确率早停；
  5. 导出 MNSR 二进制。

用法：
  python scripts/train_spell_ranker.py --corpus corpus.jsonl \\
      --holdout-jsonl dev.jsonl test.jsonl --out data/spell_ranker.bin
"""

import argparse
import json
import random
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import lightgbm as lgb
import numpy as np

WINDOW = 60
LETTERS_RE = re.compile(r"[ᠠ-ᢪ]+")
FOLD_ALL = str.maketrans({"ᠡ": "ᠠ", "ᠤ": "ᠣ", "ᠥ": "ᠣ", "ᠦ": "ᠣ", "ᠳ": "ᠲ", "ᠭ": "ᠬ", "ᠶ": "ᠢ"})
CORE_RE = re.compile(r"[\u1820-\u18aa][\u1820-\u18aa\u180b-\u180f\u202f]*")
ALPHABET = [chr(c) for c in range(0x1820, 0x1843)]
NNBSP, MVS = "\u202f", "\u180e"
# 训练噪声：字形近似替换（与评测脚本的混淆表独立编写，覆盖面更宽）
VISUAL = {
    "ᠠ": "ᠡᠨᠢ", "ᠡ": "ᠠᠨᠢ", "ᠨ": "ᠠᠡᠢ", "ᠢ": "ᠠᠡᠨᠶ", "ᠶ": "ᠢ", "ᠣ": "ᠤᠥᠦ", "ᠤ": "ᠣᠥᠦ",
    "ᠥ": "ᠦᠣᠤ", "ᠦ": "ᠥᠣᠤ", "ᠰ": "ᠱ", "ᠱ": "ᠰ", "ᠴ": "ᠵ", "ᠵ": "ᠴ", "ᠪ": "ᠫᠤ", "ᠫ": "ᠪ",
    "ᠯ": "ᠮᠳ", "ᠮ": "ᠯ", "ᠷ": "ᠸ", "ᠸ": "ᠷ", "ᠭ": "ᠬᠺ", "ᠬ": "ᠭᠺ", "ᠲ": "ᠳ", "ᠳ": "ᠲᠯ",
}


def skeleton(text: str) -> str:
    return "".join(LETTERS_RE.findall(text)).translate(FOLD_ALL)


def build_exclusion(paths):
    win = set()
    for p in paths:
        for line in open(p, encoding="utf-8"):
            row = json.loads(line)
            for field in ("text", "reference", "gold"):
                val = row.get(field)
                if not val:
                    continue
                flat = skeleton(val)
                if len(flat) < WINDOW:
                    if len(flat) >= 20:
                        win.add(flat)
                else:
                    for s in range(0, len(flat) - WINDOW + 1):
                        win.add(flat[s : s + WINDOW])
    return win


def overlaps(text, win):
    flat = skeleton(text)
    if len(flat) < 20:
        return False
    if len(flat) < WINDOW:
        return flat in win
    return any(flat[p : p + WINDOW] in win for p in range(0, len(flat) - WINDOW + 1, 10))


REAL_PAIRS: dict[str, list[str]] = {}


def load_pairs(path):
    """读取真实异写对（异写、正字），按正字索引；训练时把句中的正字替换成其真实异写。"""
    with open(path, encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2 and p[0] and p[1]:
                REAL_PAIRS.setdefault(p[1], []).append(p[0])


def corrupt(rng, word):
    # 有真实异写记录的词优先用真实错误，其余退回合成噪声
    core = word.split(NNBSP)[0]
    if core in REAL_PAIRS and rng.random() < 0.8:
        return rng.choice(REAL_PAIRS[core]) + word[len(core):]
    return corrupt_synthetic(rng, word)


def corrupt_synthetic(rng, word):
    """对蒙古文核心串注入一次可见编辑（替换/删除/插入/换位/粘连）。"""
    letters = [i for i, c in enumerate(word) if "\u1820" <= c <= "\u1842"]
    if len(letters) < 3:
        return None
    if NNBSP in word and rng.random() < 0.15:
        return word.replace(NNBSP, "", 1)
    i = rng.choice(letters[1:])
    ch = word[i]
    op = rng.random()
    w = list(word)
    if op < 0.45:
        pool = VISUAL.get(ch) if rng.random() < 0.6 and ch in VISUAL else None
        w[i] = rng.choice(pool) if pool else rng.choice(ALPHABET)
    elif op < 0.70:
        del w[i]
    elif op < 0.90:
        w.insert(i, rng.choice("ᠠᠡᠢᠨ") if rng.random() < 0.5 else rng.choice(ALPHABET + [ch]))
    else:
        if i + 1 < len(w) and "\u1820" <= w[i + 1] <= "\u1842" and w[i] != w[i + 1]:
            w[i], w[i + 1] = w[i + 1], w[i]
        else:
            del w[i]
    out = "".join(w)
    return out if out != word else None


def make_tokens(docs, rng, rate):
    rows = []
    for text in docs:
        for sent in re.split(r"[᠃\n]", text):
            toks = [m.group(0) for m in CORE_RE.finditer(sent)]
            if len(toks) < 3:
                continue
            noisy = []
            for t in toks:
                c = corrupt(rng, t) if rng.random() < rate else None
                noisy.append(c or t)
            for k, (n, g) in enumerate(zip(noisy, toks)):
                rows.append({
                    "prev": noisy[k - 1] if k > 0 else "",
                    "word": n,
                    "next": noisy[k + 1] if k + 1 < len(noisy) else "",
                    "gold": g,
                })
    return rows


def features(binary, rows, tmp):
    inp, out = tmp / "tok.jsonl", tmp / "feat.tsv"
    with open(inp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    subprocess.run([binary, "spell-features", "-i", str(inp), "-o", str(out)], check=True)
    data = np.loadtxt(out, delimiter="\t", ndmin=2)
    return data[:, 0].astype(int), data[:, 1], data[:, 2], data[:, 3:]


def top1(groups, labels, scores):
    acc, keep_ok, n = 0, 0, 0
    order = np.argsort(groups, kind="stable")
    g, y, s = groups[order], labels[order], scores[order]
    bounds = np.flatnonzero(np.diff(g)) + 1
    for a, b in zip(np.r_[0, bounds], np.r_[bounds, len(g)]):
        if y[a:b].sum() == 0:
            continue
        n += 1
        acc += y[a + int(np.argmax(s[a:b]))] == 1
    return acc / max(n, 1), n


def flatten(node, internals, leaves):
    if "leaf_value" in node:
        leaves.append(float(node["leaf_value"]))
        return -len(leaves)
    idx = len(internals)
    internals.append(None)
    feat = int(node["split_feature"])
    thr = float(node["threshold"])
    def_left = 1 if node.get("default_left", True) else 0
    l = flatten(node["left_child"], internals, leaves)
    r = flatten(node["right_child"], internals, leaves)
    internals[idx] = (feat, def_left, thr, l, r)
    return idx


def serialize(booster):
    dump = booster.dump_model()
    trees = dump["tree_info"]
    buf = bytearray(struct.pack("<Id", len(trees), 1.0))
    for t in trees:
        internals, leaves = [], []
        root = flatten(t["tree_structure"], internals, leaves)
        buf += struct.pack("<iII", root, len(internals), len(leaves))
        for feat, dl, thr, l, r in internals:
            buf += struct.pack("<HBdii", feat, dl, thr, l, r)
        for lv in leaves:
            buf += struct.pack("<d", lv)
    return bytes(buf)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", type=Path, required=True)
    ap.add_argument("--holdout-jsonl", type=Path, nargs="*", default=[])
    ap.add_argument("--max-docs", type=int, default=6000)
    ap.add_argument("--noise-rate", type=float, default=0.12)
    ap.add_argument("--pairs", type=Path, help="真实异写对 TSV（异写\t正字），优先作为噪声来源")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--bin", default="target/release/mn-orthography")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()

    rng = random.Random(a.seed)
    if a.pairs:
        load_pairs(a.pairs)
        print(f"real pairs for {len(REAL_PAIRS)} canonical forms", file=sys.stderr)
    win = build_exclusion(a.holdout_jsonl)
    docs, skipped = [], 0
    with open(a.corpus, encoding="utf-8") as f:
        for line in f:
            text = json.loads(line).get("text", "")
            if not text or not LETTERS_RE.search(text):
                continue
            if win and overlaps(text, win):
                skipped += 1
                continue
            docs.append(text[:6000])
            if len(docs) >= a.max_docs:
                break
    rng.shuffle(docs)
    cut = int(len(docs) * 0.9)
    print(f"docs={len(docs)} excluded_overlap={skipped}", file=sys.stderr)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        (td / "tr").mkdir()
        (td / "va").mkdir()
        gtr, ytr, ktr, xtr = features(a.bin, make_tokens(docs[:cut], rng, a.noise_rate), td / "tr")
        gva, yva, kva, xva = features(a.bin, make_tokens(docs[cut:], rng, a.noise_rate), td / "va")

    params = dict(objective="binary", learning_rate=0.05, num_leaves=31, min_data_in_leaf=40,
                  feature_fraction=0.9, bagging_fraction=0.9, bagging_freq=1, lambda_l2=1.0,
                  verbose=-1, seed=a.seed)
    dtr = lgb.Dataset(xtr, ytr)
    dva = lgb.Dataset(xva, yva, reference=dtr)
    booster = lgb.train(params, dtr, num_boost_round=2000, valid_sets=[dva],
                        callbacks=[lgb.early_stopping(60, verbose=False)])
    pva = booster.predict(xva, num_iteration=booster.best_iteration)
    acc_lgb, n = top1(gva, yva, pva)
    acc_heur, _ = top1(gva, yva, xva[:, 12])
    print(json.dumps({"train_rows": len(ytr), "valid_rows": len(yva), "valid_groups_with_gold": n,
                      "top1_lightgbm": round(acc_lgb, 4), "top1_heuristic": round(acc_heur, 4),
                      "trees": booster.best_iteration}, ensure_ascii=False))
    booster = booster if booster.best_iteration <= 0 else lgb.train(
        params, lgb.Dataset(np.vstack([xtr, xva]), np.r_[ytr, yva]), num_boost_round=booster.best_iteration)
    blob = b"MNSR" + struct.pack("<HH", 1, xtr.shape[1]) + serialize(booster)
    a.out.write_bytes(blob)
    print(f"wrote {a.out} ({len(blob)} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
