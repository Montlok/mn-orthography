#!/usr/bin/env python3
"""脏文本鲁棒修复基准：在 mn_lookalike_v1 标准写法句子上注入分类型噪声并评测 `fix`。

用法：
  python scripts/noisy_bench.py build --bench-dir DIR --out-dir OUT [--seed 13]
  python scripts/noisy_bench.py score --out-dir OUT --split dev [--bin target/release/mn-orthography]

噪声类型（每条句子各生成一份）：
  clean      标准答案原文（统计过度修改率）
  lookalike  语料原始同形码位（真实分布）
  invisible  词内插入 ZWSP/BOM/WJ/软连字符/冗余 ZWJ/变体选择符
  separator  附加成分分隔符替换为空格/MVS/ZWJ/NBSP/粘连
  encoding   整句转为蒙科立 PUA 字形编码
  typo       1–2 个词注入可见拼写错误（齿数增减、点画混淆、字母换位、漏字母）
  mixed      以上噪声组合

标准答案：语料标注的标准写法（仅保留全部单元均有标注的句子），附加成分前统一为 NNBSP，词尾分写元音前保留 MVS。
"""

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

MVS, NNBSP, ZWJ = "\u180e", "\u202f", "\u200d"
LET = lambda c: "\u1820" <= c <= "\u18aa"
NOISE_TYPES = ["clean", "lookalike", "invisible", "separator", "encoding", "typo", "mixed"]

# 可见拼写错误：字形近似替换表与单齿字母
CONFUSE = {
    "ᠠ": "ᠨᠢ", "ᠡ": "ᠨᠢ", "ᠨ": "ᠠᠢ", "ᠢ": "ᠠᠨ", "ᠰ": "ᠱ", "ᠱ": "ᠰ", "ᠴ": "ᠵ", "ᠵ": "ᠴ",
    "ᠪ": "ᠫ", "ᠯ": "ᠮ", "ᠮ": "ᠯ", "ᠷ": "ᠸ", "ᠭ": "ᠺ", "ᠬ": "ᠺ", "ᠤ": "ᠦ", "ᠣ": "ᠥ",
    "ᠦ": "ᠤ", "ᠥ": "ᠣ",
}
TOOTH = "ᠠᠡᠢᠨ"


# GB/T 25914—2023 以 NNBSP 连接的格、复数与反身附加成分（封闭表，独立于引擎）
CASE_SUFFIXES = set("""
ᠤᠨ ᠦᠨ ᠶᠢᠨ ᠤ ᠦ ᠢ ᠶᠢ ᠳᠤ ᠲᠤ ᠳᠦ ᠲᠦ ᠳᠤᠷ ᠲᠤᠷ ᠳᠦᠷ ᠲᠦᠷ ᠳᠠᠬᠢ ᠲᠠᠬᠢ ᠳᠡᠬᠢ ᠲᠡᠬᠢ ᠠᠴᠠ ᠡᠴᠡ
ᠪᠠᠷ ᠪᠡᠷ ᠢᠶᠠᠷ ᠢᠶᠡᠷ ᠪᠠᠨ ᠪᠡᠨ ᠢᠶᠠᠨ ᠢᠶᠡᠨ ᠲᠠᠢ ᠲᠡᠢ ᠤᠳ ᠦᠳ ᠨᠠᠷ ᠨᠡᠷ ᠨᠤᠭᠤᠳ ᠨᠦᠭᠦᠳ
ᠳᠤᠨᠢ ᠲᠤᠨᠢ ᠳᠦᠨᠢ ᠲᠦᠨᠢ ᠳᠠᠭᠠᠨ ᠲᠠᠭᠠᠨ ᠳᠡᠭᠡᠨ ᠲᠡᠭᠡᠨ ᠠᠴᠠᠭᠠᠨ ᠡᠴᠡᠭᠡᠨ ᠲᠠᠢᠭᠠᠨ ᠲᠡᠢᠭᠡᠨ
""".split())
FVS = set("\u180b\u180c\u180d\u180f")


def standard_separators(text: str) -> str:
    # 空格后接封闭表附加成分 → NNBSP
    toks = text.split(" ")
    merged = [toks[0]]
    for t in toks[1:]:
        plain = "".join(c for c in t if c not in FVS)
        core = plain.rstrip("·,.;:!?()«»\"'᠂᠃")
        if core in CASE_SUFFIXES and merged[-1] and LET(merged[-1][-1] if merged[-1][-1] not in FVS else merged[-1][-2]):
            merged[-1] = merged[-1] + NNBSP + t
        else:
            merged.append(t)
    text = " ".join(merged)
    out = list(text)
    for i, ch in enumerate(out):
        if ch in (MVS, NNBSP) and i > 0 and LET(out[i - 1]):
            j = i + 1
            while j < len(out) and (LET(out[j]) or out[j] in FVS):
                j += 1
            right = "".join(c for c in out[i + 1 : j] if c not in FVS)
            out[i] = MVS if right in ("ᠠ", "ᠡ") else NNBSP
    return "".join(out)


def apply_units(text, units, field):
    res, last = [], 0
    for u in units:
        res.append(text[last : u["start"]])
        res.append(u[field])
        last = u["end"]
    res.append(text[last:])
    return "".join(res)


def word_spans(text):
    spans, i = [], 0
    while i < len(text):
        if LET(text[i]):
            j = i
            while j < len(text) and LET(text[j]):
                j += 1
            spans.append((i, j))
            i = j
        else:
            i += 1
    return spans


def noise_invisible(rng, s):
    chars = list(s)
    spans = [sp for sp in word_spans(s) if sp[1] - sp[0] >= 3]
    if not spans:
        return s
    pool = ["\u200b", "\ufeff", "\u2060", "\u00ad", ZWJ, "\ufe00", "\u200b"]
    inserts = []
    for _ in range(rng.randint(1, 3)):
        a, b = rng.choice(spans)
        inserts.append((rng.randint(a + 1, b - 1), rng.choice(pool)))
    for pos, ch in sorted(inserts, reverse=True):
        chars.insert(pos, ch)
    return "".join(chars)


def noise_separator(rng, s):
    out, changed = [], False
    for i, ch in enumerate(s):
        if ch == NNBSP and rng.random() < 0.7:
            out.append(rng.choice([" ", MVS, ZWJ, "\u00a0", ""]))
            changed = True
        elif ch == MVS and rng.random() < 0.4:
            out.append(rng.choice([NNBSP, ""]))
            changed = True
        else:
            out.append(ch)
    return "".join(out) if changed else s


def noise_typo(rng, s):
    spans = [sp for sp in word_spans(s) if sp[1] - sp[0] >= 4]
    if not spans:
        return s
    chars = list(s)
    picks = sorted(rng.sample(spans, min(len(spans), rng.randint(1, 2))), reverse=True)
    for a, b in picks:
        op = rng.choice(["sub", "sub", "del", "ins", "swap"])
        i = rng.randint(a + 1, b - 1)
        if op == "sub" and chars[i] in CONFUSE:
            chars[i] = rng.choice(CONFUSE[chars[i]])
        elif op == "del":
            del chars[i]
        elif op == "ins":
            chars.insert(i, rng.choice(TOOTH) if rng.random() < 0.7 else chars[i])
        elif op == "swap" and i + 1 < b and chars[i] != chars[i + 1]:
            chars[i], chars[i + 1] = chars[i + 1], chars[i]
        else:
            del chars[i]
    return "".join(chars)


def build(args):
    rng = random.Random(args.seed)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    binary = args.bin
    for split in ("dev", "test"):
        rows = [json.loads(l) for l in open(Path(args.bench_dir) / f"{split}.jsonl", encoding="utf-8")]
        # 仅保留全部单元均有标注（norm 字段齐全）的句子。
        rows = [r for r in rows if all(u["norm"] is not None for u in r["units"])]
        golds = [standard_separators(apply_units(r["text"], r["units"], "norm")) for r in rows]
        raws = [standard_separators(r["text"]) for r in rows]
        menk = subprocess.run(
            [binary, "encode", "--to", "menksoft"], input="\n".join(golds) + "\n",
            capture_output=True, text=True, check=True,
        ).stdout.split("\n")[: len(golds)]
        with open(out_dir / f"{split}.jsonl", "w", encoding="utf-8") as f:
            for r, gold, raw, mk in zip(rows, golds, raws, menk):
                variants = {
                    "clean": gold,
                    "lookalike": raw,
                    "invisible": noise_invisible(rng, gold),
                    "separator": noise_separator(rng, gold),
                    "encoding": mk,
                    "typo": noise_typo(rng, gold),
                }
                mixed = noise_typo(rng, raw)
                mixed = noise_separator(rng, mixed)
                variants["mixed"] = noise_invisible(rng, mixed)
                for kind, text in variants.items():
                    f.write(json.dumps({"id": f"{r['id']}:{kind}", "noise": kind, "slice": r["slice"],
                                        "text": text, "gold": gold}, ensure_ascii=False) + "\n")
        print(f"{split}: {len(rows)} sentences x {len(NOISE_TYPES)} noise types", file=sys.stderr)


def lev(a, b):
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def run_system(binary, cmd, rows, tmp):
    inp = tmp.with_suffix(".in.jsonl")
    with open(inp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"text": r["text"]}, ensure_ascii=False) + "\n")
    out = tmp.with_suffix(f".{cmd[0]}.jsonl")
    t = time.time()
    subprocess.run([binary] + cmd + ["-i", str(inp), "-o", str(out)], check=True)
    dt = time.time() - t
    return [json.loads(l)["text"] for l in open(out, encoding="utf-8")], dt


def score(args):
    out_dir = Path(args.out_dir)
    rows = [json.loads(l) for l in open(out_dir / f"{args.split}.jsonl", encoding="utf-8")]
    systems = {"identity": [r["text"] for r in rows]}
    timing = {}
    for name, cmd in [("correct", ["correct"]), ("fix", ["fix"] + (args.fix_args.split() if args.fix_args else []))]:
        systems[name], timing[name] = run_system(args.bin, cmd, rows, out_dir / f"_{args.split}")
    report = {}
    for name, preds in systems.items():
        per = {}
        for r, p in zip(rows, preds):
            k = r["noise"]
            d = per.setdefault(k, {"n": 0, "exact": 0, "dist_in": 0, "dist_out": 0, "changed_clean": 0})
            d["n"] += 1
            d["exact"] += p == r["gold"]
            di, do = lev(r["text"], r["gold"]), lev(p, r["gold"])
            d["dist_in"] += di
            d["dist_out"] += do
        table = {}
        for k in NOISE_TYPES:
            d = per[k]
            table[k] = {
                "exact_match": round(d["exact"] / d["n"], 4),
                "char_err_reduction": round(1 - d["dist_out"] / d["dist_in"], 4) if d["dist_in"] else None,
                "residual_char_edits": d["dist_out"],
            }
        report[name] = table
    report["_timing_sec"] = timing
    report["_sentences"] = len(rows) // len(NOISE_TYPES)
    print(json.dumps(report, ensure_ascii=False, indent=1))
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as f:
            for r, p in zip(rows, systems["fix"]):
                if p != r["gold"]:
                    f.write(json.dumps({"noise": r["noise"], "text": r["text"], "pred": p, "gold": r["gold"]},
                                       ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--bench-dir", required=True)
    b.add_argument("--out-dir", required=True)
    b.add_argument("--seed", type=int, default=13)
    b.add_argument("--bin", default="target/release/mn-orthography")
    s = sub.add_parser("score")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--split", default="dev")
    s.add_argument("--bin", default="target/release/mn-orthography")
    s.add_argument("--fix-args", default="")
    s.add_argument("--dump")
    a = ap.parse_args()
    build(a) if a.cmd == "build" else score(a)


if __name__ == "__main__":
    main()
