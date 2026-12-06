#!/usr/bin/env python3
"""从多份语料自动汇集真实误拼候选，供人工定稿为测试集。

来源：
  1. inconsistent.tsv —— 词身与分写词缀变体不相容（词身或词缀至少一方拼错）
  2. 形态分析与词表都拒绝、且在 ≥2 份语料里出现的高频词形
对每个词形用 `morph-candidates` 配出纠正候选，输出 TSV：wrong、proposed、cost、支持分片数、总词次、来源。
人工只需在 `verdict` 列填 ok / fix:<正确形> / skip。

用法:
  python3 scripts/morph_realset.py --splits /tmp/morph/A /tmp/morph/B /tmp/morph/C /tmp/morph/D --out /tmp/morph/realset.tsv
"""
from __future__ import annotations

import argparse
import collections
import os
import subprocess


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default="target/release/mn-orthography")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--limit", type=int, default=3000)
    args = ap.parse_args()

    incons: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    freq: collections.Counter = collections.Counter()
    shards: dict[str, set] = collections.defaultdict(set)
    for d in args.splits:
        name = os.path.basename(d.rstrip("/"))
        p = os.path.join(d, "inconsistent.tsv")
        if os.path.exists(p):
            with open(p, encoding="utf-8") as f:
                next(f)
                for line in f:
                    h, s, c = line.rstrip("\n").split("\t")
                    incons[h][s] += int(c)
                    shards[h].add(name)
        with open(os.path.join(d, "types.tsv"), encoding="utf-8") as f:
            for line in f:
                w, c, *_ = line.rstrip("\n").split("\t")
                freq[w] += int(c)
                if int(c) >= 3:
                    shards.setdefault(w, set()).add(name)

    # 候选词形：不一致证据 ≥ min-count，或高频且多分片出现
    # 不一致证据按比例看：占该词形词次 ≥20% 才可能是词身拼错，否则多半是词缀侧变体
    pool = {h for h, c in incons.items() if sum(c.values()) >= args.min_count and sum(c.values()) >= 0.2 * max(freq[h], 1)}
    pool |= {w for w, c in freq.items() if c >= args.min_count and len(shards.get(w, ())) >= 2}
    pool = sorted(pool, key=lambda w: -freq[w])[: args.limit * 6]

    # 前置：同字异码恢复。语料里混有同形不同码的文本，先用 correct 归一；
    # 归一后变化的词形是编码问题而非误拼，单独标记，不进测试集主体。
    lookalike: dict[str, str] = {}
    for i in range(0, len(pool), 400):
        batch = pool[i : i + 400]
        out = subprocess.run([args.bin, "correct", "-t", " ".join(batch)], capture_output=True, text=True).stdout
        fixed = out.strip().split()
        if len(fixed) == len(batch):
            for w, fw in zip(batch, fixed):
                if fw != w:
                    lookalike[w] = fw
    # 管线综合判定（词表 ∪ 形态）：valid 的词形不是误拼候选，除非有高比例分写不一致
    import json
    status: dict[str, str] = {}
    for i in range(0, len(pool), 600):
        batch = pool[i : i + 600]
        out = subprocess.run([args.bin, "check", "-t", " ".join(batch)], capture_output=True, text=True).stdout
        try:
            for item in json.loads(out):
                status[item["raw"]] = item["status"]
        except json.JSONDecodeError:
            pass
    rows = []
    for i in range(0, len(pool), 800):
        batch = pool[i : i + 800]
        out = subprocess.run([args.bin, "morph-candidates", "--top", "3", *batch], capture_output=True, text=True).stdout
        cur = None
        info: dict[str, tuple[str, list]] = {}
        for line in out.splitlines():
            if not line.startswith("  "):
                w, st, _ = line.split("\t")
                cur = w
                info[w] = (st, [])
            else:
                parts = line.strip().split("\t")
                info[cur][1].append((parts[0], parts[1].replace("cost=", "")))
        for w in batch:
            st, cands = info.get(w, ("?", []))
            src = []
            if w in lookalike:
                src.append("lookalike→" + lookalike[w])
            if w in incons and sum(incons[w].values()) >= 0.2 * max(freq[w], 1):
                src.append("inconsistent:" + ",".join(f"{s}×{c}" for s, c in incons[w].most_common(3)))
            pipeline = status.get(w, "")
            if st == "rejected" and not pipeline.startswith("valid"):
                src.append("rejected")
            elif st == "rejected" and pipeline == "orthographic_mismatch":
                src.append("lookalike(iy)")
            # 词表/形态都接受且无高比例不一致的词形不是误拼候选
            if not src:
                continue
            prop = cands[0][0] if cands else ""
            cost = cands[0][1] if cands else ""
            # 只保留有纠正候选、或被拒绝的
            if not prop and st != "rejected":
                continue
            rows.append((w, prop, cost, len(shards.get(w, ())), freq[w], ";".join(src), " | ".join(f"{c}({k})" for c, k in cands)))
    rows.sort(key=lambda r: (-r[3], -r[4]))
    rows = rows[: args.limit]
    with open(args.out, "w", encoding="utf-8") as f:
        f.write("wrong\tproposed\tcost\tshards\ttokens\tsource\tcandidates\tverdict\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\t\n")
    print(f"pool={len(pool)} rows={len(rows)} → {args.out}")


if __name__ == "__main__":
    main()
