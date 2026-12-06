#!/usr/bin/env python3
"""按字形骨架聚类，用范式证据选正字。

一个机制同时产出：异码/异写归一表、自动误拼金标、复合词标记、切分一致性检查。
判据全部是形式层：分写词缀变体与词尾字母/和谐类是否相容、形态分析是否通过、跨语料一致性。
同簇内各自有独立范式证据的写法都是正字（如 ᠬᠠᠷ᠎ᠠ 与 ᠬᠠᠷᠠ-），不互相归一。

用法:
  python3 scripts/morph_clusters.py --splits /tmp/morph/A /tmp/morph/B /tmp/morph/C /tmp/morph/D --out data/morph
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(__file__))
from morph_induce import suffix_consistent  # noqa: E402

FOLD = {"ᠡ": "ᠠ", "ᠣ": "ᠤ", "ᠥ": "ᠤ", "ᠦ": "ᠤ", "ᠶ": "ᠢ", "ᠬ": "ᠭ", "ᠲ": "ᠳ"}
PAIR_COST = {("ᠠ", "ᠡ"): 0.4, ("ᠤ", "ᠦ"): 0.4, ("ᠣ", "ᠥ"): 0.4, ("ᠤ", "ᠣ"): 0.6, ("ᠦ", "ᠥ"): 0.6,
             ("ᠶ", "ᠢ"): 0.6, ("ᠬ", "ᠭ"): 0.7, ("ᠲ", "ᠳ"): 0.7, ("ᠠ", "ᠨ"): 0.8, ("ᠡ", "ᠨ"): 0.8}


def skeleton(w: str) -> str:
    s = "".join(FOLD.get(c, c) for c in w if 0x1820 <= ord(c) <= 0x1878)
    # 词尾 ᠨ/ᠠ 混淆与隐 n：词尾 ᠨ 折叠掉，让 ᠮᠣᠷᠢ/ᠮᠣᠷᠢᠨ 与 ᠪᠢᠳᠡᠠ/ᠪᠢᠳᠡᠨ 同簇
    if s.endswith("ᠨ") and len(s) > 2:
        s = s[:-1] + "ᠠ"
    return s


def edit_cost(a: str, b: str) -> float:
    """带权编辑距离（字形混淆便宜、其他 2.0），用于簇内把异写指向最近的正字。"""
    n, m = len(a), len(b)
    d = [[0.0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i * 0.8
    for j in range(1, m + 1):
        d[0][j] = j * 0.8
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            x, y = a[i - 1], b[j - 1]
            sub = 0.0 if x == y else PAIR_COST.get((x, y), PAIR_COST.get((y, x), 2.0))
            d[i][j] = min(d[i - 1][j] + 0.8, d[i][j - 1] + 0.8, d[i - 1][j - 1] + sub)
    return d[n][m]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bin", default="target/release/mn-orthography")
    ap.add_argument("--min-count", type=int, default=5)
    args = ap.parse_args()

    freq: collections.Counter = collections.Counter()
    shards: dict[str, set] = collections.defaultdict(set)
    consistent: collections.Counter = collections.Counter()
    inconsistent: collections.Counter = collections.Counter()
    cells: dict[str, set] = collections.defaultdict(set)
    for d in args.splits:
        name = os.path.basename(d.rstrip("/"))
        with open(os.path.join(d, "types.tsv"), encoding="utf-8") as f:
            for line in f:
                w, c, *_ = line.rstrip("\n").split("\t")
                freq[w] += int(c)
                shards[w].add(name)
        with open(os.path.join(d, "head_suffix.tsv"), encoding="utf-8") as f:
            next(f)
            for line in f:
                h, s, c = line.rstrip("\n").split("\t")
                if suffix_consistent(h, s):
                    consistent[h] += int(c)
                    cells[h].add(s)
                else:
                    inconsistent[h] += int(c)

    # 分写词缀形式自身成 token 的不参与聚类
    import csv
    detached_forms: set[str] = set()
    suffix_forms: set[str] = set()
    rules_path = os.path.join(os.path.dirname(__file__), "..", "data", "morph", "suffixes.tsv")
    for r in csv.DictReader(open(rules_path, encoding="utf-8", newline=""), delimiter="\t"):
        for c in [r["masculine"], r["feminine"]] + [a.split("(")[0] for a in r["allomorphs"].split(",")]:
            c = "".join(ch for ch in c if 0x1820 <= ord(ch) <= 0x1878)
            if c:
                suffix_forms.add(c)
                if r["position"] == "detached":
                    detached_forms.add(c)
    words = [w for w, c in freq.items() if c >= args.min_count and len(w) >= 2 and w not in detached_forms]
    clusters: dict[str, list] = collections.defaultdict(list)
    for w in words:
        clusters[skeleton(w)].append(w)
    multi = {k: v for k, v in clusters.items() if len(v) >= 2}
    print(f"words={len(words)} clusters={len(clusters)} multi-member={len(multi)}", file=sys.stderr)

    # 管线判定与最优切分（词表 ∪ 形态）
    need = sorted({w for v in multi.values() for w in v})
    status: dict[str, tuple[str, str]] = {}
    suggested: dict[str, str] = {}
    for i in range(0, len(need), 800):
        batch = need[i : i + 800]
        out = subprocess.run([args.bin, "check", "-t", " ".join(batch)], capture_output=True, text=True).stdout
        try:
            for it in json.loads(out):
                status[it["raw"]] = (it["status"], it.get("analysis") or "")
                suggested[it["raw"]] = it.get("suggested") or it["raw"]
        except json.JSONDecodeError:
            pass
    # 管线已能确定归一的写法（ᠶ/ᠢ、同形码位）先并入其标准形，证据合并
    merged_into: dict[str, str] = {}
    for w, sg in suggested.items():
        if sg != w and status.get(w, ("",))[0] == "orthographic_mismatch":
            merged_into[w] = sg
            freq[sg] += freq[w]
            shards[sg] |= shards[w]
            consistent[sg] += consistent[w]
            inconsistent[sg] += inconsistent[w]
            cells[sg] |= cells[w]
            if sg not in status:
                status[sg] = ("valid_formal", status[w][1])
    for key, members in multi.items():
        new = []
        for w in members:
            t = merged_into.get(w, w)
            if t not in new:
                new.append(t)
        multi[key] = new

    def evidence(w: str) -> tuple[float, bool]:
        """返回 (范式证据强度, 是否形式上成立)。

        成立 = 管线接受（词表 ∪ 形态）且分写词缀相容占多数；强度 = 相容词缀种类数 + 分片数 + 接受加分。
        空格分写语料里相邻独立词会被误计为不相容词缀，因此比例门槛放在 50%，高频相容证据可直接通过。"""
        cons, inc = consistent[w], inconsistent[w]
        st = status.get(w, ("", ""))[0]
        accepted = st.startswith("valid")
        ratio_ok = cons >= 3 and (cons >= 0.5 * (cons + inc) or cons >= 50)
        strength = (len(cells[w]) if ratio_ok else 0) + len(shards[w]) + (2 if accepted else 0)
        # 动词形式等不接分写词缀的词：分写证据总量相对词次很小时，不以它否决
        few = cons + inc < 0.05 * freq[w] + 3
        return strength, accepted and (ratio_ok or few)

    canon_rows, corr_rows, seg_rows = [], [], []
    canonical_set: set[str] = set()
    n_corr = n_unresolved = 0
    for key, members in multi.items():
        members.sort(key=lambda w: -freq[w])
        ev = {w: evidence(w) for w in members}
        canon = [w for w in members if ev[w][1] and ev[w][0] >= 3]
        # 支配规则：比簇首低频 50 倍以上、且与之只差廉价字形编辑的成员，即使词表见过也视为异写
        if canon:
            top = max(canon, key=lambda x: freq[x])
            canon = [w for w in canon if w == top or freq[w] * 50 >= freq[top] or edit_cost(w, top) > 1.5]
        if not canon:
            # 没有达到证据门槛的：取被管线接受且最高频的，置信低
            acc = [w for w in members if status.get(w, ("",))[0].startswith("valid")]
            canon = acc[:1]
        conf = "high" if canon and all(ev[w][0] >= 3 for w in canon) else ("low" if canon else "none")
        canonical_set.update(canon)
        for w in members:
            if w in canon:
                continue
            if not canon:
                n_unresolved += 1
                continue
            tgt = min(canon, key=lambda c: (edit_cost(w, c), -freq[c]))
            cost = edit_cost(w, tgt)
            # 比正字高频 5 倍以上、且管线并未拒绝的写法不反向归一（正字选择证据不足时宁可不动）
            if freq[w] > 5 * freq[tgt] and status.get(w, ("",))[0].startswith("valid"):
                n_unresolved += 1
                continue
            kind = "lookalike" if skeleton(w) == skeleton(tgt) and cost <= 0.7 and len(w) == len(tgt) else "misspelling"
            # 自身也有独立证据的写法不归一（如隐 n 对、ᠬᠠᠷ᠎ᠠ/ᠬᠠᠷᠠ）
            if ev[w][1] and ev[w][0] >= 3:
                kind = "variant"
            corr_rows.append((w, tgt, f"{cost:.1f}", kind, conf, freq[w], len(shards[w]), consistent[w], inconsistent[w], status.get(w, ("",))[0]))
            n_corr += kind == "misspelling"
        canon_rows.append((key, "|".join(canon), "|".join(members), conf))
        # 切分一致性：同簇正字的最优切分词干折叠后应相同
        stems = {skeleton(status.get(w, ("", ""))[1].split("+")[0]) for w in canon if status.get(w, ("", ""))[1]}
        if len(stems) > 1:
            seg_rows.append((key, "|".join(canon), "|".join(status[w][1] for w in canon if w in status)))

    # 复合词：正字能拆成两个词干词典里的名词性词干（各 ≥4 字母、范式 ≥3），第二段不是词缀形式
    import gzip
    lex: dict[str, tuple[str, int]] = {}
    lex_path = os.path.join(os.path.dirname(__file__), "..", "data", "morph", "stems.tsv.gz")
    if os.path.exists(lex_path):
        for line in gzip.open(lex_path, "rt", encoding="utf-8"):
            p = line.rstrip("\n").split("\t")
            lex[p[0]] = (p[1], int(p[2]))
    def nominal_stem(x: str) -> bool:
        k = lex.get(x)
        return bool(k) and k[0] in ("N", "A") and k[1] >= 3 and len(x) >= 4 and x not in suffix_forms
    comp_rows = []
    for w in sorted(canonical_set, key=lambda x: -freq[x]):
        if len(w) < 8:
            continue
        for i in range(4, len(w) - 3):
            a, b = w[:i], w[i:]
            if nominal_stem(a) and nominal_stem(b):
                comp_rows.append((w, a, b, freq[w]))
                break

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "clusters.tsv"), "w", encoding="utf-8") as f:
        f.write("skeleton\tcanonical\tmembers\tconfidence\n")
        for r in canon_rows:
            f.write("\t".join(map(str, r)) + "\n")
    with open(os.path.join(args.out, "normalization.tsv"), "w", encoding="utf-8") as f:
        f.write("form\ttarget\tcost\tkind\tconfidence\ttokens\tshards\tconsistent\tinconsistent\tstatus\n")
        for r in sorted(corr_rows, key=lambda r: (r[3], -r[5])):
            f.write("\t".join(map(str, r)) + "\n")
    with open(os.path.join(args.out, "compounds.tsv"), "w", encoding="utf-8") as f:
        f.write("word\tfirst\tsecond\ttokens\n")
        for r in comp_rows:
            f.write("\t".join(map(str, r)) + "\n")
    with open(os.path.join(args.out, "segmentation_conflicts.tsv"), "w", encoding="utf-8") as f:
        f.write("skeleton\tcanonical\tanalyses\n")
        for r in seg_rows:
            f.write("\t".join(r) + "\n")
    with gzip.open(os.path.join(args.out, "normalization.tsv.gz"), "wt", encoding="utf-8") as f:
        for r in corr_rows:
            if r[3] in ("misspelling", "lookalike") and r[4] == "high" and r[6] >= 2:
                f.write(f"{r[0]}\t{r[1]}\t{r[3][0]}\n")
    kinds = collections.Counter(r[3] for r in corr_rows)
    print(f"canonical={len(canonical_set)} normalization rows={len(corr_rows)} {dict(kinds)} unresolved={n_unresolved} compounds={len(comp_rows)} seg_conflicts={len(seg_rows)}")


if __name__ == "__main__":
    main()
