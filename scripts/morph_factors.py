#!/usr/bin/env python3
"""从语料里挖掘并验证形态层面的隐性因子。

显性规则告诉我们"有哪些词缀、怎么接"；这里回答规则没写或写得笼统的条件选择：
  harmony    各词缀的阴阳形式是否服从"词干最后一个定类元音"，不服从的找条件
  connect    连接元音何时出现、取 ᠠ/ᠡ 还是 ᠤ/ᠦ
  allomorph  ᠵᠤ/ᠴᠤ、ᠳᠤ/ᠲᠤ、ᠤᠨ/ᠤ/ᠶᠢᠨ 等按前字母的选择
  velar      词缀里的 ᠭ 在何种前字母后写作 ᠬ
  hidden_n   既以元音收尾又以 ᠨ 收尾出现的词干（隐 n 词典）
  plural     复数词缀按词干末字母的选择

发现集与验证集分别统计，同一条件下主导选项一致且两边都达到阈值才算验证通过。

用法:
  python3 scripts/morph_factors.py --discover /tmp/morph/A --validate /tmp/morph/B --rules data/morph/suffixes.tsv --out /tmp/morph/factors
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import os

BACK = set("ᠠᠣᠤ")
FRONT = set("ᠡᠥᠦ")
VOWELS = BACK | FRONT | {"ᠢ"}
CONNECT_V = set("ᠠᠡᠤᠦ")


def letters_only(s: str) -> str:
    return "".join(c for c in s if 0x1820 <= ord(c) <= 0x1878)


def prefix_class(prefix: str) -> str:
    for ch in reversed(prefix):
        if ch in BACK:
            return "back"
        if ch in FRONT:
            return "front"
    return "neutral"


def form_gender(form: str) -> str:
    return prefix_class(form)


def load_rules(path: str):
    rows = list(csv.DictReader(open(path, encoding="utf-8", newline=""), delimiter="\t"))
    return rows


def load_types(d: str):
    out = []
    with open(os.path.join(d, "types.tsv"), encoding="utf-8") as f:
        for line in f:
            p = line.rstrip("\n").split("\t")
            if len(p) >= 2:
                out.append((p[0], int(p[1])))
    return out


def load_head_suffix(d: str):
    out = []
    path = os.path.join(d, "head_suffix.tsv")
    if not os.path.exists(path):
        return out
    with open(path, encoding="utf-8") as f:
        next(f)
        for line in f:
            h, s, c = line.rstrip("\n").split("\t")
            out.append((h, s, int(c)))
    return out


class Split:
    def __init__(self, d: str, rules):
        self.dir = d
        self.types = load_types(d)
        self.head_suffix = load_head_suffix(d)
        self.rules = rules
        self.segs = self.load_segs()
        self.tables: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)

    # 通用：tables[factor][(condition, outcome)] += count

    def load_segs(self):
        """读取 EM 选出的切分：词形、词干、词次、分段列表 [(rule_id, start, flags)]。"""
        path = os.path.join(self.dir, "em", "segmentations.tsv")
        out = []
        if not os.path.exists(path):
            return out
        with open(path, encoding="utf-8") as f:
            for line in f:
                p = line.rstrip("\n").split("\t")
                if len(p) < 4 or not p[3]:
                    continue
                segs = []
                for item in p[3].split(";"):
                    rid, start, flags = item.split(":")
                    segs.append((rid, int(start), flags))
                out.append((p[0], p[1], int(p[2]), segs))
        return out

    def scan_harmony(self):
        """每个阴阳成对的词缀：按真实切分看前接材料定类 × 实际取形。"""
        by_id = {r["id"]: r for r in self.rules}
        for w, stem, c, segs in self.segs:
            for i, (rid, start, flags) in enumerate(segs):
                r = by_id.get(rid)
                if r is None:
                    continue
                m, f = letters_only(r["masculine"]), letters_only(r["feminine"])
                if not m or not f or m == f:
                    continue
                end = segs[i + 1][1] if i + 1 < len(segs) else len(w)
                body = w[start + (1 if "V" in flags else 0):end]
                g = "back" if body == m else "front" if body == f else None
                if g is None:
                    continue
                pre = w[:start]
                cls = prefix_class(pre)
                self.tables["harmony"][(f"{rid}|{cls}", g)] += c
                self.tables["harmony_ctx"][(f"{rid}|{cls}|{pre[-3:]}", g)] += c

    def scan_connect(self):
        """辅音收尾词干 + connect 词缀：连接元音是否出现、取哪个元音（按词干末辅音与定类）。"""
        by_id = {r["id"]: r for r in self.rules}
        for w, stem, c, segs in self.segs:
            rid, start, flags = segs[0]
            r = by_id.get(rid)
            if r is None or r["connect"] not in ("yes", "optional"):
                continue
            if "N" in flags or "G" in flags:
                continue
            last = stem[-1]
            if last in VOWELS:
                continue
            if "V" in flags:
                v = w[start]
                self.tables["connect_presence"][(f"{rid}|{last}", "vowel")] += c
                self.tables["connect_vowel"][(f"{rid}|{prefix_class(stem)}|{last}", v)] += c
                # 唇音吸引：词干最后一个元音是否圆唇
                lastv = next((ch for ch in reversed(stem) if ch in VOWELS), "")
                self.tables["connect_vowel_labial"][(f"{prefix_class(stem)}|{'round' if lastv in 'ᠣᠤᠥᠦ' else 'flat'}", v)] += c
            else:
                self.tables["connect_presence"][(f"{rid}|{last}", "none")] += c

    def scan_bound_allomorph(self):
        """ᠵᠤ/ᠴᠤ、ᠵᠠᠢ/ᠴᠠᠢ 等按前一字母的选择（真实切分）。"""
        groups = {"cvb_ju_cu": {"cvb_ju": "j", "cvb_cu": "c"}, "fin_jai_cai": {"fin_jai": "j"}}
        for w, stem, c, segs in self.segs:
            for i, (rid, start, flags) in enumerate(segs):
                if rid in ("cvb_ju", "cvb_cu"):
                    self.tables["cvb_ju_cu"][(w[start - 1], w[start])] += c
                if rid == "fin_jai":
                    self.tables["fin_jai_cai"][(w[start - 1], w[start])] += c
                if rid in ("dat_du", "dat_tu") and "G" in flags:
                    self.tables["glued_dat"][(w[start - 1], w[start])] += c

    def scan_allomorph(self):
        """ᠵᠤ/ᠴᠤ 类绑定变体与分写格变体按前字母的选择。"""
        det_sets = {
            "dat_du_tu": {"ᠳᠤ": "d", "ᠳᠦ": "d", "ᠲᠤ": "t", "ᠲᠦ": "t", "ᠳᠤᠷ": "d", "ᠳᠦᠷ": "d", "ᠲᠤᠷ": "t", "ᠲᠦᠷ": "t"},
            "gen": {"ᠤᠨ": "un", "ᠦᠨ": "un", "ᠤ": "u", "ᠦ": "u", "ᠶᠢᠨ": "yin"},
            "acc": {"ᠢ": "i", "ᠶᠢ": "yi"},
            "ins": {"ᠪᠠᠷ": "bar", "ᠪᠡᠷ": "bar", "ᠢᠶᠠᠷ": "iyar", "ᠢᠶᠡᠷ": "iyar"},
            "refl": {"ᠪᠠᠨ": "ban", "ᠪᠡᠨ": "ban", "ᠢᠶᠠᠨ": "iyan", "ᠢᠶᠡᠨ": "iyan"},
            "refl_dat": {"ᠳᠠᠭᠠᠨ": "d", "ᠳᠡᠭᠡᠨ": "d", "ᠲᠠᠭᠠᠨ": "t", "ᠲᠡᠬᠡᠨ": "t", "ᠲᠡᠭᠡᠨ": "t"},
            "plural": {"ᠨᠠᠷ": "nar", "ᠨᠡᠷ": "nar", "ᠨᠤᠭᠤᠳ": "nugud", "ᠨᠦᠭᠦᠳ": "nugud", "ᠤᠳ": "ud", "ᠦᠳ": "ud"},
        }
        for h, s, c in self.head_suffix:
            if not h:
                continue
            last = h[-1]
            for name, m in det_sets.items():
                if s in m:
                    self.tables[name][(last, m[s])] += c

    def scan_velar(self):
        """分写词缀里 ᠭ↔ᠬ 的写法按前字母统计（ᠲᠡᠬᠡᠨ 一类）。"""
        for h, s, c in self.head_suffix:
            if "ᠭ" in s or "ᠬ" in s:
                key = s.replace("ᠬ", "ᠭ")
                if key in ("ᠳᠠᠭᠠᠨ", "ᠳᠡᠭᠡᠨ", "ᠲᠠᠭᠠᠨ", "ᠲᠡᠭᠡᠨ", "ᠠᠴᠠᠭᠠᠨ", "ᠡᠴᠡᠭᠡᠨ", "ᠳᠠᠭᠢ", "ᠳᠡᠭᠢ", "ᠲᠠᠭᠢ", "ᠲᠡᠭᠢ"):
                    self.tables["velar"][(key, "q" if "ᠬ" in s else "g")] += c
        # 绑定词缀：ᠭᠰᠠᠨ/ᠬᠰᠠᠨ、ᠭᠠᠳ/ᠬᠠᠳ、ᠭᠴᠢ/ᠬᠴᠢ 按前字母
        for w, c in self.types:
            for g_form, q_form in (("ᠭᠰᠠᠨ", "ᠬᠰᠠᠨ"), ("ᠭᠰᠡᠨ", "ᠬᠰᠡᠨ"), ("ᠭᠠᠳ", "ᠬᠠᠳ"), ("ᠭᠡᠳ", "ᠬᠡᠳ"), ("ᠭᠴᠢ", "ᠬᠴᠢ")):
                for form, tag in ((g_form, "g"), (q_form, "q")):
                    if w.endswith(form) and len(w) - len(form) >= 2:
                        self.tables["velar_bound"][(f"{g_form}|{w[-len(form) - 1]}", tag)] += c

    def scan_hidden_n(self):
        """隐 n：同一词干既有元音收尾形式（接 ᠶᠢᠨ/ᠶᠢ/ᠪᠠᠷ）又有 ᠨ 收尾形式（接 ᠤ/ᠢ/ᠢᠶᠠᠷ）。"""
        by_head = collections.defaultdict(collections.Counter)
        for h, s, c in self.head_suffix:
            by_head[h][s] += c
        vowel_final = {h for h in by_head if h and h[-1] in VOWELS}
        for h in vowel_final:
            hn = h + "ᠨ"
            if hn in by_head:
                a = sum(by_head[h].values())
                b = sum(by_head[hn].values())
                self.tables["hidden_n"][(h, "pair")] += min(a, b)
                self.tables["hidden_n_ratio"][(h, "n")] += b
                self.tables["hidden_n_ratio"][(h, "bare")] += a

    def run(self):
        self.scan_harmony()
        self.scan_connect()
        self.scan_bound_allomorph()
        self.scan_allomorph()
        self.scan_velar()
        self.scan_hidden_n()
        return self.tables


def dominant(counter_rows: dict[str, int]):
    total = sum(counter_rows.values())
    if total == 0:
        return None, 0, 0.0
    out, n = max(counter_rows.items(), key=lambda kv: kv[1])
    return out, total, n / total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--discover", required=True)
    ap.add_argument("--validate", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-n", type=int, default=100)
    ap.add_argument("--min-rate", type=float, default=0.95)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    rules = load_rules(args.rules)
    A = Split(args.discover, rules).run()
    B = Split(args.validate, rules).run()

    # 条件 → 结果分布，按因子逐条比较
    rows = []
    for factor in sorted(set(A) | set(B)):
        if factor in ("harmony_ctx", "hidden_n", "hidden_n_ratio"):
            continue
        conds = {k[0] for k in A[factor]} | {k[0] for k in B[factor]}
        for cond in sorted(conds):
            da = {k[1]: v for k, v in A[factor].items() if k[0] == cond}
            db = {k[1]: v for k, v in B[factor].items() if k[0] == cond}
            oa, na, ra = dominant(da)
            ob, nb, rb = dominant(db)
            if na < args.min_n and nb < args.min_n:
                continue
            if oa == ob and ra >= args.min_rate and rb >= args.min_rate and na >= args.min_n and nb >= args.min_n:
                status = "validated"
            elif oa == ob and min(ra, rb) >= 0.8:
                status = "tendency"
            elif oa != ob:
                status = "conflict"
            else:
                status = "mixed"
            rows.append((factor, cond, oa, na, f"{ra:.3f}", ob, nb, f"{rb:.3f}", status,
                         json.dumps(da, ensure_ascii=False), json.dumps(db, ensure_ascii=False)))
    with open(os.path.join(args.out, "factors.tsv"), "w", encoding="utf-8") as f:
        f.write("factor\tcondition\tA_dominant\tA_n\tA_rate\tB_dominant\tB_n\tB_rate\tstatus\tA_dist\tB_dist\n")
        for r in rows:
            f.write("\t".join(str(x) for x in r) + "\n")

    # 和谐例外的条件定位：主导不是"同类"的 (rid|class) 里，按前三字母找出稳定的例外上下文
    with open(os.path.join(args.out, "harmony_exceptions.tsv"), "w", encoding="utf-8") as f:
        f.write("rule|class\tcontext\tA_front\tA_back\tB_front\tB_back\n")
        anomalies = set()
        for (cond, out), v in A["harmony"].items():
            rid, cls = cond.split("|")
            if cls in ("back", "front") and out != cls:
                tot = sum(x for (c2, _), x in A["harmony"].items() if c2 == cond)
                if tot >= args.min_n and v / tot >= 0.05:
                    anomalies.add(cond)
        for cond in sorted(anomalies):
            ctxs = collections.defaultdict(lambda: [0, 0, 0, 0])
            for (c3, out), v in A["harmony_ctx"].items():
                r, cls, ctx = c3.split("|")
                if f"{r}|{cls}" == cond:
                    ctxs[ctx][0 if out == "front" else 1] += v
            for (c3, out), v in B["harmony_ctx"].items():
                r, cls, ctx = c3.split("|")
                if f"{r}|{cls}" == cond:
                    ctxs[ctx][2 if out == "front" else 3] += v
            for ctx, (af, ab, bf, bb) in sorted(ctxs.items(), key=lambda kv: -sum(kv[1]))[:12]:
                f.write(f"{cond}\t{ctx}\t{af}\t{ab}\t{bf}\t{bb}\n")

    # 隐 n 词典：两边都成对出现的词干
    with open(os.path.join(args.out, "hidden_n.tsv"), "w", encoding="utf-8") as f:
        f.write("stem\tA_pair\tB_pair\tA_n_share\tB_n_share\tstatus\n")
        heads = {k[0] for k in A["hidden_n"]} | {k[0] for k in B["hidden_n"]}
        n_both = 0
        for h in sorted(heads, key=lambda x: -(A["hidden_n"].get((x, "pair"), 0) + B["hidden_n"].get((x, "pair"), 0))):
            pa = A["hidden_n"].get((h, "pair"), 0)
            pb = B["hidden_n"].get((h, "pair"), 0)
            ra = A["hidden_n_ratio"].get((h, "n"), 0) / max(1, A["hidden_n_ratio"].get((h, "n"), 0) + A["hidden_n_ratio"].get((h, "bare"), 0))
            rb = B["hidden_n_ratio"].get((h, "n"), 0) / max(1, B["hidden_n_ratio"].get((h, "n"), 0) + B["hidden_n_ratio"].get((h, "bare"), 0))
            status = "both" if pa >= 5 and pb >= 5 else "one"
            n_both += status == "both"
            f.write(f"{h}\t{pa}\t{pb}\t{ra:.2f}\t{rb:.2f}\t{status}\n")

    stat = collections.Counter(r[8] for r in rows)
    print(f"conditions={len(rows)} {dict(stat)} hidden_n_both={n_both}")


if __name__ == "__main__":
    main()
