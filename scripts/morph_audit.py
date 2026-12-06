#!/usr/bin/env python3
"""显性词缀表与语料归纳结果的双向审计。

显性表（data/morph/suffixes.tsv）是对照语法标准逐条核对的有限集合；
语料归纳（scripts/morph_induce.py 的输出目录）给出实际分布。
本脚本输出两个差集：
  rule_only.tsv     规则有、语料里支持度低于阈值的词缀（需确认是否书面语/罕用）
  corpus_only.tsv   语料支持度高、显性表没有的词缀（候选隐性规则，需人工核对）
  attested.tsv      两边都有的词缀及其语料支持度（覆盖率证据）

用法:
  python3 scripts/morph_audit.py --rules data/morph/suffixes.tsv --induced /tmp/morph --out /tmp/morph/audit
"""
from __future__ import annotations

import argparse
import collections
import csv
import os

FOLD = {"ᠡ": "ᠠ", "ᠣ": "ᠤ", "ᠥ": "ᠤ", "ᠦ": "ᠤ", "ᠶ": "ᠢ"}


def fold(s: str) -> str:
    return "".join(FOLD.get(c, c) for c in s)


def letters_only(s: str) -> str:
    return "".join(c for c in s if 0x1820 <= ord(c) <= 0x1878)


def load_rules(path: str) -> dict[str, list[dict]]:
    """返回 折叠形式 -> 规则行列表 的映射；同形词缀（如 ᠯᠠ）保留全部义项。"""
    out: dict[str, list[dict]] = collections.defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            forms = [row.get("masculine", ""), row.get("feminine", "")]
            for alt in row.get("allomorphs", "").split(","):
                forms.append(alt.split("(")[0])
            for form in forms:
                raw = form.strip()
                form = letters_only(raw)
                if form and row not in out[fold(form)]:
                    out[fold(form)].append(row)
                # 带 MVS 的词尾元音在旧规范语料里被当作分写片段，登记去掉该元音的形式
                if "\u180e" in raw:
                    head = letters_only(raw.split("\u180e")[0])
                    if head and row not in out[fold(head)]:
                        out[fold(head)].append(row)
    return dict(out)


def derivable(form: str, rules: dict[str, list[dict]], prev: dict | None = None, depth: int = 0) -> list[str] | None:
    """能否由规则词缀串接而成，受接续表与连接元音约束；返回分解链或 None。

    开头的 ᠠ/ᠢ/ᠤ 既可能是连接元音，也可能是词干末元音（签名法无法区分），
    因此链首允许任意元音，链中只允许带 connect 属性的词缀前出现 ᠠ/ᠤ。"""
    if not form:
        return []
    if depth >= 4:
        return None
    allowed = None
    if prev is not None:
        allowed = {c.strip() for c in prev.get("followed_by", "").split(",") if c.strip()}
        if "none" in allowed:
            return None
    lead_vowels = "ᠠᠢᠤ" if prev is None else "ᠠᠤ"
    for with_vowel in (False, True):
        body = form
        if with_vowel:
            if not (form[0] in lead_vowels and len(form) > 1):
                continue
            body = form[1:]
        for k in range(len(body), 0, -1):
            for row in rules.get(body[:k], ()):
                if allowed is not None and row["category"] not in allowed:
                    continue
                if with_vowel and prev is not None and row.get("connect", "no") == "no":
                    continue
                rest = derivable(body[k:], rules, row, depth + 1)
                if rest is not None:
                    return [row["id"]] + rest
    return None


def load_induced(induced_dir: str) -> tuple[dict[str, dict], dict[str, int]]:
    inv: dict[str, dict] = {}
    with open(os.path.join(induced_dir, "suffix_inventory.tsv"), encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            inv[row["suffix"]] = row
    detached: dict[str, int] = {}
    with open(os.path.join(induced_dir, "detached.tsv"), encoding="utf-8") as f:
        next(f)
        for line in f:
            s, c = line.rstrip("\n").split("\t")
            detached[fold(s)] = detached.get(fold(s), 0) + int(c)
    return inv, detached


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules", required=True)
    ap.add_argument("--induced", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-stems", type=int, default=100, help="语料支持度阈值（词干数）")
    ap.add_argument("--min-detached", type=int, default=500)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    rules = load_rules(args.rules)
    inv, detached = load_induced(args.induced)

    attested, rule_only, corpus_only = [], [], []
    for form, rows in rules.items():
        n_bound = int(inv[form]["n_stems"]) if form in inv else 0
        n_det = detached.get(form, 0)
        for row in rows:
            rec = (row["id"], row["category"], row["position"], form, n_bound, n_det)
            if n_bound >= 20 or n_det >= 50:
                attested.append(rec)
            else:
                rule_only.append(rec)
    derived = []
    for form, row in inv.items():
        if form in rules:
            continue
        if int(row["n_stems"]) >= args.min_stems and float(row["coherence"]) >= 0.8 and len(form) >= 2:
            rec = (form, row["position"], row["n_stems"], row["coherence"],
                   row["verbal_stem_frac"], row["result_verbal_frac"], row["connect_variant"])
            chain = derivable(form, rules)
            if chain:
                derived.append(rec + ("+".join(chain),))
            else:
                corpus_only.append(rec)
    for form, c in detached.items():
        if form not in rules and c >= args.min_detached and len(form) >= 2:
            chain = derivable(form, rules)
            rec = (form, "detached", str(c), "", "", "", "")
            if chain:
                derived.append(rec + ("+".join(chain),))
            else:
                corpus_only.append(rec)

    def dump(name: str, header: list[str], rows: list) -> None:
        with open(os.path.join(args.out, name), "w", encoding="utf-8") as f:
            f.write("\t".join(header) + "\n")
            for r in rows:
                f.write("\t".join(str(x) for x in r) + "\n")

    dump("attested.tsv", ["id", "category", "position", "form", "n_stems_bound", "n_detached"],
         sorted(attested, key=lambda r: -(r[4] + r[5])))
    dump("rule_only.tsv", ["id", "category", "position", "form", "n_stems_bound", "n_detached"], rule_only)
    dump("derived.tsv", ["form", "position", "support", "coherence", "verbal_stem_frac",
                         "result_verbal_frac", "connect_variant", "chain"],
         sorted(derived, key=lambda r: -int(r[2])))
    dump("corpus_only.tsv", ["form", "position", "support", "coherence", "verbal_stem_frac",
                             "result_verbal_frac", "connect_variant"],
         sorted(corpus_only, key=lambda r: -int(r[2])))

    by_cat = collections.Counter(r[1] for r in attested)
    by_cat_rule = collections.Counter(r["category"] for rows in rules.values() for r in rows)
    print(f"rules={len(rules)} attested={len(attested)} rule_only={len(rule_only)} "
          f"derived={len(derived)} corpus_only={len(corpus_only)}")
    for cat, n in sorted(by_cat_rule.items()):
        print(f"  {cat:28s} rule {n:4d}  attested {by_cat.get(cat, 0):4d}")


if __name__ == "__main__":
    main()
