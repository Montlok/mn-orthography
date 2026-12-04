"""Reference-free look-alike misuse rate (同字异码率) against a standard table.

In units of decidable classes (see ``classes``), each o/u or ö/ü letter that differs from the class's
standard spelling counts once; rates are per 100 Mongolian letters of the whole text.  Needs no reference,
so it applies to OCR output, references and generated text alike.
"""

import argparse
import collections
import json

from .classes import FOLD, GROUP, core, units
from .rate import KIND, is_letter


def score(texts, standard):
    """Misuse counts and rates of ``texts``; ``direction`` keys are ``standard letter>written letter``."""
    c = collections.Counter()
    for text in texts:
        for token in units(text):
            c["letters"] += sum(map(is_letter, token))
            word = core(token)
            if not GROUP & set(word):
                continue
            occurrences = [ch for ch in word if ch in GROUP]
            target = standard.get(word.translate(FOLD))
            if target is None:
                c["undecided"] += len(occurrences)
                continue
            c["decided"] += len(occurrences)
            for got, want in zip(word, target):
                if got != want:
                    c[f"mis_{KIND[want]}"] += 1
                    c[f"{want}>{got}"] += 1
    letters = max(1, c["letters"])
    return {"letters": c["letters"],
            "rate_per_100_letters": round(100 * (c["mis_ou"] + c["mis_oeue"]) / letters, 4),
            "ou_per_100_letters": round(100 * c["mis_ou"] / letters, 4),
            "oeue_per_100_letters": round(100 * c["mis_oeue"] / letters, 4),
            "misused": c["mis_ou"] + c["mis_oeue"],
            "decided_share": round(c["decided"] / max(1, c["decided"] + c["undecided"]), 4),
            "direction": {k: v for k, v in c.items() if ">" in k}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="Look-alike misuse rate against a standard table.")
    ap.add_argument("--standard", required=True, help="table written by mn_orthography.classes")
    ap.add_argument("--text", nargs="+", required=True, help="name=path:field of a JSONL file")
    args = ap.parse_args(argv)
    with open(args.standard, encoding="utf-8") as reader:
        standard = json.load(reader)["standard"]
    for spec in args.text:
        name, rest = spec.split("=", 1)
        path, field = rest.rsplit(":", 1)
        with open(path, encoding="utf-8") as reader:
            texts = [row.get(field) or "" for row in map(json.loads, reader)]
        print(json.dumps({"name": name, "texts": len(texts), **score(texts, standard)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
