"""Rewrite the text of JSONL documents to the standard spellings of decidable look-alike classes.

Each unit whose class is decidable (see ``classes``) gets the class's standard spelling; separators, edge
punctuation and everything else in the text stay byte-identical.  Each source file is written to
``--out-dir`` under its own name through a ``.part`` file that is renamed when complete, followed by
``SHA256SUMS`` and ``report.json`` with per-file counts.
"""

import argparse
import hashlib
import json
from pathlib import Path

from .classes import FOLD, GROUP, SEPARATORS, core


def standardize(text, standard, counts):
    """Return the text with decidable units respelled; adds to ``words_changed`` and ``letters_changed``."""
    parts = SEPARATORS.split(text)
    for index in range(0, len(parts), 2):
        word = core(parts[index])
        if word and GROUP & set(word):
            target = standard.get(word.translate(FOLD))
            if target is not None and target != word:
                parts[index] = parts[index].replace(word, target, 1)
                counts["words_changed"] += 1
                counts["letters_changed"] += sum(a != b for a, b in zip(word, target))
    return "".join(parts)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Rewrite JSONL text to standard spellings.")
    ap.add_argument("--standard", required=True, help="table written by mn_orthography.classes")
    ap.add_argument("--src", nargs="+", required=True, help="JSONL files with a text field")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)
    with open(args.standard, encoding="utf-8") as reader:
        standard = json.load(reader)["standard"]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report, sums = {}, []
    for src in map(Path, args.src):
        counts = {"docs": 0, "words_changed": 0, "letters_changed": 0}
        part = args.out_dir / (src.name + ".part")
        digest = hashlib.sha256()
        with src.open(encoding="utf-8") as reader, part.open("w", encoding="utf-8", newline="\n") as writer:
            for line in reader:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["text"] = standardize(row["text"], standard, counts)
                data = json.dumps(row, ensure_ascii=False) + "\n"
                writer.write(data)
                digest.update(data.encode("utf-8"))
                counts["docs"] += 1
        part.replace(args.out_dir / src.name)
        sums.append(f"{digest.hexdigest()}  {src.name}")
        report[src.name] = counts
        print(src.name, json.dumps(counts), flush=True)
    (args.out_dir / "SHA256SUMS").write_text("\n".join(sums) + "\n", encoding="utf-8")
    (args.out_dir / "report.json").write_text(json.dumps(
        {"source": [str(s) for s in args.src], "standard": args.standard, "files": report},
        ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
