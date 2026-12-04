import hashlib
import json

from helpers import mn, write_jsonl

from mn_orthography import classes, standardize

STANDARD = {mn(key): mn(value) for key, value in [
    ("qoni", "qoni"), ("mori", "mori"), ("qol", "qol"), ("oron", "oron"), ("on", "un"), ("öge", "üge")]}


def test_only_decidable_units_change_and_every_other_byte_stays():
    text = mn(" «muri», qul-a\tnom_on  urun üge öge\u00a0quni\u180b usu ara\n")
    expected = mn(" «mori», qol-a\tnom_un  oron üge üge\u00a0qoni\u180b usu ara\n")
    counts = {"words_changed": 0, "letters_changed": 0}
    assert standardize.standardize(text, STANDARD, counts) == expected
    assert counts == {"words_changed": 6, "letters_changed": 7}


def test_text_without_decidable_units_is_unchanged():
    text = mn("_usu nom-a «ara»\t\n")
    counts = {"words_changed": 0, "letters_changed": 0}
    assert standardize.standardize(text, STANDARD, counts) == text
    assert counts == {"words_changed": 0, "letters_changed": 0}


def test_cli_writes_files_checksums_and_report(tmp_path, capsys):
    corpus = tmp_path / "corpus.jsonl"
    write_jsonl(corpus, [{"text": mn(" ".join(["qoni"] * 20 + ["usu"] * 18 + ["osu"] * 2 + ["üge"] * 19))}])
    table = tmp_path / "standard.json"
    classes.main(["--text", str(corpus), "--out", str(table)])
    src = tmp_path / "src"
    src.mkdir()
    rows = [{"id": 1, "text": mn("quni osu_üge öge"), "meta": {"source": "x"}}, {"id": 2, "text": "ascii only"}]
    (src / "a.jsonl").write_text(
        json.dumps(rows[0], ensure_ascii=False) + "\n\n" + json.dumps(rows[1]) + "\n", encoding="utf-8")
    write_jsonl(src / "b.jsonl", [{"id": 3, "text": mn("qoni")}])
    capsys.readouterr()

    out = tmp_path / "out"
    sources = [str(src / "a.jsonl"), str(src / "b.jsonl")]
    standardize.main(["--standard", str(table), "--src", *sources, "--out-dir", str(out)])

    # Only quni is decidable here: usu/osu fail the share, üge/öge the count.
    expected = [dict(rows[0], text=mn("qoni osu_üge öge")), rows[1]]
    assert (out / "a.jsonl").read_text(encoding="utf-8") == "".join(
        json.dumps(row, ensure_ascii=False) + "\n" for row in expected)
    assert (out / "b.jsonl").read_text(encoding="utf-8") == (src / "b.jsonl").read_text(encoding="utf-8")
    assert sorted(p.name for p in out.iterdir()) == ["SHA256SUMS", "a.jsonl", "b.jsonl", "report.json"]
    assert (out / "SHA256SUMS").read_text(encoding="utf-8").splitlines() == [
        f"{hashlib.sha256((out / name).read_bytes()).hexdigest()}  {name}" for name in ("a.jsonl", "b.jsonl")]
    files = {"a.jsonl": {"docs": 2, "words_changed": 1, "letters_changed": 1},
             "b.jsonl": {"docs": 1, "words_changed": 0, "letters_changed": 0}}
    assert json.loads((out / "report.json").read_text(encoding="utf-8")) == {
        "source": sources, "standard": str(table), "files": files}
    assert capsys.readouterr().out.splitlines() == [f"{name} {json.dumps(c)}" for name, c in files.items()]
