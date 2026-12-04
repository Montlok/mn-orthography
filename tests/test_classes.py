import json

from helpers import mn, write_jsonl

from mn_orthography.classes import FOLD, SEPARATORS, build, core, main, units


def test_units_split_at_separators_and_rejoin_exactly():
    text = mn(" qol-a  mori_du\tüge\u00a0«nom_un»,_ \n")
    parts = SEPARATORS.split(text)
    assert "".join(parts) == text
    assert parts[1::2] == [" ", mn("-"), "  ", mn("_"), "\t", "\u00a0", mn("_"), mn("_ \n")]
    assert units(text) == [mn(w) for w in ["qol", "a", "mori", "du", "üge", "«nom", "un»,"]]
    assert [core(t) for t in units(text)] == [mn(w) for w in ["qol", "a", "mori", "du", "üge", "nom", "un"]]


def test_core_strips_only_edges_and_fold_maps_u_to_o():
    assert core(mn("«qo1ni»,")) == mn("qo1ni")
    assert core(mn("quni") + "\u180b") == mn("quni")
    assert core("«»") == ""
    assert mn("oöuü").translate(FOLD) == mn("oöoö")


def write_corpus(tmp_path):
    first, second = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(first, [{"text": mn("«" + " ".join(["qoni"] * 20) + "».")},
                        {"text": mn(", ".join(["mori"] * 10))}])
    write_jsonl(second, [{"text": mn("_".join(["mori"] * 9 + ["muri"]))},
                         {"text": mn(" ".join(["usu"] * 18 + ["osu"] * 2))},
                         {"text": mn("\n".join(["üge"] * 19))},
                         {"text": mn("ara qar-a ara")}])
    return [first, second]


def test_build_decides_classes_by_count_and_share(tmp_path):
    paths = write_corpus(tmp_path)
    standard, classes = build(paths, min_count=20, share=0.95)
    # qoni: 20 of 20; mori: 19 of 20 = 0.95; usu: 18 of 20 = 0.9; üge: 19 occurrences.
    assert standard == {mn("qoni"): mn("qoni"), mn("mori"): mn("mori")}
    assert {key: dict(spellings) for key, spellings in classes.items()} == {
        mn("qoni"): {mn("qoni"): 20},
        mn("mori"): {mn("mori"): 19, mn("muri"): 1},
        mn("oso"): {mn("usu"): 18, mn("osu"): 2},
        mn("öge"): {mn("üge"): 19},
    }
    standard, _ = build(paths, min_count=19, share=0.9)
    assert standard[mn("oso")] == mn("usu")
    assert standard[mn("öge")] == mn("üge")


def test_cli_writes_table_and_prints_coverage(tmp_path, capsys):
    paths = write_corpus(tmp_path)
    out = tmp_path / "standard.json"
    main(["--text", *map(str, paths), "--out", str(out)])
    assert json.loads(out.read_text(encoding="utf-8")) == {
        "min_count": 20, "share": 0.95, "standard": {mn("qoni"): mn("qoni"), mn("mori"): mn("mori")}}
    assert json.loads(capsys.readouterr().out) == {
        "classes": 4, "classes_with_several_spellings": 2, "decidable_classes": 2,
        "word_tokens": 79, "word_tokens_in_decidable_classes": round(40 / 79, 4)}
