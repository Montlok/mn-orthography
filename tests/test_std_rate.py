import json

from helpers import O, OE, U, UE, mn, write_jsonl

from mn_orthography.std_rate import main, score

STANDARD = {mn("oso"): mn("usu"), mn("öge"): mn("üge"), mn("qoni"): mn("qoni")}


def test_counts_misuse_in_decidable_units_per_letter_of_the_whole_text():
    texts = [mn("«osu» öge,"), mn("qoni\u180b_quni muri\u00a0ara")]
    # 21 letters; osu (want u, got o), öge (want ü, got ö) and quni (want o, got u) are misused;
    # muri is not in the table, so its u is undecided.
    assert score(texts, STANDARD) == {
        "letters": 21,
        "rate_per_100_letters": round(100 * 3 / 21, 4),
        "ou_per_100_letters": round(100 * 2 / 21, 4),
        "oeue_per_100_letters": round(100 * 1 / 21, 4),
        "misused": 3,
        "decided_share": round(5 / 6, 4),
        "direction": {f"{U}>{O}": 1, f"{O}>{U}": 1, f"{UE}>{OE}": 1},
    }


def test_empty_input_scores_zero():
    assert score([], STANDARD) == {
        "letters": 0, "rate_per_100_letters": 0.0, "ou_per_100_letters": 0.0, "oeue_per_100_letters": 0.0,
        "misused": 0, "decided_share": 0.0, "direction": {}}


def test_cli_reads_the_named_field(tmp_path, capsys):
    table = tmp_path / "standard.json"
    table.write_text(json.dumps({"min_count": 20, "share": 0.95, "standard": STANDARD}, ensure_ascii=False),
                     encoding="utf-8")
    pred = tmp_path / "pred.jsonl"
    write_jsonl(pred, [{"id": 1, "hypothesis": mn("osu öge")}, {"id": 2, "hypothesis": None}, {"id": 3}])
    main(["--standard", str(table), "--text", f"model={pred}:hypothesis"])
    assert json.loads(capsys.readouterr().out) == {
        "name": "model", "texts": 3, "letters": 6,
        "rate_per_100_letters": round(100 * 2 / 6, 4),
        "ou_per_100_letters": round(100 * 1 / 6, 4),
        "oeue_per_100_letters": round(100 * 1 / 6, 4),
        "misused": 2, "decided_share": 1.0,
        "direction": {f"{U}>{O}": 1, f"{UE}>{OE}": 1}}
