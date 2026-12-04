import collections
import json

from helpers import O, OE, U, UE, mn, write_jsonl

from mn_orthography.rate import main, ocr_rates, score_page


def rates(ref, hyp):
    counts = collections.Counter()
    score_page(ref, hyp, counts)
    return ocr_rates(counts)


def test_hand_made_page():
    # Replaced words: qoni>quni and du>do (o/u), üge>öge (ö/ü), mori>mari (o>a, not a pair);
    # the inserted word bayan is not aligned to any reference letter.
    ref = mn("qoni usu_du üge mori ara")
    hyp = mn("quni usu_do öge mari ara bayan")
    assert rates(ref, hyp) == {
        "letters": 19,
        "ou_per_100_letters": round(100 * 2 / 19, 4), "ou_per_occurrence": 0.4,
        "ou_misused": 2, "ou_occurrences": 5,
        "oeue_per_100_letters": round(100 * 1 / 19, 4), "oeue_per_occurrence": 1.0,
        "oeue_misused": 1, "oeue_occurrences": 1,
        "rate_per_100_letters": round(100 * 3 / 19, 4),
        "direction": {f"{O}>{U}": 1, f"{U}>{O}": 1, f"{UE}>{OE}": 1},
    }


def test_spans_of_unequal_word_counts_are_aligned_as_one_string():
    out = rates(mn("qoni usu"), mn("quniusu"))
    assert out["ou_misused"] == 1 and out["ou_occurrences"] == 3
    assert out["direction"] == {f"{O}>{U}": 1}


def test_replaced_spans_over_400_characters_are_skipped():
    out = rates(mn("o" * 401), mn("u" * 401))
    assert out["skipped_spans"] == 1
    assert out["ou_misused"] == 0 and out["ou_occurrences"] == 401


def test_no_reference_letters_scores_zero():
    out = ocr_rates(collections.Counter())
    assert out["letters"] == 0 and out["rate_per_100_letters"] == 0.0 and out["direction"] == {}


def test_cli_pairs_pages_by_id(tmp_path, capsys):
    pages = tmp_path / "pages.jsonl"
    write_jsonl(pages, [{"id": "p1", "text": mn("qoni usu")}, {"id": "p2", "text": ""},
                        {"id": "p3", "text": mn("üge")}])
    pred = tmp_path / "pred.jsonl"
    write_jsonl(pred, [{"id": "p1", "hypothesis": mn("quni usu")}, {"id": "p2", "hypothesis": mn("öge")},
                       {"id": "p9", "hypothesis": mn("öge")}])
    main(["ocr", "--pages", str(pages), "--pred", f"model={pred}"])
    out = json.loads(capsys.readouterr().out)
    assert out["name"] == "model" and out["pages"] == 1 and out["letters"] == 7
    assert out["ou_misused"] == 1 and out["oeue_misused"] == 0
