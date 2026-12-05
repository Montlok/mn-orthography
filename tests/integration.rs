use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::time::Instant;

use mn_orthography::metrics::{
    finalize_ocr_rates, predictions_from_texts, read_gold_jsonl, read_predictions,
    score_lexnorm_by_slice, score_ocr_page, OcrCounts,
};
use mn_orthography::shaping::{default_shaper, same_shape_true};
use mn_orthography::table::{
    build_classes_from_files, core, fold_u_to_o, round4, score_std_rate, split_with_separators,
    standardize_files, standardize_text, units, StandardTableFile, StandardizeCounts, O_CHAR,
    OE_CHAR, U_CHAR, UE_CHAR,
};
use mn_orthography::{from_latin, tr, CheckStatus, Engine, EngineMode, PredictionKind};

#[test]
fn translit_bijection_and_special_controls() {
    assert_eq!(tr("\u{1823}\u{1824}\u{1825}\u{1826}"), "ouöü");
    assert_eq!(tr(&from_latin("qoni")), "qoni");
    assert_eq!(tr(&from_latin("quni")), "quni");
    assert_eq!(tr(&from_latin("üge öge")), "üge öge");
    assert_eq!(tr(&from_latin("qol-a mori_du")), "qol-a mori_du");
    assert_eq!(tr("\u{180b}\u{180c}\u{180d}\u{180f}"), "¹²³⁴");
    assert_eq!(tr("ab 1«同"), "ab 1··");

    let mut seen = std::collections::HashSet::new();
    for cp in 0x1820u32..=0x1842u32 {
        let ch = char::from_u32(cp).unwrap();
        let s = tr(&ch.to_string());
        assert!(seen.insert(s), "duplicate transliteration at U+{cp:04X}");
    }
    assert_eq!(seen.len(), 35);
}

#[test]
fn utn57_shaping_and_lookalike_guards() {
    let shaper = default_shaper();
    assert!(same_shape_true(&shaper, "ᠮᠣᠩᠭᠣᠯ", "ᠮᠣᠩᠭᠤᠯ", false));
    assert!(same_shape_true(&shaper, "ᠦᠭᠡ", "ᠥᠭᠡ", false));
    assert!(same_shape_true(&shaper, "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ", "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠦᠨ", false));
    // s vs š have distinct dots in Mongolian fonts and must not be treated as look-alikes
    assert!(!same_shape_true(&shaper, "ᠵᠢᠱᠢᠶ\u{180e}ᠡ", "ᠵᠢᠰᠢᠶ\u{180e}ᠡ", true));
    // t vs d is gated by allow_consonants
    assert!(!same_shape_true(&shaper, "ᠲᠣᠯᠢ", "ᠳᠤᠯᠢ", false));
    assert!(same_shape_true(&shaper, "ᠲᠣᠯᠢ", "ᠳᠤᠯᠢ", true));
}

#[test]
fn phonological_laws_fvs_and_natlib_front_velars() {
    let engine = Engine::embedded().expect("embedded model loads");
    assert!(engine.vocab_len() > 150_000);
    assert!(engine.oov_trees() > 100);
    assert!(engine.ctx_trees() > 100);

    // Look-alike-preserving normalization vs full grammatical allomorph correction
    assert_eq!(engine.correct_text("ᠮᠣᠩᠭᠤᠯ\u{180e}ᠦᠨ"), "ᠮᠣᠩᠭᠣᠯ\u{180e}ᠤᠨ");
    assert_eq!(engine.correct_text("ᠭᠠᠵᠠᠷ\u{202f}ᠲᠦ"), "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ");
    assert_eq!(engine.correct_text("ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠤ"), "ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ");
    assert_eq!(engine.correct_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ"), "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ");
    assert_eq!(engine.correct_grammar("ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠤᠨ"), "ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ");

    // FVS slot invariance & post-consonantal final y -> i
    assert_eq!(engine.correct_text("ᠶ᠋ᠶ"), "ᠶ᠋ᠢ");
    assert_eq!(engine.correct_text("ᠳ᠋ᠣᠷ"), "ᠳ᠋ᠤᠷ");
    assert_eq!(engine.correct_text("ᠡᢈᠶ"), "ᠡᢈᠢ");
    assert_eq!(engine.correct_text("ᠨᠡᠢ᠌ᠢᠷᠠᠭ"), "ᠨᠡᠢ᠌ᠢᠷᠠᠭ");

    // MVS-separated final vowel & prevocalic glide preservation
    assert_eq!(engine.correct_text("ᠦᠢ\u{180e}ᠡ"), "ᠦᠶ\u{180e}ᠡ");
    assert_eq!(engine.correct_text("ᠦᠶ\u{180e}ᠡ"), "ᠦᠶ\u{180e}ᠡ");
    assert_eq!(engine.correct_text("ᠮᠣᠭᠠᠢ\u{180e}ᠠ"), "ᠮᠣᠭᠠᠶ\u{180e}ᠠ");
    assert_eq!(engine.correct_text("ᠨᠠᠷ\u{180e}ᠡ"), "ᠨᠡᠷ\u{180e}ᠡ");

    // National Library front velars (U+1888 / U+1889) vs palatal ki/gi in back words
    assert_eq!(engine.correct_text("ᢉᠠᠪ"), "ᢉᠡᠪ");
    assert_eq!(engine.correct_text("ᠪᠢᠴᠢᢉᠳᠠᢉᠰᠡᠨ"), "ᠪᠢᠴᠢᢉᠳᠡᢉᠰᠡᠨ");
    assert_eq!(engine.correct_text("ᠲᠠᢈᠦᠰᢈᠡᠯ"), "ᠲᠡᢈᠦᠰᢈᠡᠯ");
    assert_eq!(engine.correct_text("ᠵᠣᢈᠢᠶᠠᠯ ᠤ᠋ᠨ"), "ᠵᠣᢈᠢᠶᠠᠯ ᠤ᠋ᠨ");

    // First-syllable `i` rounded vowel law, VV diphthong law, majority stem harmony
    assert_eq!(engine.correct_text("ᠪᠢᠴᠢᠪᠥᠷᠢ"), "ᠪᠢᠴᠢᠪᠦᠷᠢ");
    assert_eq!(engine.correct_text("ᠲᠤᠦᠯᠢᠨ"), "ᠲᠤᠤᠯᠢᠨ");
    assert_eq!(engine.correct_text("ᠳᠠᠯᠭᠡᠷᠡᠭᠡᠳᠦᠢ"), "ᠳᠡᠯᠭᠡᠷᠡᠭᠡᠳᠦᠢ");
    assert_eq!(engine.correct_text("ᠡᠪᠡᠳᠪᠠ"), "ᠡᠪᠡᠳᠪᠡ");
    assert_eq!(engine.correct_text("ᠪᠠᠶᠡᠰᠪᠡᠢ"), "ᠪᠡᠶᠡᠰᠪᠡᠢ");

    // Hybrid LightGBM-gated Cyrillic verb root & copula restoration + false-positive protection
    assert_eq!(engine.correct_text("ᠳᠣᠷᠠᠳ"), "ᠳᠤᠷᠠᠳ");
    assert_eq!(engine.correct_text("ᠦᠯᠡᠳᠡᠭᠰᠡᠨ ᠪᠣᠢ᠃"), "ᠦᠯᠡᠳᠡᠭᠰᠡᠨ ᠪᠤᠢ᠃");
    assert_eq!(engine.correct_text("ᠮᠣᠨᠭᠤᠯ"), "ᠮᠣᠨᠭᠤᠯ");
    assert_eq!(engine.correct_text("ᠠᠽᠤᠲ"), "ᠠᠽᠤᠲ");
    assert_eq!(engine.correct_text("ᠵᠢᠰᠢᠶ ᠠ"), "ᠵᠢᠰᠢᠶ ᠠ");
}

#[test]
fn dictionary_checker_and_input_predictor() {
    let engine = Engine::embedded().unwrap();

    let checks = engine.check_text("ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ");
    assert_eq!(checks.len(), 2);
    assert_eq!(checks[0].status, CheckStatus::ValidStemAndSuffix);
    assert_eq!(checks[1].status, CheckStatus::OrthographicMismatch);
    assert_eq!(checks[1].suggested, "ᠪᠢᠴᠢᠪᠦᠷᠢ");

    // Look-alike-tolerant prefix completion (`mung` -> `mongol`!)
    let preds = engine.predict("ᠮᠤᠩᠭ", None, 5);
    assert!(!preds.is_empty());
    assert!(preds.iter().any(|p| p.candidate.starts_with("ᠮᠣᠩᠭᠣᠯ")));

    // Morphological suffix completion respects vowel harmony & final consonant class
    let back_sufs = engine.predict("ᠮᠣᠩᠭᠣᠯ\u{202f}", None, 5);
    assert!(back_sufs
        .iter()
        .any(|p| p.candidate == "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ" && p.kind == PredictionKind::AttachedSuffix));

    let front_n_sufs = engine.predict("ᠦᠨᠳᠦᠰᠦᠨ\u{202f}", None, 5);
    assert!(front_n_sufs
        .iter()
        .any(|p| p.candidate == "ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ" && p.kind == PredictionKind::AttachedSuffix));

    // Context-driven next-word prediction & keystroke latency check
    let t0 = Instant::now();
    let next_words = engine.predict("", Some("ᠮᠣᠩᠭᠣᠯ"), 8);
    let elapsed_us = t0.elapsed().as_micros();
    assert!(!next_words.is_empty());
    assert!(
        next_words.iter().any(|p| p.candidate == "ᠤᠯᠤᠰ"),
        "expected ᠤᠯᠤᠰ after ᠮᠣᠩᠭᠣᠯ, got {next_words:?}"
    );
    assert!(
        elapsed_us < 50_000,
        "input prediction must stay interactive (<50ms), took {elapsed_us}us"
    );

    // Edge cases: empty input, pure ASCII/CJK, whitespace preservation, chained suffixes
    assert_eq!(engine.correct_text(""), "");
    assert_eq!(engine.correct_text("  ASCII 123 中文\n\t"), "  ASCII 123 中文\n\t");
    assert_eq!(
        engine.correct_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ\u{202f}ᠪᠠᠨ"),
        "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ\u{202f}ᠪᠠᠨ"
    );

    // CheckStatus coverage across formal, loanword, and unlisted stem
    let ext_checks = engine.check_text("ᠮᠣᠩᠭᠣᠯ ᠠᠽᠣᠲ ᠱᠸᠽᠹ");
    assert_eq!(ext_checks[0].status, CheckStatus::ValidFormal);
    assert!(matches!(
        ext_checks[1].status,
        CheckStatus::ValidFormal | CheckStatus::ValidLoanOrProper
    ));
}

#[test]
fn classes_standardize_std_rate_and_ocr_rate_parity() {
    let text = from_latin(" qol-a  mori_du\tüge\u{00a0}«nom_un»,_ \n");
    let parts = split_with_separators(&text);
    assert_eq!(parts.concat(), text);
    let u = units(&text);
    let expected_cores: Vec<String> = ["qol", "a", "mori", "du", "üge", "nom", "un"]
        .iter()
        .map(|w| from_latin(w))
        .collect();
    let got_cores: Vec<String> = u.iter().map(|t| core(t).to_string()).collect();
    assert_eq!(got_cores, expected_cores);
    assert_eq!(fold_u_to_o(&from_latin("oöuü")), from_latin("oöoö"));

    // Standardize test
    let mut std_map = BTreeMap::new();
    for (k, v) in [
        ("qoni", "qoni"),
        ("mori", "mori"),
        ("qol", "qol"),
        ("oron", "oron"),
        ("on", "un"),
        ("öge", "üge"),
    ] {
        std_map.insert(from_latin(k), from_latin(v));
    }
    let raw_s = from_latin(" «muri», qul-a\tnom_on  urun üge öge\u{00a0}quni\u{180b} usu ara\n");
    let exp_s = from_latin(" «mori», qol-a\tnom_un  oron üge üge\u{00a0}qoni\u{180b} usu ara\n");
    let mut cnts = StandardizeCounts::default();
    assert_eq!(standardize_text(&raw_s, &std_map, &mut cnts), exp_s);
    assert_eq!(cnts.words_changed, 6);
    assert_eq!(cnts.letters_changed, 7);

    // std-rate test
    let mut std_rate_map = BTreeMap::new();
    for (k, v) in [("oso", "usu"), ("öge", "üge"), ("qoni", "qoni")] {
        std_rate_map.insert(from_latin(k), from_latin(v));
    }
    let sr = score_std_rate(
        &[
            from_latin("«osu» öge,"),
            from_latin("qoni\u{180b}_quni muri\u{00a0}ara"),
        ],
        &std_rate_map,
    );
    assert_eq!(sr.letters, 21);
    assert_eq!(sr.misused, 3);
    assert_eq!(sr.decided_share, round4(5.0 / 6.0));
    assert_eq!(sr.direction.get(&format!("{U_CHAR}>{O_CHAR}")), Some(&1));
    assert_eq!(sr.direction.get(&format!("{O_CHAR}>{U_CHAR}")), Some(&1));
    assert_eq!(sr.direction.get(&format!("{UE_CHAR}>{OE_CHAR}")), Some(&1));

    // ocr-rate test
    let mut ocr_c = OcrCounts::default();
    score_ocr_page(
        &from_latin("qoni usu_du üge mori ara"),
        &from_latin("quni usu_do öge mari ara bayan"),
        &mut ocr_c,
    );
    let ocr_r = finalize_ocr_rates(&ocr_c);
    assert_eq!(ocr_r.letters, 19);
    assert_eq!(ocr_r.ou_misused, 2);
    assert_eq!(ocr_r.ou_occurrences, 5);
    assert_eq!(ocr_r.oeue_misused, 1);
    assert_eq!(ocr_r.oeue_occurrences, 1);
    assert_eq!(ocr_r.rate_per_100_letters, round4(300.0 / 19.0));

    // File-based classes & standardize round-trip
    let tmp = std::env::temp_dir().join(format!("mn_ortho_test_{}", std::process::id()));
    let _ = fs::remove_dir_all(&tmp);
    fs::create_dir_all(&tmp).unwrap();
    let f1 = tmp.join("a.jsonl");
    let qoni20 = vec![from_latin("qoni"); 20].join(" ");
    fs::write(&f1, format!("{{\"text\":\"{qoni20}\"}}\n")).unwrap();
    let (built_std, _, stats) = build_classes_from_files(&[&f1], 20, 0.95).unwrap();
    assert_eq!(stats.decidable_classes, 1);
    let tbl_path = tmp.join("std.json");
    fs::write(
        &tbl_path,
        serde_json::to_string(&StandardTableFile {
            min_count: 20,
            share: 0.95,
            standard: built_std,
        })
        .unwrap(),
    )
    .unwrap();
    let src_file = tmp.join("in.jsonl");
    fs::write(
        &src_file,
        format!("{{\"id\":1,\"text\":\"{}\"}}\n", from_latin("quni")),
    )
    .unwrap();
    let out_dir = tmp.join("out");
    let rep = standardize_files(
        &tbl_path,
        &[src_file.to_string_lossy().to_string()],
        &out_dir,
    )
    .unwrap();
    assert_eq!(rep["in.jsonl"].words_changed, 1);
    assert!(out_dir.join("SHA256SUMS").exists());
    assert!(out_dir.join("report.json").exists());
    let _ = fs::remove_dir_all(&tmp);
}

#[test]
fn strict_benchmark_evaluation_if_present() {
    let Some(dir_os) = std::env::var_os("MN_LOOKALIKE_BENCH_DIR") else {
        return;
    };
    let bench_dir = Path::new(&dir_os);
    if !bench_dir.join("dev.jsonl").exists() || !bench_dir.join("test.jsonl").exists() {
        return;
    }

    let t_load = Instant::now();
    let engine_hybrid = Engine::embedded_with_mode(EngineMode::Hybrid).unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let engine_laws = Engine::embedded_with_mode(EngineMode::Laws).unwrap();
    let engine_lgbm = Engine::embedded_with_mode(EngineMode::Lgbm).unwrap();
    println!("\n[mn-orthography] Embedded model initialized in {load_ms:.1} ms");

    for split in ["dev", "test"] {
        let gold_path = bench_dir.join(format!("{split}.jsonl"));
        let gold = read_gold_jsonl(&gold_path).unwrap();

        let run_engine = |eng: &Engine| -> (HashMap<String, Vec<String>>, f64) {
            let t0 = Instant::now();
            let mut by_doc: BTreeMap<String, Vec<&mn_orthography::metrics::GoldSentence>> =
                BTreeMap::new();
            for s in &gold {
                let k = if s.doc.is_empty() {
                    s.id.clone()
                } else {
                    s.doc.clone()
                };
                by_doc.entry(k).or_default().push(s);
            }
            let mut texts = HashMap::with_capacity(gold.len());
            for grp in by_doc.values() {
                let raw_v: Vec<&str> = grp.iter().map(|g| g.text.as_str()).collect();
                let outs = eng.correct_batch(&raw_v);
                for (g, fx) in grp.iter().zip(outs.into_iter()) {
                    texts.insert(g.id.clone(), fx);
                }
            }
            let (preds, mis) = predictions_from_texts(&gold, &texts);
            assert_eq!(mis, 0, "0 unit-count mismatches guaranteed");
            (preds, t0.elapsed().as_secs_f64() * 1000.0)
        };

        let (p_prior, _) =
            read_predictions(&bench_dir.join(format!("preds/{split}.corrector.jsonl")), &gold)
                .unwrap();
        let (p_table, _) =
            read_predictions(&bench_dir.join(format!("preds/{split}.table.jsonl")), &gold).unwrap();
        let (p_lgbm, ms_lgbm) = run_engine(&engine_lgbm);
        let (p_laws, ms_laws) = run_engine(&engine_laws);
        let (p_hyb, ms_hyb) = run_engine(&engine_hybrid);

        println!("=== {split}.jsonl ({} sentences) ===", gold.len());
        for (name, preds, ms) in [
            ("table", &p_table, 0.0),
            ("prior_corrector", &p_prior, 0.0),
            ("pure_lgbm", &p_lgbm, ms_lgbm),
            ("laws_lexicon", &p_laws, ms_laws),
            ("hybrid_sota", &p_hyb, ms_hyb),
        ] {
            let sc = score_lexnorm_by_slice(&gold, preds);
            let a = &sc["all"];
            let syn = &sc["synthetic"];
            let ocr = &sc["ocr"];
            let cor = &sc["corrected"];
            println!(
                "  {name:16} ({ms:6.1} ms) | ALL ERR={:.4} P={:.4} R={:.4} F0.5={:.4} (TP={} FP={} FN={}) | SYN ERR={:.4} F0.5={:.4} rate={:.4} | OCR F0.5={:.4} | COR_FP={}",
                a.err.unwrap_or(0.0),
                a.unit_edits.p,
                a.unit_edits.r,
                a.unit_edits.f0_5,
                a.unit_edits.tp,
                a.unit_edits.fp,
                a.unit_edits.fn_,
                syn.err.unwrap_or(0.0),
                syn.unit_edits.f0_5,
                syn.rate_per_100_letters,
                ocr.unit_edits.f0_5,
                cor.unit_edits.fp,
            );
        }

        // Strict assertions on unbiased Synthetic benchmark slice:
        let prior_syn = score_lexnorm_by_slice(&gold, &p_prior)["synthetic"]
            .unit_edits
            .f0_5;
        let hyb_syn = score_lexnorm_by_slice(&gold, &p_hyb)["synthetic"]
            .unit_edits
            .f0_5;
        assert!(
            hyb_syn > prior_syn,
            "{split} hybrid synthetic F0.5 ({hyb_syn}) must strictly beat prior_corrector ({prior_syn})"
        );
    }
}
