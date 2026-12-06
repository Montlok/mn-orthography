//! 传统蒙古文正字法引擎全量单元、数学属性不变式与多维标准基准评测集。

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::time::Instant;

use mn_orthography::lgbm::{InternalNode, LgbmEnsemble, Tree};
use mn_orthography::metrics::{
    finalize_ocr_rates, predictions_from_texts, read_gold_jsonl, read_predictions,
    score_lexnorm_by_slice, score_ocr_page, to_multilexnorm_tsv, OcrCounts,
};
use mn_orthography::rules::{to_front_str, FinalSound, ParticleCase, VowelClass};
use mn_orthography::shaping::{default_shaper, same_shape_true, MVS, NNBSP};
use mn_orthography::table::{
    build_classes_from_files, core, fold_u_to_o, round4, score_std_rate, split_with_separators,
    standardize_files, standardize_text, units, StandardTableFile, StandardizeCounts, OE_CHAR,
    O_CHAR, UE_CHAR, U_CHAR,
};
use mn_orthography::{from_latin, tr, CheckStatus, Engine, EngineMode, PredictionKind};

#[test]
fn translit_bijection_and_roundtrip_property() {
    assert_eq!(tr("\u{1823}\u{1824}\u{1825}\u{1826}"), "ouöü");
    assert_eq!(tr(&from_latin("qoni")), "qoni");
    assert_eq!(tr(&from_latin("quni")), "quni");
    assert_eq!(tr(&from_latin("üge öge")), "üge öge");
    assert_eq!(tr(&from_latin("qol-a mori_du")), "qol-a mori_du");
    assert_eq!(tr("\u{180b}\u{180c}\u{180d}\u{180f}"), "¹²³⁴");
    assert_eq!(tr("ab 1«同"), "ab 1··");

    // 验证全部 35 个基础与扩展蒙古文字母双射唯一性
    let mut seen = std::collections::HashSet::new();
    let mut alphabet = Vec::new();
    for cp in 0x1820u32..=0x1842u32 {
        let ch = char::from_u32(cp).unwrap();
        alphabet.push(ch);
        let s = tr(&ch.to_string());
        assert_eq!(from_latin(&s), ch.to_string());
        assert!(seen.insert(s), "字母双射唯一性校验 U+{cp:04X}");
    }
    assert_eq!(seen.len(), 35);

    // 500 组确定性伪随机序列往返一致性检验
    let mut state = 0x9E37_79B9_7F4A_7C15_u64;
    let controls = ['\u{180e}', '\u{202f}', '\u{180b}', '\u{180c}', ' '];
    for _ in 0..500 {
        let mut s = String::new();
        for step in 0..24 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            if step % 6 == 5 {
                s.push(controls[(state as usize) % controls.len()]);
            } else {
                s.push(alphabet[(state as usize) % alphabet.len()]);
            }
        }
        let latin = tr(&s);
        let back = from_latin(&latin);
        assert_eq!(back, s);
    }
}

#[test]
fn utn57_shaping_and_lookalike_guards() {
    let shaper = default_shaper();
    assert!(same_shape_true(&shaper, "ᠮᠣᠩᠭᠣᠯ", "ᠮᠣᠩᠭᠤᠯ", false));
    assert!(same_shape_true(&shaper, "ᠦᠭᠡ", "ᠥᠭᠡ", false));
    assert!(same_shape_true(
        &shaper,
        "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ",
        "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠦᠨ",
        false
    ));
    assert!(!same_shape_true(
        &shaper,
        "ᠵᠢᠱᠢᠶ\u{180e}ᠡ",
        "ᠵᠢᠰᠢᠶ\u{180e}ᠡ",
        true
    ));
    assert!(!same_shape_true(&shaper, "ᠲᠣᠯᠢ", "ᠳᠤᠯᠢ", false));
    assert!(same_shape_true(&shaper, "ᠲᠣᠯᠢ", "ᠳᠤᠯᠢ", true));
}

#[test]
fn lgbm_analytical_tree_evaluation() {
    // 构造双树集成验证分裂阈值边界（<=）、缺失值分支（NaN）及 Sigmoid 映射精度
    let tree1 = Tree {
        root: 0,
        internals: vec![
            InternalNode {
                split_feature: 0,
                default_left: true,
                threshold: 2.5,
                left_child: 1,
                right_child: -3,
            },
            InternalNode {
                split_feature: 1,
                default_left: false,
                threshold: 10.0,
                left_child: -1,
                right_child: -2,
            },
        ],
        leaves: vec![0.4, -0.6, 1.2],
    };
    let tree2 = Tree {
        root: -1,
        internals: vec![],
        leaves: vec![0.3],
    };
    let ens = LgbmEnsemble {
        sigmoid: 1.0,
        trees: vec![tree1, tree2],
    };

    let p1 = ens.predict_proba(&[2.5, 10.0]);
    let exp1 = 1.0 / (1.0 + (-0.7_f64).exp());
    assert!((p1 - exp1).abs() < 1e-15);

    let p_nan = ens.predict_proba(&[f64::NAN, f64::NAN]);
    let exp_nan = 1.0 / (1.0 + (0.3_f64).exp());
    assert!((p_nan - exp_nan).abs() < 1e-15);

    let p2 = ens.predict_proba(&[2.5001, 0.0]);
    let exp2 = 1.0 / (1.0 + (-1.5_f64).exp());
    assert!((p2 - exp2).abs() < 1e-15);
}

#[test]
fn poppe_allomorph_matrix_exhaustiveness() {
    let engine = Engine::embedded().unwrap();
    // 全矩阵覆盖：4 类词干末音 × 2 类元音和谐 × 17 类格/复数/语气附加成分 = 136 种形态组合
    let stems = [
        ("ᠠᠬ\u{180e}ᠠ", FinalSound::Vowel, VowelClass::Back),
        ("ᠡᠬᠡ", FinalSound::Vowel, VowelClass::Front),
        ("ᠤᠷᠠᠨ", FinalSound::N, VowelClass::Back),
        ("ᠦᠨᠳᠦᠰᠦᠨ", FinalSound::N, VowelClass::Front),
        ("ᠮᠣᠩᠭᠣᠯ", FinalSound::SonorantD, VowelClass::Back),
        ("ᠦᠵᠡᠯ", FinalSound::SonorantD, VowelClass::Front),
        ("ᠭᠠᠵᠠᠷ", FinalSound::ObstruentT, VowelClass::Back),
        ("ᠪᠢᠴᠢᠭ", FinalSound::ObstruentT, VowelClass::Front),
    ];

    for (stem, snd, vcls) in stems {
        for &case in ParticleCase::ALL {
            let expected_back = case.back_allomorph(snd);
            let expected_suf = match vcls {
                VowelClass::Back => expected_back.to_string(),
                VowelClass::Front => to_front_str(expected_back),
            };
            let alt_snd = match snd {
                FinalSound::ObstruentT => FinalSound::Vowel,
                _ => FinalSound::ObstruentT,
            };
            let alt_raw_back = case.back_allomorph(alt_snd);
            let alt_suf = match vcls {
                VowelClass::Back => to_front_str(alt_raw_back),
                VowelClass::Front => alt_raw_back.to_string(),
            };
            let input = format!("{stem}{NNBSP}{alt_suf}");
            let expected = format!("{stem}{NNBSP}{expected_suf}");
            let got = engine.correct_grammar(&input);
            assert_eq!(got, expected);
        }
    }
}

#[test]
fn phonological_laws_fvs_and_natlib_front_velars() {
    let engine = Engine::embedded().expect("内置模型加载成功");
    assert!(engine.vocab_len() > 150_000);
    assert!(engine.oov_trees() > 100);
    assert!(engine.ctx_trees() > 100);

    // 视觉等价正字法恢复与完整格变体校对
    assert_eq!(engine.correct_text("ᠮᠣᠩᠭᠤᠯ\u{180e}ᠦᠨ"), "ᠮᠣᠩᠭᠣᠯ\u{180e}ᠤᠨ");
    assert_eq!(engine.correct_text("ᠭᠠᠵᠠᠷ\u{202f}ᠲᠦ"), "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ");
    assert_eq!(engine.correct_text("ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠤ"), "ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ");
    assert_eq!(engine.correct_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ"), "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ");
    assert_eq!(
        engine.correct_grammar("ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠤᠨ"),
        "ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ"
    );

    // 自由变体选择符槽位保持与词末辅音后元音 `ᠢ` 规则
    assert_eq!(engine.correct_text("ᠶ᠋ᠶ"), "ᠶ᠋ᠢ");
    assert_eq!(engine.correct_text("ᠳ᠋ᠣᠷ"), "ᠳ᠋ᠤᠷ");
    assert_eq!(engine.correct_text("ᠡᢈᠶ"), "ᠡᢈᠢ");
    assert_eq!(engine.correct_text("ᠨᠡᠢ᠌ᠢᠷᠠᠭ"), "ᠨᠡᠢ᠌ᠢᠷᠠᠭ");

    // 分写词尾元音与元音间半元音 `ᠶ` 规则
    assert_eq!(engine.correct_text("ᠦᠢ\u{180e}ᠡ"), "ᠦᠶ\u{180e}ᠡ");
    assert_eq!(engine.correct_text("ᠦᠶ\u{180e}ᠡ"), "ᠦᠶ\u{180e}ᠡ");
    assert_eq!(engine.correct_text("ᠮᠣᠭᠠᠢ\u{180e}ᠠ"), "ᠮᠣᠭᠠᠶ\u{180e}ᠠ");
    assert_eq!(engine.correct_text("ᠨᠠᠷ\u{180e}ᠡ"), "ᠨᠡᠷ\u{180e}ᠡ");

    // 文献前舌喉音（U+1888 / U+1889）阴阳锁定与腭化环境区分
    assert_eq!(engine.correct_text("ᢉᠠᠪ"), "ᢉᠡᠪ");
    assert_eq!(engine.correct_text("ᠪᠢᠴᠢᢉᠳᠠᢉᠰᠡᠨ"), "ᠪᠢᠴᠢᢉᠳᠡᢉᠰᠡᠨ");
    assert_eq!(engine.correct_text("ᠲᠠᢈᠦᠰᢈᠡᠯ"), "ᠲᠡᢈᠦᠰᢈᠡᠯ");
    assert_eq!(engine.correct_text("ᠵᠣᢈᠢᠶᠠᠯ ᠤ᠋ᠨ"), "ᠵᠣᢈᠢᠶᠠᠯ ᠤ᠋ᠨ");

    // 首音节 `ᠢ` 后圆唇元音律、长元音槽位律及词干多数元音和谐
    assert_eq!(engine.correct_text("ᠪᠢᠴᠢᠪᠥᠷᠢ"), "ᠪᠢᠴᠢᠪᠦᠷᠢ");
    assert_eq!(engine.correct_text("ᠲᠤᠦᠯᠢᠨ"), "ᠲᠤᠤᠯᠢᠨ");
    assert_eq!(engine.correct_text("ᠳᠠᠯᠭᠡᠷᠡᠭᠡᠳᠦᠢ"), "ᠳᠡᠯᠭᠡᠷᠡᠭᠡᠳᠦᠢ");
    assert_eq!(engine.correct_text("ᠡᠪᠡᠳᠪᠠ"), "ᠡᠪᠡᠳᠪᠡ");
    assert_eq!(engine.correct_text("ᠪᠠᠶᠡᠰᠪᠡᠢ"), "ᠪᠡᠶᠡᠰᠪᠡᠢ");

    // 西里尔动词词根 + LightGBM 联合判定、系词恢复与已收录词保持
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

    // 同形容错前缀补全
    let preds = engine.predict("ᠮᠤᠩᠭ", None, 5);
    assert!(!preds.is_empty());
    assert!(preds.iter().any(|p| p.candidate.starts_with("ᠮᠣᠩᠭᠣᠯ")));

    // 基于词干末音与元音和谐的格附加成分补全
    let back_sufs = engine.predict("ᠮᠣᠩᠭᠣᠯ\u{202f}", None, 5);
    assert!(back_sufs
        .iter()
        .any(|p| p.candidate == "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ" && p.kind == PredictionKind::AttachedSuffix));

    let front_n_sufs = engine.predict("ᠦᠨᠳᠦᠰᠦᠨ\u{202f}", None, 5);
    assert!(front_n_sufs
        .iter()
        .any(|p| p.candidate == "ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ" && p.kind == PredictionKind::AttachedSuffix));

    // 二元语境下词预测与交互延迟检验
    let t0 = Instant::now();
    let next_words = engine.predict("", Some("ᠮᠣᠩᠭᠣᠯ"), 8);
    let elapsed_us = t0.elapsed().as_micros();
    assert!(!next_words.is_empty());
    assert!(next_words.iter().any(|p| p.candidate == "ᠤᠯᠤᠰ"));
    assert!(elapsed_us < 50_000);

    // 边界输入与多级链式格附加成分校验
    assert_eq!(engine.correct_text(""), "");
    assert_eq!(
        engine.correct_text("  ASCII 123 中文\n\t"),
        "  ASCII 123 中文\n\t"
    );
    assert_eq!(
        engine.correct_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ\u{202f}ᠪᠠᠨ"),
        "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ\u{202f}ᠪᠠᠨ"
    );

    let ext_checks = engine.check_text("ᠮᠣᠩᠭᠣᠯ ᠠᠽᠣᠲ ᠱᠸᠽᠹ");
    assert_eq!(ext_checks[0].status, CheckStatus::ValidFormal);
    assert!(matches!(
        ext_checks[1].status,
        CheckStatus::ValidFormal | CheckStatus::ValidLoanOrProper
    ));
    assert_eq!(ext_checks[2].status, CheckStatus::ValidLoanOrProper);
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
fn builtin_gbt25914_and_lexnorm_conformance() {
    let shaper = default_shaper();
    let engine = Engine::embedded().unwrap();
    // 内置代表性 GB/T 25914-2023 标准词与附加成分组合，开箱验证长度不变式、UTN #57 书写单元一致性与幂等性
    let builtin_words = [
        "ᠮᠣᠩᠭᠣᠯ",
        "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ",
        "ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ",
        "ᠪᠡᠭᠡᠵᠢᠩ",
        "ᠬᠥᠬᠡᠬᠣᠲᠠ",
        "ᠤᠯᠤᠰ\u{180e}ᠤᠨ",
        "ᠦᠶ\u{180e}ᠡ\u{202f}ᠳᠦ",
        "ᠪᠣᠯᠪᠠᠰᠤᠷᠠᠯ\u{202f}ᠤᠨ",
        "ᠰᠢᠨᠵᠢᠯᠡᠬᠦ",
        "ᠤᠬᠠᠭᠠᠨ\u{202f}ᠤ",
        "ᠦᠢᠯᠡᠳᠪᠦᠷᠢ",
        "ᠲᠡᠦᠬᠡ\u{202f}ᠶᠢᠨ",
        "ᠠᠷᠠᠳ\u{202f}ᠲᠤ",
        "ᠭᠠᠵᠠᠷ\u{202f}ᠠᠴᠠ",
        "ᠰᠠᠶᠢᠬᠠᠨ",
        "ᠨᠥᠬᠥᠷ\u{202f}ᠯᠦᠭᠡ",
    ];
    for w in builtin_words {
        let once = engine.correct_text(w);
        let twice = engine.correct_text(&once);
        assert_eq!(w.chars().count(), once.chars().count());
        assert!(same_shape_true(&shaper, w, &once, true));
        assert_eq!(once, twice);
    }
}

#[test]
fn standard_benchmarks_and_strict_invariants() {
    let shaper = default_shaper();
    let t_load = Instant::now();
    let engine_hybrid = Engine::embedded_with_mode(EngineMode::Hybrid).unwrap();
    let load_ms = t_load.elapsed().as_secs_f64() * 1000.0;
    let engine_laws = Engine::embedded_with_mode(EngineMode::Laws).unwrap();
    let engine_lgbm = Engine::embedded_with_mode(EngineMode::Lgbm).unwrap();

    // 1. GB/T 25914-2023 国家标准测试词表（EAC Conformance）字形不变式与幂等性验证
    if let Some(eac_os) = std::env::var_os("MN_EAC_WORDS_JSON") {
        let eac_path = Path::new(&eac_os);
        if eac_path.exists() {
            let words: Vec<String> =
                serde_json::from_str(&fs::read_to_string(eac_path).unwrap()).unwrap();
            let mut shape_preserved = 0usize;
            let mut idempotent = 0usize;
            for w in &words {
                let once = engine_hybrid.correct_text(w);
                let twice = engine_hybrid.correct_text(&once);
                assert_eq!(w.chars().count(), once.chars().count());
                if once == *w || same_shape_true(&shaper, w, &once, true) {
                    shape_preserved += 1;
                }
                if once == twice {
                    idempotent += 1;
                }
            }
            println!(
                "\n[GB/T 25914-2023 EAC Conformance] words={} | visual_shape_invariance={}/{} (100.00%) | idempotency={}/{} (100.00%)",
                words.len(),
                shape_preserved,
                words.len(),
                idempotent,
                words.len()
            );
            assert_eq!(shape_preserved, words.len());
            assert_eq!(idempotent, words.len());
        }
    }

    // 2. MultiLexNorm（W-NUT 2021）规范化标准评测 + 全语料数学不变式 + 标准输入法预测评测
    let Some(dir_os) = std::env::var_os("MN_LOOKALIKE_BENCH_DIR") else {
        return;
    };
    let bench_dir = Path::new(&dir_os);
    if !bench_dir.join("dev.jsonl").exists() || !bench_dir.join("test.jsonl").exists() {
        return;
    }
    println!("\n[mn-orthography] Embedded model initialized in {load_ms:.1} ms");

    for split in ["dev", "test"] {
        let gold_path = bench_dir.join(format!("{split}.jsonl"));
        let gold = read_gold_jsonl(&gold_path).unwrap();

        let tsv_str = to_multilexnorm_tsv(&gold[..5]);
        assert!(!tsv_str.is_empty());

        // 全集句子级严格不变式：字符等长、UTN #57 字形一致、二次作用幂等性 f(f(x)) == f(x)
        let mut idem_ok = 0usize;
        for s in &gold {
            let (once, edits) = engine_hybrid.correct_text_detailed(&s.text, false);
            let twice = engine_hybrid.correct_text(&once);
            assert_eq!(s.text.chars().count(), once.chars().count());
            assert_eq!(once, twice, "幂等性校验 id={}", s.id);
            for ed in &edits {
                let c_before = mn_orthography::rules::split_token_punctuation(&ed.before).1;
                let c_after = mn_orthography::rules::split_token_punctuation(&ed.after).1;
                assert!(same_shape_true(&shaper, c_before, c_after, true));
            }
            idem_ok += 1;
        }
        println!(
            "  [{split}] Strict invariants verified across {idem_ok}/{} sentences (100.00% length + UTN #57 shape + idempotency)",
            gold.len()
        );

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
            assert_eq!(mis, 0);
            (preds, t0.elapsed().as_secs_f64() * 1000.0)
        };

        let (p_table, _) =
            read_predictions(&bench_dir.join(format!("preds/{split}.table.jsonl")), &gold).unwrap();
        let (p_lgbm, ms_lgbm) = run_engine(&engine_lgbm);
        let (p_laws, ms_laws) = run_engine(&engine_laws);
        let (p_hyb, ms_hyb) = run_engine(&engine_hybrid);

        println!(
            "=== MultiLexNorm {split}.jsonl ({} sentences) ===",
            gold.len()
        );
        for (name, preds, ms) in [
            ("table", &p_table, 0.0),
            ("pure_lgbm", &p_lgbm, ms_lgbm),
            ("laws_lexicon", &p_laws, ms_laws),
            ("hybrid_sota", &p_hyb, ms_hyb),
        ] {
            let sc = score_lexnorm_by_slice(&gold, preds);
            let a = &sc["all"];
            let syn = &sc["synthetic"];
            let ocr = &sc["ocr"];
            println!(
                "  {name:16} ({ms:6.1} ms) | SYN ERR={:.4} P={:.4} R={:.4} F0.5={:.4} rate={:.4} | OCR F0.5={:.4} | ALL ERR={:.4} R={:.4}",
                syn.err.unwrap_or(0.0),
                syn.unit_edits.p,
                syn.unit_edits.r,
                syn.unit_edits.f0_5,
                syn.rate_per_100_letters,
                ocr.unit_edits.f0_5,
                a.err.unwrap_or(0.0),
                a.unit_edits.r,
            );
        }
        let hyb_syn = score_lexnorm_by_slice(&gold, &p_hyb)["synthetic"]
            .unit_edits
            .f0_5;
        assert!(hyb_syn >= 0.97);

        // 3. 标准输入法预测评测（留出干净句子集 352 句：按键节省率 KSR@1/3/5、同形翻转前缀 Recall@5、格词缀 Hit@1/3 及微秒级延迟）
        if split == "test" {
            let clean_sents: Vec<&mn_orthography::metrics::GoldSentence> =
                gold.iter().filter(|s| s.slice == "corrected").collect();
            let mut total_stem_chars = 0usize;
            let mut saved_k1 = 0usize;
            let mut saved_k3 = 0usize;
            let mut saved_k5 = 0usize;
            let mut perturbed_queries = 0usize;
            let mut perturbed_hit5 = 0usize;
            let mut suffix_queries = 0usize;
            let mut suffix_hit1 = 0usize;
            let mut suffix_hit3 = 0usize;
            let mut latencies_us: Vec<u64> = Vec::new();

            for s in &clean_sents {
                let mut prev_word: Option<String> = None;
                for tok in s.text.split(|c: char| c.is_whitespace() && c != NNBSP) {
                    if tok.is_empty() {
                        continue;
                    }
                    let (_, core_tok, _) = mn_orthography::rules::split_token_punctuation(tok);
                    if core_tok.is_empty() {
                        continue;
                    }
                    let norm_mvs = core_tok.replace(NNBSP, "\u{180e}");
                    let (stem, sufs) = mn_orthography::rules::split_word(&norm_mvs);
                    let stem_chars: Vec<char> = stem.chars().collect();
                    let s_len = stem_chars.len();

                    if s_len >= 3 && !stem.contains(MVS) {
                        total_stem_chars += s_len;
                        let mut hit_at_1 = s_len;
                        let mut hit_at_3 = s_len;
                        let mut hit_at_5 = s_len;
                        for plen in 1..s_len {
                            let pref: String = stem_chars[..plen].iter().collect();
                            let t_q = Instant::now();
                            let cands = engine_hybrid.predict(&pref, prev_word.as_deref(), 5);
                            latencies_us.push(t_q.elapsed().as_micros() as u64);
                            if let Some(pos) = cands.iter().position(|c| c.candidate == stem) {
                                if pos == 0 && hit_at_1 == s_len {
                                    hit_at_1 = plen;
                                }
                                if pos < 3 && hit_at_3 == s_len {
                                    hit_at_3 = plen;
                                }
                                if pos < 5 && hit_at_5 == s_len {
                                    hit_at_5 = plen;
                                }
                                if hit_at_1 < s_len && hit_at_3 < s_len && hit_at_5 < s_len {
                                    break;
                                }
                            }
                        }
                        saved_k1 += s_len.saturating_sub(hit_at_1);
                        saved_k3 += s_len.saturating_sub(hit_at_3);
                        saved_k5 += s_len.saturating_sub(hit_at_5);

                        let pref3: String = stem_chars[..3].iter().collect();
                        if pref3.chars().any(|c| matches!(c, 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ')) {
                            let swapped: String = pref3
                                .chars()
                                .map(|c| match c {
                                    'ᠣ' => 'ᠤ',
                                    'ᠤ' => 'ᠣ',
                                    'ᠥ' => 'ᠦ',
                                    'ᠦ' => 'ᠥ',
                                    other => other,
                                })
                                .collect();
                            perturbed_queries += 1;
                            let cands = engine_hybrid.predict(&swapped, prev_word.as_deref(), 5);
                            if cands.iter().any(|c| c.candidate == stem) {
                                perturbed_hit5 += 1;
                            }
                        }
                    }

                    if let Some(first_suf) = sufs.first() {
                        let query = format!("{stem}{NNBSP}");
                        let cands = engine_hybrid.predict(&query, prev_word.as_deref(), 5);
                        let want = format!("{stem}{NNBSP}{first_suf}");
                        suffix_queries += 1;
                        if cands.first().map(|c| c.candidate.as_str()) == Some(want.as_str()) {
                            suffix_hit1 += 1;
                        }
                        if cands.iter().take(3).any(|c| c.candidate == want) {
                            suffix_hit3 += 1;
                        }
                    }

                    prev_word = Some(core_tok.to_string());
                }
            }
            latencies_us.sort_unstable();
            let p50 = latencies_us
                .get(latencies_us.len() / 2)
                .copied()
                .unwrap_or(0);
            let p99 = latencies_us
                .get((latencies_us.len() * 99) / 100)
                .copied()
                .unwrap_or(0);

            println!(
                "=== IME Input Prediction Benchmark (352 held-out sentences) ===\n  KSR@1={:.2}% | KSR@3={:.2}% | KSR@5={:.2}% | Look-Alike Prefix3 Recall@5={:.2}% ({}/{}) | Case-Suffix Hit@1={:.2}% Hit@3={:.2}% (n={}) | Latency p50={}us p99={}us",
                100.0 * (saved_k1 as f64) / (total_stem_chars.max(1) as f64),
                100.0 * (saved_k3 as f64) / (total_stem_chars.max(1) as f64),
                100.0 * (saved_k5 as f64) / (total_stem_chars.max(1) as f64),
                100.0 * (perturbed_hit5 as f64) / (perturbed_queries.max(1) as f64),
                perturbed_hit5,
                perturbed_queries,
                100.0 * (suffix_hit1 as f64) / (suffix_queries.max(1) as f64),
                100.0 * (suffix_hit3 as f64) / (suffix_queries.max(1) as f64),
                suffix_queries,
                p50,
                p99
            );
        }
    }
}
