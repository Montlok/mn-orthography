//! 文本修复流水线（`fix`）与编码转换回归测试。

use mn_orthography::encoding::{self, Encoding};
use mn_orthography::robust::{FixOptions, FixStage, SeparatorPolicy, SpellMode};
use mn_orthography::{from_latin, tr, Engine};

fn engine() -> Engine {
    Engine::embedded().expect("加载内置模型")
}

fn fix(e: &Engine, s: &str) -> String {
    e.fix(s)
}

#[test]
fn encoding_detection_and_menksoft_roundtrip() {
    let uni = from_latin("moŋgol qele");
    let menk = encoding::convert_unicode_to_menksoft(&uni);
    assert_eq!(encoding::detect_encoding(&menk), Encoding::Menksoft);
    assert_eq!(encoding::detect_encoding(&uni), Encoding::Unicode);
    assert_eq!(
        encoding::detect_encoding(&format!("{menk} {uni}")),
        Encoding::Mixed
    );
    let e = engine();
    let report = e.fix_text(&menk, &FixOptions::default());
    assert_eq!(report.input_encoding, "menksoft");
    assert_eq!(tr(&report.text), "moŋgol qele");
    assert!(report.edits.iter().any(|x| x.stage == FixStage::Encoding));
}

#[test]
fn invisible_noise_and_redundant_controls() {
    let e = engine();
    let gold = from_latin("moŋgol");
    for noise in [
        '\u{200b}', '\u{feff}', '\u{2060}', '\u{00ad}', '\u{200d}', '\u{0640}',
    ] {
        let mut chars: Vec<char> = gold.chars().collect();
        chars.insert(2, noise);
        let dirty: String = chars.into_iter().collect();
        assert_eq!(fix(&e, &dirty), gold, "U+{:04X}", noise as u32);
    }
    // 蒙古文语境以外的零宽字符保持原样
    assert_eq!(fix(&e, "abc\u{200b}def"), "abc\u{200b}def");
    // 作者输入的 FVS 保留
    let fvs = from_latin("nom_u¹n");
    assert_eq!(fix(&e, &fvs), fvs);
}

#[test]
fn suffix_separator_standardization() {
    let e = engine();
    let gold = from_latin("moŋgol_un");
    for sep in [" ", "\u{180e}", "\u{200d}", "\u{00a0}", "\u{202f}\u{202f}"] {
        let dirty = format!("{}{sep}{}", from_latin("moŋgol"), from_latin("un"));
        assert_eq!(fix(&e, &dirty), gold, "separator {:?}", sep);
    }
    // 粘连附加成分按频次切分
    assert_eq!(fix(&e, &from_latin("moŋgolun")), gold);
    // 词尾分写元音：NNBSP → MVS
    assert_eq!(tr(&fix(&e, &from_latin("sin_a"))), "sin-a");
    // 含词尾分写元音的实词保持独立（`ner-e` 的首段与复数附加成分 `ner` 同形）
    let s = from_latin("unugsan ner-e");
    assert_eq!(fix(&e, &s), s);
    // 普通词间的特殊空格统一为空格
    assert_eq!(
        fix(
            &e,
            &format!("{}\u{00a0}{}", from_latin("moŋgol"), from_latin("qele"))
        ),
        from_latin("moŋgol qele")
    );
    // keep 策略保留原分隔符
    let opts = FixOptions {
        separators: SeparatorPolicy::Keep,
        spelling: SpellMode::Off,
        ..FixOptions::default()
    };
    let mvs = format!("{}\u{180e}{}", from_latin("moŋgol"), from_latin("un"));
    assert_eq!(e.fix_text(&mvs, &opts).text, mvs);
}

#[test]
fn lookalike_and_visible_spelling_errors() {
    let e = engine();
    assert_eq!(tr(&fix(&e, &from_latin("muŋgul"))), "moŋgol");
    assert_eq!(tr(&fix(&e, &from_latin("moŋol"))), "moŋgol");
    assert_eq!(tr(&fix(&e, &from_latin("moŋggol"))), "moŋgol");
    // 拼写关闭时可见错误保持原样
    let off = FixOptions {
        spelling: SpellMode::Off,
        ..FixOptions::default()
    };
    assert_eq!(tr(&e.fix_text(&from_latin("moŋol"), &off).text), "moŋol");
    // 建议模式：保留原词并返回包含正确词形的候选
    let sug = FixOptions {
        spelling: SpellMode::Suggest,
        ..FixOptions::default()
    };
    let r = e.fix_text(&from_latin("moŋol"), &sug);
    assert_eq!(tr(&r.text), "moŋol");
    let s = &r.suggestions[0];
    assert!(!s.applied);
    assert!(s.candidates.iter().any(|c| c.latin == "moŋgol"));
    let total: f64 = s.candidates.iter().map(|c| c.probability).sum();
    assert!((total - 1.0).abs() < 1e-6);
}

#[test]
fn fix_is_idempotent_and_keeps_clean_text() {
    let e = engine();
    assert!(e.has_spell_ranker());
    let clean = [
        "moŋgol qele bičig_ün sudulul",
        "ene nom_i sin-e jil_dür kebleged gargaba",
        "ulus_un yeqe qural_ača gargagsan sin-e qauli",
    ];
    for s in clean {
        let text = from_latin(s);
        assert_eq!(tr(&fix(&e, &text)), s);
    }
    let dirty = [
        format!("{}\u{200b} {}", from_latin("muŋgul"), from_latin("un")),
        format!("{}\u{180e}{}", from_latin("bičig"), from_latin("iyer")),
        encoding::convert_unicode_to_menksoft(&from_latin("sin-e jil")),
    ];
    for d in &dirty {
        let once = fix(&e, d);
        assert_eq!(fix(&e, &once), once);
    }
    assert_eq!(fix(&e, ""), "");
    assert_eq!(fix(&e, "Hello, 世界!"), "Hello, 世界!");
}
