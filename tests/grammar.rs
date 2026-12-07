//! 传统蒙古文形式约束语法引擎集成测试：
//! 覆盖铁律修复、幂等性、否定词接续、态词缀配价代数与未登录词鲁棒性。

use mn_orthography::robust::{FixOptions, FixStage};
use mn_orthography::{Engine, GrammarRule, GrammarSeverity};

#[test]
fn hard_rules_fix_and_idempotence() {
    let engine = Engine::embedded().unwrap();

    // 1. 词干末音与阴阳和谐格附加成分音变铁律
    let rep1 = engine.analyze_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠤᠨ ᠪᠢᠴᠢᠭ\u{202f}ᠤᠨ");
    assert_eq!(
        rep1.fixed_text,
        "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ ᠦᠨᠳᠦᠰᠦᠨ\u{202f}ᠦ ᠪᠢᠴᠢᠭ\u{202f}ᠦᠨ"
    );
    assert!(rep1.issues.iter().all(
        |i| i.rule == GrammarRule::CaseAllomorphMismatch && i.severity == GrammarSeverity::Hard
    ));

    // 2. 同一词元重复互斥格附加成分堆叠铁律
    let rep2 = engine.analyze_grammar("ᠨᠣᠮ\u{202f}ᠤᠨ\u{202f}ᠤ ᠰᠠᠩ ᠪᠠ ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ\u{202f}ᠳᠤ");
    assert_eq!(rep2.fixed_text, "ᠨᠣᠮ\u{202f}ᠤᠨ ᠰᠠᠩ ᠪᠠ ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ");
    assert_eq!(rep2.issues.len(), 2);
    assert!(rep2
        .issues
        .iter()
        .all(|i| i.rule == GrammarRule::DuplicateCaseStack));

    // 3. 后置否定词 ᠦᠭᠡᠢ 前误用陈述过去终结词尾 -> 自动归正为完成形动词 -ᠭᠰᠠᠨ/-ᠭᠰᠡᠨ
    let rep3 = engine.analyze_grammar("ᠲᠡᠷᠡ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ᠃");
    assert_eq!(rep3.fixed_text, "ᠲᠡᠷᠡ ᠢᠷᠡᠭᠰᠡᠨ ᠦᠭᠡᠢ᠃");
    assert_eq!(rep3.issues.len(), 1);
    assert_eq!(rep3.issues[0].rule, GrammarRule::PostNegationFiniteConflict);

    // 4. 铁律修复幂等性：修复后再次分析零问题、文本恒等
    for fixed in [&rep1.fixed_text, &rep2.fixed_text, &rep3.fixed_text] {
        let again = engine.analyze_grammar(fixed);
        assert_eq!(&again.fixed_text, fixed);
        assert!(
            again.issues.is_empty(),
            "expected idempotent empty issues: {:?}",
            again.issues
        );
    }
}

#[test]
fn negation_continuation_constraints_and_exemptions() {
    let engine = Engine::embedded().unwrap();

    // 祈使否定词 + 陈述终结词尾 / 形动词 -> 触发冲突
    let bad_proh1 = engine.analyze_grammar("ᠪᠦᠦ ᠶᠠᠪᠤᠪᠠ᠃");
    assert_eq!(bad_proh1.issues.len(), 1);
    assert_eq!(
        bad_proh1.issues[0].rule,
        GrammarRule::ProhibitiveMoodConflict
    );

    let bad_proh2 = engine.analyze_grammar("ᠪᠢᠲᠡᠭᠡᠢ ᠢᠷᠡᠭᠰᠡᠨ᠃");
    assert_eq!(bad_proh2.issues.len(), 1);
    assert_eq!(
        bad_proh2.issues[0].rule,
        GrammarRule::ProhibitiveMoodConflict
    );

    // 祈使否定词 + 副词/名词宾语 + 祈使动词 -> 合法放行（小句块向右查找谓语）
    let ok_proh = engine.analyze_grammar("ᠪᠢᠲᠡᠭᠡᠢ ᠪᠤᠷᠤᠭᠤ ᠪᠣᠳᠣ᠃ ᠪᠢᠲᠡᠭᠡᠢ ᠵᠣᠷᠢᠭ ᠮᠣᠬᠣᠭᠠᠷᠠᠢ᠃");
    assert!(ok_proh.issues.is_empty(), "{:?}", ok_proh.issues);

    // 陈述前置否定词 ᠦᠯᠦ / ᠡᠰᠡ + 显式祈使词尾 / 带格静词 -> 触发冲突
    let bad_ind1 = engine.analyze_grammar("ᠲᠡᠷᠡ ᠦᠯᠦ ᠶᠠᠪᠤᠲᠤᠭᠠᠢ᠃");
    assert_eq!(bad_ind1.issues.len(), 1);
    assert_eq!(
        bad_ind1.issues[0].rule,
        GrammarRule::IndicativeNegationConflict
    );

    let bad_ind2 = engine.analyze_grammar("ᠡᠰᠡ ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ ᠪᠠᠶᠢᠨ\u{180e}ᠠ᠃");
    assert_eq!(bad_ind2.issues.len(), 1);
    assert_eq!(
        bad_ind2.issues[0].rule,
        GrammarRule::IndicativeNegationConflict
    );

    // 陈述前置否定词 + 形动词 / 陈述终结词尾 + 名词 + ᠦᠭᠡᠢ -> 合法放行
    let ok_ind = engine
        .analyze_grammar("ᠲᠡᠷᠡ ᠦᠯᠦ ᠮᠡᠳᠡᠬᠦ ᠪᠥᠭᠡᠳ ᠡᠰᠡ ᠢᠷᠡᠪᠡ᠃ ᠬᠡᠯᠡᠬᠦ\u{202f}ᠶᠢᠨ ᠠᠷᠭ\u{180e}ᠠ ᠦᠭᠡᠢ᠃");
    assert!(ok_ind.issues.is_empty(), "{:?}", ok_ind.issues);
}

#[test]
fn voice_algebra_and_valency_constraints() {
    let engine = Engine::embedded().unwrap();
    assert!(engine.valency().len() >= 100);

    // 被动态（无使动态）支配显式宾格 -> 触发配价代数冲突
    let bad_pass = engine.analyze_grammar("ᠨᠣᠮ\u{202f}ᠢ ᠤᠩᠰᠢᠭᠳᠠᠪᠠ᠃");
    assert_eq!(bad_pass.issues.len(), 1);
    assert_eq!(bad_pass.issues[0].rule, GrammarRule::PassiveWithAccusative);

    // 被动态 + 与位格施事 -> 合法
    let ok_pass = engine.analyze_grammar("ᠨᠣᠮ ᠪᠠᠭᠰᠢ\u{202f}ᠳᠤ ᠤᠩᠰᠢᠭᠳᠠᠪᠠ᠃");
    assert!(ok_pass.issues.is_empty());

    // 被动态 + 使动态（+pass+caus 增价恢复宾格槽）-> 合法
    let ok_pass_caus = engine.analyze_grammar("ᠨᠣᠮ\u{202f}ᠢ ᠤᠩᠰᠢᠭᠳᠠᠭᠤᠯᠪᠠ᠃");
    assert!(ok_pass_caus.issues.is_empty());

    // 纯不及物动词（无使动态）支配非时间名词宾格 -> 触发配价冲突
    let bad_intr = engine.analyze_grammar("ᠪᠠᠭᠰᠢ ᠨᠣᠮ\u{202f}ᠢ ᠠᠮᠢᠳᠤᠷᠠᠪᠠ᠃");
    assert_eq!(bad_intr.issues.len(), 1);
    assert_eq!(
        bad_intr.issues[0].rule,
        GrammarRule::IntransitiveWithAccusative
    );

    // 纯不及物动词 + 使动态后缀（+caus 增价）支配宾格 -> 合法
    let ok_intr_caus = engine.analyze_grammar("ᠪᠠᠭᠰᠢ ᠠᠵᠢᠯ\u{202f}ᠢ ᠳᠡᠭᠡᠭᠰᠢᠯᠡᠭᠦᠯᠪᠡ᠃");
    assert!(ok_intr_caus.issues.is_empty());

    // 纯不及物动词 + 时间度量名词宾格状语 -> 合法豁免
    let ok_temporal = engine.analyze_grammar("ᠭᠤᠷᠪᠠᠨ ᠵᠢᠯ\u{202f}ᠢ ᠠᠮᠢᠳᠤᠷᠠᠪᠠ᠃");
    assert!(ok_temporal.issues.is_empty());

    // 副动词小句前置宾格跨块投射到主句及物动词 -> 合法放行
    let ok_cross_cvb = engine.analyze_grammar("ᠨᠣᠮ\u{202f}ᠢ ᠭᠡᠷ\u{202f}ᠲᠦ ᠣᠷᠣᠵᠤ ᠤᠩᠰᠢᠪᠠ᠃");
    assert!(ok_cross_cvb.issues.is_empty());
}

#[test]
fn robustness_with_unknown_and_loan_words_and_fix_pipeline() {
    let engine = Engine::embedded().unwrap();

    // 含外来词字母专名与未登录新词时不连坐误报
    let loan = engine.analyze_grammar("ᠺᠸᠠᠨᠲ᠋\u{202f}ᠤᠨ ᠹᠢᠽᠢᠺ ᠪᠦᠦ ᠽᠢᠭᠮᠠᠯᠠ᠃ ᠸᠠᠨ ᠪᠦᠦ ᠯᠦᠩ ᠢᠷᠡᠪᠡ᠃");
    assert!(loan.issues.is_empty(), "{:?}", loan.issues);

    // `fix` 开启 `grammar: true` 时联动执行正字法、分隔符与句法铁律修复
    let opts = FixOptions {
        grammar: true,
        ..FixOptions::default()
    };
    let rep = engine.fix_text("ᠭᠠᠵᠠᠷ ᠳᠤ ᠨᠣᠮ\u{202f}ᠤᠨ\u{202f}ᠤ ᠰᠠᠩ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ᠃", &opts);
    assert_eq!(rep.text, "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ ᠨᠣᠮ\u{202f}ᠤᠨ ᠰᠠᠩ ᠢᠷᠡᠭᠰᠡᠨ ᠦᠭᠡᠢ᠃");
    assert!(rep.edits.iter().any(|e| e.stage == FixStage::Grammar));
}

#[test]
fn input_conventions_are_normalized_before_analysis() {
    let engine = Engine::embedded().unwrap();
    let expect = "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ ᠨᠣᠮ\u{202f}ᠤᠨ ᠰᠠᠩ ᠢᠷᠡᠭᠰᠡᠨ ᠦᠭᠡᠢ᠃";

    // 普通空格分写、MVS 连写与蒙科立编码三种输入得到同一结果
    let plain = engine.analyze_grammar("ᠭᠠᠵᠠᠷ ᠳᠤ ᠨᠣᠮ ᠤᠨ ᠤ ᠰᠠᠩ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ᠃");
    assert_eq!(plain.fixed_text, expect);
    let mvs = engine.analyze_grammar("ᠭᠠᠵᠠᠷ\u{180e}ᠳᠤ ᠨᠣᠮ\u{180e}ᠤᠨ\u{180e}ᠤ ᠰᠠᠩ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ᠃");
    assert_eq!(mvs.fixed_text, expect);
    let pua =
        mn_orthography::encoding::convert_unicode_to_menksoft("ᠭᠠᠵᠠᠷ ᠳᠤ ᠨᠣᠮ ᠤᠨ ᠤ ᠰᠠᠩ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ᠃");
    assert_eq!(engine.analyze_grammar(&pua).fixed_text, expect);
}

#[test]
fn hard_rules_downgrade_to_suggestions_when_evidence_is_weak() {
    let engine = Engine::embedded().unwrap();

    // 未确认词干（OCR 将词尾 ᠨ 误识为 ᠠ）：给出建议但不改写
    let rep = engine.analyze_grammar("ᠲᠡᠭᠤᠠ ᠤ ᠬᠥᠪᠴᠢ");
    assert_eq!(rep.fixed_text, "ᠲᠡᠭᠤᠠ\u{202f}ᠤ ᠬᠥᠪᠴᠢ");
    assert_eq!(rep.issues.len(), 1);
    assert_eq!(rep.issues[0].severity, GrammarSeverity::Soft);
    assert!(rep.issues[0].replacement.is_some());

    // 外来词字母词干：仅建议
    let loan = engine.analyze_grammar("ᠺᠣᠮᠫᠢᠦ᠋ᠲ᠋ᠧᠷ ᠤᠨ ᠳᠡᠯᠭᠡᠴᠡ");
    assert!(loan.fixed_text.starts_with("ᠺᠣᠮᠫᠢᠦ᠋ᠲ᠋ᠧᠷ\u{202f}ᠤᠨ"));
    assert!(loan
        .issues
        .iter()
        .all(|i| i.severity == GrammarSeverity::Soft));

    // 副动词之后的 ᠲᠦᠷ 是独立词“暂时”，不按书面语与位格改写
    let tur = engine.analyze_grammar("ᠪᠣᠯᠪᠠᠴᠤ\u{202f}ᠲᠦᠷ ᠵᠠᠭᠤᠷ\u{180e}ᠠ ᠪᠠᠶᠢᠪᠠ᠃");
    assert!(tur.fixed_text.contains("ᠪᠣᠯᠪᠠᠴᠤ\u{202f}ᠲᠦᠷ"));
    assert!(tur
        .issues
        .iter()
        .all(|i| i.severity == GrammarSeverity::Soft));

    // 相邻不同核心格（宾格 + 独立词 ᠲᠦᠷ）不删词；带 FVS 的音译音节不当作重复格
    let keep = engine.analyze_grammar("ᠡᠭᠦᠨ\u{202f}ᠢ\u{202f}ᠲᠦᠷ ᠵᠠᠮ\u{202f}ᠤᠨ\u{202f}ᠦ᠋ ᠯᠢᠩ");
    assert_eq!(
        keep.fixed_text,
        "ᠡᠭᠦᠨ\u{202f}ᠢ\u{202f}ᠲᠦᠷ ᠵᠠᠮ\u{202f}ᠤᠨ\u{202f}ᠦ᠋ ᠯᠢᠩ"
    );
    assert!(keep
        .issues
        .iter()
        .all(|i| i.rule == GrammarRule::DuplicateCaseStack && i.severity == GrammarSeverity::Soft));

    // 仅 ᠶ/ᠢ 写法差异不属语法问题
    let iy = engine.analyze_grammar("ᠣᠨᠴᠠᠯᠢᠭ\u{202f}ᠲᠠᠶ ᠤᠴᠢᠷ");
    assert!(iy.issues.is_empty(), "{:?}", iy.issues);
}
