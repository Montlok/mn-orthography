//! 传统蒙古文形式约束语法引擎：
//! 位掩码形态歧义集、小句块切分、消去规则、铁律修复与句法诊断。

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::model::Engine;
use crate::morph::{Category, StemKind};
use crate::rules::{
    definite_class, has_loan_letter, particle_case, particle_form_raw, split_token_punctuation,
    split_word, standard_iy, vowel_class, ParticleCase, VowelClass,
};
use crate::shaping::{has_non_palatal_front_velar, is_variation_selector, lookup_form, MVS, NNBSP};
use crate::translit::tr;

/// 内置动词配价表（由多分片后验上界离线归纳）。
pub const VALENCY_TSV: &str = include_str!("../data/morph/valency.tsv");

// ── 形态与句法属性位掩码 ──

pub const TAG_NOMINAL: u64 = 1 << 0;
pub const TAG_VERBAL: u64 = 1 << 1;
pub const TAG_PARTICLE: u64 = 1 << 2;
pub const TAG_UNKNOWN: u64 = 1 << 3;

pub const TAG_CASE_GEN: u64 = 1 << 4;
pub const TAG_CASE_ACC: u64 = 1 << 5;
pub const TAG_CASE_DAT: u64 = 1 << 6;
pub const TAG_CASE_ABL: u64 = 1 << 7;
pub const TAG_CASE_INS: u64 = 1 << 8;
pub const TAG_CASE_COM: u64 = 1 << 9;
pub const TAG_CASE_DIR: u64 = 1 << 10;
pub const TAG_REFL: u64 = 1 << 11;
pub const TAG_POSS: u64 = 1 << 12;
pub const TAG_PLURAL: u64 = 1 << 13;

pub const TAG_FINITE: u64 = 1 << 14;
pub const TAG_IMPERATIVE: u64 = 1 << 15;
pub const TAG_PARTICIPLE: u64 = 1 << 16;
pub const TAG_CONVERB: u64 = 1 << 17;

pub const TAG_VOICE_CAUS: u64 = 1 << 18;
pub const TAG_VOICE_PASS: u64 = 1 << 19;
pub const TAG_INTRANS_ROOT: u64 = 1 << 20;

pub const TAG_NEG_IND: u64 = 1 << 21; // ᠦᠯᠦ / ᠡᠰᠡ
pub const TAG_NEG_IMP: u64 = 1 << 22; // ᠪᠦᠦ / ᠪᠢᠲᠡᠭᠡᠢ
pub const TAG_NEG_POST: u64 = 1 << 23; // ᠦᠭᠡᠢ / ᠪᠤᠰᠤ / ᠪᠢᠰᠢ

const ANY_CASE_MASK: u64 = TAG_CASE_GEN
    | TAG_CASE_ACC
    | TAG_CASE_DAT
    | TAG_CASE_ABL
    | TAG_CASE_INS
    | TAG_CASE_COM
    | TAG_CASE_DIR;

/// 动词词根基础配价类别。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValencyKind {
    /// 纯不及物动词根。
    Intrans,
    /// 支配与位格的不及物动词根。
    IntransDat,
    /// 支配从比格的不及物动词根。
    IntransAbl,
}

/// 动词配价词典。
pub struct ValencyLexicon {
    map: HashMap<String, ValencyKind>,
}

impl ValencyLexicon {
    pub fn embedded() -> Self {
        Self::from_tsv(VALENCY_TSV)
    }

    pub fn from_tsv(text: &str) -> Self {
        let mut map = HashMap::new();
        for (i, line) in text.lines().enumerate() {
            if i == 0 && line.starts_with("stem\t") {
                continue;
            }
            let mut it = line.split('\t');
            let (Some(stem), Some(kind)) = (it.next(), it.next()) else {
                continue;
            };
            let vk = match kind {
                "intrans" => ValencyKind::Intrans,
                "intrans_dat" => ValencyKind::IntransDat,
                "intrans_abl" => ValencyKind::IntransAbl,
                _ => continue,
            };
            map.insert(stem.to_string(), vk);
        }
        Self { map }
    }

    pub fn get(&self, stem: &str) -> Option<ValencyKind> {
        self.map.get(stem).copied()
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// 规则严重等级。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarSeverity {
    /// 跨文体恒成立的形态/音变/句法铁律，支持确定性自动修复。
    Hard,
    /// 局部句法配价或词类接续冲突诊断，提示复核而不静默改词。
    Soft,
}

/// 语法规则标识。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum GrammarRule {
    /// 格/复数/反身附加成分的词干末音或阴阳和谐变体不合规范（铁律）。
    CaseAllomorphMismatch,
    /// 同一名词性词元上重复堆叠互斥格附加成分（铁律）。
    DuplicateCaseStack,
    /// 祈使否定词 `ᠪᠦᠦ / ᠪᠢᠲᠡᠭᠡᠢ` 后接陈述终结词尾、形动词或静词而非祈使形式（铁律/诊断）。
    ProhibitiveMoodConflict,
    /// 陈述前置否定词 `ᠦᠯᠦ / ᠡᠰᠡ` 后接祈使形式或纯格标静词而非动词形式（铁律/诊断）。
    IndicativeNegationConflict,
    /// 后置否定词 `ᠦᠭᠡᠢ` 直接后置于陈述终结词尾或祈使词尾之后（铁律）。
    PostNegationFiniteConflict,
    /// 被动态动词（无使动态增价后缀）紧邻支配显式宾格（配价代数冲突）。
    PassiveWithAccusative,
    /// 纯不及物动词（无使动态增价后缀）紧邻支配显式宾格（配价词典冲突）。
    IntransitiveWithAccusative,
}

impl GrammarRule {
    pub fn severity(self) -> GrammarSeverity {
        match self {
            Self::CaseAllomorphMismatch
            | Self::DuplicateCaseStack
            | Self::PostNegationFiniteConflict => GrammarSeverity::Hard,
            Self::ProhibitiveMoodConflict
            | Self::IndicativeNegationConflict
            | Self::PassiveWithAccusative
            | Self::IntransitiveWithAccusative => GrammarSeverity::Soft,
        }
    }

    pub fn code(self) -> &'static str {
        match self {
            Self::CaseAllomorphMismatch => "case_allomorph_mismatch",
            Self::DuplicateCaseStack => "duplicate_case_stack",
            Self::ProhibitiveMoodConflict => "prohibitive_mood_conflict",
            Self::IndicativeNegationConflict => "indicative_negation_conflict",
            Self::PostNegationFiniteConflict => "post_negation_finite_conflict",
            Self::PassiveWithAccusative => "passive_with_accusative",
            Self::IntransitiveWithAccusative => "intransitive_with_accusative",
        }
    }
}

/// 单条语法诊断或修复项。
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct GrammarIssue {
    /// 触发规则。
    pub rule: GrammarRule,
    /// 严重等级（`hard` / `soft`）。
    pub severity: GrammarSeverity,
    /// 词元在句或文本中的序号（0 起始）。
    pub token_index: usize,
    /// 关联的另一词元序号（如否定词或前置宾格词元）。
    pub related_token_index: Option<usize>,
    /// 原词形。
    pub span: String,
    /// 拉丁转写。
    pub latin: String,
    /// 确定性修复建议（仅当存在唯一确定修复时给出）。
    pub replacement: Option<String>,
    /// 简要说明。
    pub message: String,
}

/// 文本语法检查与铁律修复报告。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GrammarReport {
    /// 应用铁律修复后的文本。
    pub fixed_text: String,
    /// 检出的全部铁律与诊断项。
    pub issues: Vec<GrammarIssue>,
}

/// 单个词元的单条形态读法。
#[derive(Clone, Debug)]
struct Reading {
    tags: u64,
    stem: String,
}

/// 句内词元槽位。
struct TokInfo<'a> {
    chunk_idx: usize,
    token_index: usize,
    lead: &'a str,
    core: &'a str,
    trail: &'a str,
    clause_break_after: bool,
    readings: Vec<Reading>,
    union_tags: u64,
    /// 显式分写格附加成分列表（标准化后）。
    detached_cases: Vec<ParticleCase>,
    /// 词内铁律检出结果。
    hard_fix_core: Option<WordFix>,
}

/// 词内规则检出：`apply` 为真时直接改写文本，否则仅给出建议。
struct WordFix {
    rule: GrammarRule,
    fixed: String,
    message: String,
    apply: bool,
}

fn is_clause_punct(trail: &str) -> bool {
    trail.chars().any(|c| {
        matches!(
            c,
            '᠃' | '᠂'
                | '᠄'
                | '᠁'
                | '!'
                | '?'
                | ';'
                | '，'
                | '。'
                | '！'
                | '？'
                | '；'
                | ':'
                | '：'
        )
    })
}

fn strip_letters_only(s: &str) -> String {
    s.chars()
        .filter(|c| ('\u{1820}'..='\u{1878}').contains(c))
        .collect()
}

fn particle_case_to_tag(pc: ParticleCase) -> u64 {
    match pc {
        ParticleCase::Genitive => TAG_CASE_GEN,
        ParticleCase::Accusative => TAG_CASE_ACC,
        ParticleCase::Dative
        | ParticleCase::DativeDur
        | ParticleCase::DativeReflexive
        | ParticleCase::DativePossessive => TAG_CASE_DAT,
        ParticleCase::Ablative | ParticleCase::AblativeRefl => TAG_CASE_ABL,
        ParticleCase::Instrumental => TAG_CASE_INS,
        ParticleCase::Comitative | ParticleCase::ComitativeRefl => TAG_CASE_COM,
        ParticleCase::Reflexive => TAG_REFL,
        ParticleCase::PluralUd | ParticleCase::PluralNugud | ParticleCase::PluralNar => TAG_PLURAL,
        ParticleCase::Attributive | ParticleCase::Interrogative => 0,
    }
}

fn suffix_id_case_tag(id: &str) -> u64 {
    if id.starts_with("gen_") {
        TAG_CASE_GEN
    } else if id.starts_with("acc_") {
        TAG_CASE_ACC
    } else if id.starts_with("dat_") {
        TAG_CASE_DAT
    } else if id.starts_with("abl_") {
        TAG_CASE_ABL
    } else if id.starts_with("ins_") {
        TAG_CASE_INS
    } else if id.starts_with("com_") {
        TAG_CASE_COM
    } else if id.starts_with("dir_") {
        TAG_CASE_DIR
    } else {
        0
    }
}

/// 词内出现 `ᠠ/ᠡ/ᠣ/ᠥ` 直接跟在元音之后：本族词音系不允许，常见于 OCR 将词尾 `ᠨ` 误识为 `ᠠ`。
fn has_illegal_vowel_cluster(stem: &str) -> bool {
    let mut prev_vowel = false;
    for c in stem.chars() {
        let v = matches!(c, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ');
        if prev_vowel && matches!(c, 'ᠠ' | 'ᠡ' | 'ᠣ' | 'ᠥ') {
            return true;
        }
        prev_vowel = v;
    }
    false
}

/// 附加成分是否为其所属格的规范书写形式之一（不带 FVS，`ᠶ/ᠢ` 按标准写法比较）。
fn is_canonical_particle_form(sf: &str) -> bool {
    use crate::rules::{to_front_str, FinalSound};
    if sf.chars().any(is_variation_selector) {
        return false;
    }
    let Some(pc) = particle_case(sf) else {
        return false;
    };
    let plain = standard_iy(&lookup_form(sf).0);
    [
        FinalSound::Vowel,
        FinalSound::N,
        FinalSound::SonorantD,
        FinalSound::ObstruentT,
    ]
    .iter()
    .any(|&fs| {
        let back = pc.back_allomorph(fs);
        plain == back || plain == to_front_str(back)
    })
}

/// 判断两个格附加成分是否属于互斥重复堆叠（排除合法的属格+向格等复合后置情形，仅拦截同格重复或核心论元格连叠）。
fn is_duplicate_case_pair(a: ParticleCase, b: ParticleCase) -> bool {
    use ParticleCase as P;
    if a == b {
        return true;
    }
    let core_arg = |p: P| {
        matches!(
            p,
            P::Accusative | P::Dative | P::DativeDur | P::Ablative | P::Instrumental
        )
    };
    core_arg(a) && core_arg(b)
}

/// 时间/度量名词豁免表：这类名词带宾格常作持续时间或距离状语（如 `ᠨᠢᠭᠡ ᠡᠳᠦᠷ ᠢ ᠥнгᠡᠷᠡᠭᠡᠪᠡ` / `ᠭᠤᠷᠪᠠᠨ ᠵᠢᠯ ᠢ`），可合法修饰不及物动词。
fn is_temporal_or_measure_noun(stem: &str) -> bool {
    matches!(
        stem,
        "ᠡᠳᠦᠷ"
            | "ᠰᠥᠨᠢ"
            | "ᠵᠢᠯ"
            | "ᠣᠨ"
            | "ᠰᠠᠷᠠ"
            | "ᠴᠠᠭ"
            | "ᠮᠢᠨᠦ᠋ᠲ"
            | "ᠦᠶ᠎ᠡ"
            | "ᠤᠳᠠᠭ᠎ᠠ"
            | "ᠭᠠᠵᠠᠷ"
            | "ᠵᠠᠮ"
            | "ᠨᠠᠰᠤ"
            | "ᠨᠠᠰᠤᠨ"
            | "ᠬᠣᠨᠣᠭ"
            | "ᠭᠠᠷᠠᠭ"
            | "ᠤᠯᠠᠷᠢᠯ"
    )
}

impl Engine {
    /// 对输入文本执行形式约束语法检查与铁律修复。
    ///
    /// 输入先经编码转换、控制符清理与附加成分分隔符统一，再进入分析；
    /// `fixed_text` 为统一后并应用铁律修复的文本。
    pub fn analyze_grammar(&self, text: &str) -> GrammarReport {
        let valency = self.valency();
        let (grammar_auto, morph_lex) = self.morph();

        let normalized = self.normalize_for_grammar(text);
        let text = normalized.as_str();
        let chunks = Self::split_whitespace_preserving(text);
        let mut out_chunks: Vec<String> = chunks.iter().map(|(_, s)| (*s).to_string()).collect();

        let mut toks: Vec<TokInfo<'_>> = Vec::new();
        let mut tok_idx = 0usize;
        for (ci, &(is_ws, seg)) in chunks.iter().enumerate() {
            if is_ws || seg.is_empty() {
                continue;
            }
            let (lead, core, trail) = split_token_punctuation(seg);
            if core.is_empty() {
                continue;
            }
            let break_after = is_clause_punct(trail) || seg.contains('\n');
            let mut info = self.build_token_readings(
                ci,
                tok_idx,
                lead,
                core,
                trail,
                break_after,
                grammar_auto,
                morph_lex,
                valency,
            );
            // 句子换行也断小句块
            if ci + 1 < chunks.len() && chunks[ci + 1].0 && chunks[ci + 1].1.contains('\n') {
                info.clause_break_after = true;
            }
            toks.push(info);
            tok_idx += 1;
        }

        let mut issues: Vec<GrammarIssue> = Vec::new();

        // 阶段 1：词内格音变与重复格堆叠；词干已确认时直接改写，否则仅给建议
        for t in &toks {
            if let Some(wf) = &t.hard_fix_core {
                if wf.apply {
                    out_chunks[t.chunk_idx] = format!("{}{}{}", t.lead, wf.fixed, t.trail);
                }
                issues.push(GrammarIssue {
                    rule: wf.rule,
                    severity: if wf.apply {
                        GrammarSeverity::Hard
                    } else {
                        GrammarSeverity::Soft
                    },
                    token_index: t.token_index,
                    related_token_index: None,
                    span: t.core.to_string(),
                    latin: tr(t.core),
                    replacement: Some(wf.fixed.clone()),
                    message: wf.message.clone(),
                });
            }
        }

        // 阶段 2：按标点切分大句，在句内执行消去法与小句块约束校验
        let mut start = 0usize;
        while start < toks.len() {
            let mut end = start;
            while end < toks.len() && !toks[end].clause_break_after {
                end += 1;
            }
            let slice_end = (end + 1).min(toks.len());
            self.check_clause_slice(&toks[start..slice_end], &mut out_chunks, &mut issues);
            start = slice_end;
        }

        issues.sort_by_key(|it| (it.token_index, it.rule.code()));
        GrammarReport {
            fixed_text: out_chunks.concat(),
            issues,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_token_readings<'a>(
        &self,
        chunk_idx: usize,
        token_index: usize,
        lead: &'a str,
        core: &'a str,
        trail: &'a str,
        clause_break_after: bool,
        grammar_auto: &crate::morph::Grammar,
        morph_lex: &crate::morph::Lexicon,
        valency: &ValencyLexicon,
    ) -> TokInfo<'a> {
        let seps: Vec<char> = core.chars().filter(|&c| c == MVS || c == NNBSP).collect();
        let core_mvs = core.replace(NNBSP, "\u{180e}");
        let (stem_raw, suffixes_raw) = split_word(&core_mvs);
        let (plain_stem, _) = lookup_form(&stem_raw);
        let norm_stem = standard_iy(&plain_stem);
        let clean_stem = strip_letters_only(&norm_stem);

        let mut detached_cases = Vec::new();
        for sf in &suffixes_raw {
            if let Some(pc) = particle_case(sf) {
                detached_cases.push(pc);
            }
        }

        // 词干确认状态决定铁律是否直接改写：未登录词干、外来词、
        // 含非法元音连缀的词干（多为 OCR 误识）或带 FVS 的附加成分（多为音译音节）仅给建议
        let suffix_has_fvs = suffixes_raw
            .iter()
            .any(|s| s.chars().any(is_variation_selector));
        let stem_trusted = !clean_stem.is_empty()
            && !suffix_has_fvs
            && !has_loan_letter(&norm_stem)
            && !has_illegal_vowel_cluster(&clean_stem)
            && self.stem_confirmed(&norm_stem);

        // 词内规则 1：重复格附加成分堆叠。同一格重复（`ᠤᠨ ᠤ`、`ᠲᠠᠢ ᠲᠠᠢ`）直接去重；
        // 不同核心格相邻（`ᠢ ᠲᠦᠷ`）时后项可能是独立词，仅提示
        let mut hard_fix_core: Option<WordFix> = None;
        if suffixes_raw.len() >= 2 {
            let mut dedup_sufs: Vec<String> = Vec::with_capacity(suffixes_raw.len());
            let mut dedup_seps: Vec<char> = Vec::with_capacity(seps.len());
            let stem_sep_count = stem_raw.chars().filter(|&c| c == MVS || c == NNBSP).count();
            for c in seps.iter().take(stem_sep_count) {
                dedup_seps.push(*c);
            }
            let mut prev_pc: Option<ParticleCase> = None;
            let mut dropped_dup = false;
            let mut same_case_only = true;
            for (si, sf) in suffixes_raw.iter().enumerate() {
                let cur_pc = particle_case(sf);
                let sep_ch = seps.get(stem_sep_count + si).copied().unwrap_or(NNBSP);
                if let (Some(a), Some(b)) = (prev_pc, cur_pc) {
                    if is_duplicate_case_pair(a, b) {
                        dropped_dup = true;
                        // 后项须为该格的规范书写形式且不带 FVS，否则可能是音译音节或独立词
                        if a != b || !is_canonical_particle_form(sf) {
                            same_case_only = false;
                        }
                        continue;
                    }
                }
                prev_pc = cur_pc;
                dedup_sufs.push(sf.clone());
                dedup_seps.push(sep_ch);
            }
            if dropped_dup {
                let fixed_sufs = self.standard_suffixes_opts(&stem_raw, &dedup_sufs, true, false);
                let rebuilt = rebuild_with_seps(&stem_raw, &fixed_sufs, &dedup_seps);
                hard_fix_core = Some(WordFix {
                    rule: GrammarRule::DuplicateCaseStack,
                    fixed: rebuilt,
                    message: if same_case_only {
                        "同一词元重复堆叠同一格附加成分".to_string()
                    } else {
                        "相邻核心格附加成分互斥，后项或为独立词".to_string()
                    },
                    apply: same_case_only,
                });
            }
        }

        // 检查词内铁律 2：分写格附加成分的词干末音变体与元音和谐（如 `ᠭᠠᠵᠠᠷ ᠳᠤ -> ᠭᠠᠵᠠᠷ ᠲᠤ`、`ᠦᠨᠳᠦᠰᠦᠨ ᠤᠨ -> ᠦᠨᠳᠦᠰᠦᠨ ᠦ`）
        if hard_fix_core.is_none() && !suffixes_raw.is_empty() && !clean_stem.is_empty() {
            let stem_class =
                if definite_class(&stem_raw).is_none() && has_non_palatal_front_velar(&stem_raw) {
                    VowelClass::Front
                } else {
                    vowel_class(&stem_raw)
                };
            let mut base = stem_raw.clone();
            let mut fixed_sufs = Vec::with_capacity(suffixes_raw.len());
            let mut any_case_changed = false;
            // 改动的附加成分须本身是规范格形式，且不属书面语 `-ᠳᠤᠷ/-ᠲᠦᠷ` 族（现代文本中多为独立词）
            let mut changed_forms_trusted = true;
            for sf in &suffixes_raw {
                let fixed = if let Some(pc) = particle_case(sf) {
                    let f = particle_form_raw(sf, &base, stem_class, true, false);
                    if standard_iy(&f) != standard_iy(sf) {
                        any_case_changed = true;
                        if pc == ParticleCase::DativeDur || !is_canonical_particle_form(sf) {
                            changed_forms_trusted = false;
                        }
                    }
                    f
                } else {
                    self.harmonize_suffix_raw(sf, stem_class)
                };
                base.push_str(&fixed);
                fixed_sufs.push(fixed);
            }
            if any_case_changed {
                let rebuilt = rebuild_with_seps(&stem_raw, &fixed_sufs, &seps);
                if rebuilt != core {
                    // 词干须具静词性读法：副动词、终结形式与小品词之后不接格附加成分
                    let stem_nominal =
                        self.stem_has_nominal_reading(&clean_stem, grammar_auto, morph_lex);
                    let apply = stem_trusted && changed_forms_trusted && stem_nominal;
                    hard_fix_core = Some(WordFix {
                        rule: GrammarRule::CaseAllomorphMismatch,
                        fixed: rebuilt,
                        message: if apply {
                            "附加成分变体与词干末音或元音和谐不一致".to_string()
                        } else {
                            "附加成分变体与词干末音或元音和谐不一致，前接词或附加成分待确认"
                                .to_string()
                        },
                        apply,
                    });
                }
            }
        }

        // 构建全歧义形态读法集：保留合法读法，未登录词按后缀打格位并标未知以保障鲁棒性
        let mut readings: Vec<Reading> = Vec::new();

        // 封闭类否定词识别（直接锁定为唯一确定性功能词读法，不被零后缀名词词表条目污染）
        let mut is_closed_neg = false;
        if suffixes_raw.is_empty() {
            match clean_stem.as_str() {
                "ᠦᠯᠦ" | "ᠡᠰᠡ" => {
                    readings.push(Reading {
                        tags: TAG_NEG_IND | TAG_PARTICLE,
                        stem: clean_stem.clone(),
                    });
                    is_closed_neg = true;
                }
                "ᠪᠦᠦ" | "ᠪᠢᠲᠡᠭᠡᠢ" | "ᠪᠢᠲᠡᠭᠡᠶ" => {
                    readings.push(Reading {
                        tags: TAG_NEG_IMP | TAG_PARTICLE,
                        stem: clean_stem.clone(),
                    });
                    is_closed_neg = true;
                }
                "ᠦᠭᠡᠢ" | "ᠦᠭᠡᠶ" | "ᠪᠤᠰᠤ" | "ᠪᠢᠰᠢ" => {
                    readings.push(Reading {
                        tags: TAG_NEG_POST | TAG_PARTICLE | TAG_NOMINAL,
                        stem: clean_stem.clone(),
                    });
                    is_closed_neg = true;
                }
                _ => {}
            }
        }

        // 外接分写后缀贡献的句法位
        let mut outer_tags = 0u64;
        for sf in &suffixes_raw {
            if let Some(pc) = particle_case(sf) {
                outer_tags |= particle_case_to_tag(pc);
            } else {
                let sp = strip_letters_only(&standard_iy(&lookup_form(sf).0));
                if matches!(
                    sp.as_str(),
                    "ᠨᠢ" | "ᠢᠨᠤ" | "ᠮᠢᠨᠢ" | "ᠴᠢᠨᠢ" | "ᠮᠠᠨᠢ" | "ᠲᠠᠨᠢ" | "ᠠᠨᠤ"
                ) {
                    outer_tags |= TAG_POSS;
                } else if matches!(sp.as_str(), "ᠦᠭᠡᠢ" | "ᠦᠭᠡᠶ") {
                    outer_tags |= TAG_NEG_POST;
                }
            }
        }

        let has_formal_or_dict_noun = self.formal_stems.get(&norm_stem).copied().unwrap_or(0) >= 3
            || self.gege_attested.contains_key(&norm_stem)
            || stem_raw.contains(MVS);

        if !is_closed_neg && !clean_stem.is_empty() {
            let ranked = grammar_auto.analyze_ranked(&clean_stem, morph_lex);
            let known_analyses: Vec<_> = ranked
                .iter()
                .filter(|r| r.stem_known && !r.analysis.chain.iter().any(|s| s.glued))
                .collect();

            if !known_analyses.is_empty() {
                let best_score = known_analyses[0].score;
                for r in known_analyses {
                    // 保留得分在最优读法 4.5 分以内的所有合法形态读法作为歧义集
                    if best_score - r.score > 4.5 && !readings.is_empty() {
                        continue;
                    }
                    let mut tags = outer_tags;
                    let a = &r.analysis;
                    if a.chain.is_empty() {
                        if let Some(si) = morph_lex.get(&a.stem) {
                            match si.kind {
                                StemKind::Nominal => tags |= TAG_NOMINAL,
                                StemKind::Verb => {
                                    // 动词光杆为第二人称祈使式；若外接格后缀或正式词表确认存在独立静词用法（如 `ᠠᠷᠭ᠎ᠠ`、`ᠡᠪ`），同时纳入静词读法
                                    if outer_tags & ANY_CASE_MASK != 0 {
                                        tags |= TAG_NOMINAL;
                                    } else {
                                        tags |= TAG_VERBAL | TAG_IMPERATIVE;
                                        if has_formal_or_dict_noun {
                                            tags |= TAG_NOMINAL;
                                        }
                                    }
                                }
                                StemKind::Any => {
                                    tags |= TAG_NOMINAL;
                                    if outer_tags & ANY_CASE_MASK == 0 {
                                        tags |= TAG_VERBAL | TAG_IMPERATIVE;
                                    }
                                }
                                StemKind::Closed => tags |= TAG_PARTICLE,
                            }
                        } else {
                            tags |= TAG_NOMINAL;
                        }
                    } else {
                        for seg in &a.chain {
                            let rule = grammar_auto.rule(seg.rule);
                            if rule.id.starts_with("caus_") {
                                tags |= TAG_VOICE_CAUS;
                            } else if rule.id.starts_with("pass_") {
                                tags |= TAG_VOICE_PASS;
                            }
                            tags |= suffix_id_case_tag(&rule.id);
                        }
                        let last_rule = grammar_auto.rule(a.chain.last().unwrap().rule);
                        match last_rule.category {
                            Category::VerbFiniteTense => tags |= TAG_VERBAL | TAG_FINITE,
                            Category::VerbMood => tags |= TAG_VERBAL | TAG_IMPERATIVE,
                            Category::Converb => tags |= TAG_VERBAL | TAG_CONVERB,
                            Category::Participle => {
                                // 形动词兼具动词论元支配力与静词句法槽位（可带格、可接 ᠦᠭᠡᠢ、可作谓语/定语）
                                tags |= TAG_VERBAL | TAG_PARTICIPLE | TAG_NOMINAL;
                            }
                            Category::VerbVoice
                            | Category::VerbAspect
                            | Category::DerivVerbFromNoun
                            | Category::DerivVerbFromVerb => {
                                if outer_tags & ANY_CASE_MASK != 0 {
                                    tags |= TAG_NOMINAL;
                                } else {
                                    tags |= TAG_VERBAL | TAG_IMPERATIVE;
                                }
                            }
                            Category::Particle => tags |= TAG_PARTICLE,
                            _ => tags |= TAG_NOMINAL,
                        }
                    }

                    // 标注词根基础配价：使动态后缀 `+caus` 增价（消去纯不及物限制），被动态 `+pass` 减价
                    if (tags & TAG_VERBAL != 0)
                        && (tags & TAG_VOICE_CAUS == 0)
                        && valency.get(&a.stem).is_some()
                    {
                        tags |= TAG_INTRANS_ROOT;
                    }
                    readings.push(Reading {
                        tags,
                        stem: a.stem.clone(),
                    });
                }
            } else {
                // 未登录词鲁棒回退：若有分写格后缀则确认为静词论元，否则标 UNKNOWN 兼顾全部可能性以防连坐误报
                let fallback_tags =
                    if outer_tags & (ANY_CASE_MASK | TAG_PLURAL | TAG_REFL | TAG_POSS) != 0 {
                        outer_tags | TAG_NOMINAL | TAG_UNKNOWN
                    } else {
                        outer_tags | TAG_NOMINAL | TAG_VERBAL | TAG_UNKNOWN
                    };
                readings.push(Reading {
                    tags: fallback_tags,
                    stem: clean_stem.clone(),
                });
            }
            // 补入正式词表确认的同形整词静词读法（仅当该词未带显式动词屈折词缀链时生效，如带 MVS 分写元音或词典收录的光杆/构词名词 `ᠠᠷᠭ᠎ᠠ`、`ᠡᠪ`）
            let only_explicit_verbal_inflection = !readings.is_empty()
                && readings.iter().all(|r| {
                    (r.tags & (TAG_FINITE | TAG_IMPERATIVE | TAG_CONVERB) != 0)
                        && (r.tags & (TAG_NOMINAL | TAG_PARTICIPLE) == 0)
                        && r.stem != clean_stem
                });
            if has_formal_or_dict_noun
                && !only_explicit_verbal_inflection
                && !readings.iter().any(|r| r.tags & TAG_NOMINAL != 0)
            {
                readings.push(Reading {
                    tags: outer_tags | TAG_NOMINAL,
                    stem: clean_stem,
                });
            }
        } else if outer_tags != 0 {
            readings.push(Reading {
                tags: outer_tags | TAG_PARTICLE,
                stem: String::new(),
            });
        }

        let mut union_tags = 0u64;
        for r in &readings {
            union_tags |= r.tags;
        }

        TokInfo {
            chunk_idx,
            token_index,
            lead,
            core,
            trail,
            clause_break_after,
            readings,
            union_tags,
            detached_cases,
            hard_fix_core,
        }
    }

    /// 词干是否具静词性读法（可接格附加成分）：排除仅为副动词、终结式、祈使式或小品词的词形。
    fn stem_has_nominal_reading(
        &self,
        clean_stem: &str,
        grammar_auto: &crate::morph::Grammar,
        morph_lex: &crate::morph::Lexicon,
    ) -> bool {
        if matches!(
            clean_stem,
            "ᠪᠠ" | "ᠪᠥᠭᠡᠳ"
                | "ᠴᠤ"
                | "ᠴᠦ"
                | "ᠭᠡᠵᠦ"
                | "ᠭᠡᠳ"
                | "ᠭᠡᠬᠦ"
                | "ᠪᠣᠯᠤᠨ"
                | "ᠪᠤᠶᠤ"
                | "ᠮᠥᠨ"
                | "ᠵᠢᠴᠢ"
        ) {
            return false;
        }
        let ranked = grammar_auto.analyze_ranked(clean_stem, morph_lex);
        let known: Vec<_> = ranked
            .iter()
            .filter(|r| r.stem_known && !r.analysis.chain.iter().any(|s| s.glued))
            .collect();
        if known.is_empty() {
            return true;
        }
        let best = known[0].score;
        known
            .iter()
            .filter(|r| best - r.score <= 4.5)
            .any(|r| match r.analysis.chain.last() {
                None => morph_lex
                    .get(&r.analysis.stem)
                    .map(|i| i.kind != StemKind::Verb)
                    .unwrap_or(true),
                Some(seg) => !matches!(
                    grammar_auto.rule(seg.rule).category,
                    Category::Converb
                        | Category::VerbFiniteTense
                        | Category::VerbMood
                        | Category::VerbVoice
                        | Category::VerbAspect
                        | Category::Particle
                ),
            })
    }

    fn check_clause_slice(
        &self,
        slice: &[TokInfo<'_>],
        out_chunks: &mut [String],
        issues: &mut Vec<GrammarIssue>,
    ) {
        if slice.is_empty() {
            return;
        }

        // ── 规则组 A：否定词与相邻核心词的局部逻辑冲突 ──
        let slice_has_loan = slice.iter().any(|t| has_loan_letter(t.core));
        for i in 0..slice.len() {
            let cur = &slice[i];

            // A1. 祈使否定词 `ᠪᠦᠦ / ᠪᠢᠲᠡᠭᠡᠢ`：在当前小句块内向右查找受其统辖的谓语动词（`ᠪᠦᠦ` 常作汉语音译词音节如“淘宝 `ᠲᠤᠤ ᠪᠦᠦ`”，若小句含外来词字母或 `ᠪᠦᠦ` 不在句首/主语后而紧夹在短音节音译串中则豁免）
            if cur.readings.len() == 1 && (cur.union_tags & TAG_NEG_IMP != 0) && i + 1 < slice.len()
            {
                let is_buu_translit = strip_letters_only(cur.core) == "ᠪᠦᠦ"
                    && (slice_has_loan
                        || (i > 0 && strip_letters_only(slice[i - 1].core).chars().count() <= 4));
                if !is_buu_translit && !has_loan_letter(slice[i + 1].core) {
                    // 在小句块内向右查找谓语（最多 4 个词元）：带格的词元与可作定语的形动词跳过，
                    // 停在第一个仅具动词读法的词上
                    let look_end = (i + 5).min(slice.len());
                    let mut found_verb: Option<&TokInfo<'_>> = None;
                    let mut has_unknown = false;
                    for (ci, cand) in slice.iter().enumerate().take(look_end).skip(i + 1) {
                        if has_loan_letter(cand.core) || (cand.union_tags & TAG_UNKNOWN != 0) {
                            has_unknown = true;
                            break;
                        }
                        if cand.union_tags & TAG_VERBAL == 0 || !cand.detached_cases.is_empty() {
                            continue;
                        }
                        // 形动词位于句末时为谓语，位于句中时视作定语跳过
                        let predicate_position = ci + 1 == slice.len();
                        if cand.union_tags & TAG_IMPERATIVE != 0
                            || cand.union_tags & TAG_CONVERB != 0
                            || cand.union_tags & (TAG_NOMINAL | TAG_PARTICIPLE) == 0
                            || predicate_position
                        {
                            found_verb = Some(cand);
                            break;
                        }
                    }
                    if !has_unknown {
                        if let Some(vtok) = found_verb {
                            let has_imp_or_cvb = vtok.readings.iter().any(|r| {
                                (r.tags & TAG_IMPERATIVE != 0) || (r.tags & TAG_CONVERB != 0)
                            });
                            if !has_imp_or_cvb {
                                issues.push(GrammarIssue {
                                    rule: GrammarRule::ProhibitiveMoodConflict,
                                    severity: GrammarSeverity::Soft,
                                    token_index: vtok.token_index,
                                    related_token_index: Some(cur.token_index),
                                    span: format!("{} ... {}", cur.core, vtok.core),
                                    latin: format!("{} ... {}", tr(cur.core), tr(vtok.core)),
                                    replacement: None,
                                    message: "祈使否定词（ᠪᠦᠦ / ᠪᠢᠲᠡᠭᠡᠢ）统辖的谓语应为祈使式动词，当前动词仅具陈述或形动词读法".to_string(),
                                });
                            }
                        } else if i == 0 && slice.len() == 2 {
                            // 独立双词短句中祈使否定词 `ᠪᠢᠲᠡᠭᠡᠢ` 后仅跟单个带格静词（如 `ᠪᠢᠲᠡᠭᠡᠢ ᠭᠠᠵᠠᠷ ᠲᠤ᠃`；排除无动词列举项如汉语音译年号 `ᠪᠦᠦ ᠲᠢᠶᠠᠨ᠂`）
                            let nxt = &slice[i + 1];
                            if strip_letters_only(cur.core) != "ᠪᠦᠦ"
                                && nxt.union_tags & (TAG_VERBAL | TAG_PARTICLE | TAG_UNKNOWN) == 0
                            {
                                issues.push(GrammarIssue {
                                    rule: GrammarRule::ProhibitiveMoodConflict,
                                    severity: GrammarSeverity::Soft,
                                    token_index: nxt.token_index,
                                    related_token_index: Some(cur.token_index),
                                    span: format!("{} {}", cur.core, nxt.core),
                                    latin: format!("{} {}", tr(cur.core), tr(nxt.core)),
                                    replacement: None,
                                    message: "祈使否定词（ᠪᠢᠲᠡᠭᠡᠢ）后缺少祈使式谓语动词"
                                        .to_string(),
                                });
                            }
                        }
                    }
                }
            }

            // A2. 陈述前置否定词 `ᠦᠯᠦ / ᠡᠰᠡ`：紧邻右侧词必须保留至少一种非纯祈使的动词读法（形动词、副动词或陈述终结词尾）
            if cur.readings.len() == 1 && (cur.union_tags & TAG_NEG_IND != 0) && i + 1 < slice.len()
            {
                let nxt = &slice[i + 1];
                if nxt.union_tags & TAG_UNKNOWN == 0 && !has_loan_letter(nxt.core) {
                    // 排除仅具显式祈使词尾（`imp_*`，不含零词缀词根同形）或纯带格静词的情形
                    let has_valid_verbal = nxt.readings.iter().any(|r| {
                        (r.tags & (TAG_FINITE | TAG_PARTICIPLE | TAG_CONVERB) != 0)
                            && (r.tags & ANY_CASE_MASK == 0 || r.tags & TAG_PARTICIPLE != 0)
                    });
                    let only_explicit_imp_or_cased_noun = !has_valid_verbal
                        && nxt.readings.iter().all(|r| {
                            (r.tags & TAG_IMPERATIVE != 0 && r.stem != strip_letters_only(nxt.core))
                                || (r.tags & ANY_CASE_MASK != 0)
                        });
                    if only_explicit_imp_or_cased_noun {
                        issues.push(GrammarIssue {
                            rule: GrammarRule::IndicativeNegationConflict,
                            severity: GrammarSeverity::Soft,
                            token_index: nxt.token_index,
                            related_token_index: Some(cur.token_index),
                            span: format!("{} {}", cur.core, nxt.core),
                            latin: format!("{} {}", tr(cur.core), tr(nxt.core)),
                            replacement: None,
                            message: "陈述前置否定词（ᠦᠯᠦ / ᠡᠰᠡ）后应接形动词、副动词或陈述动词形式，不能接祈使词尾或格标静词".to_string(),
                        });
                    }
                }
            }

            // A3. 后置否定词 `ᠦᠭᠡᠢ` 直接紧跟在显式陈述终结词尾（`-ᠪᠠ/-ᠯᠠ/-ᠵᠠᠢ/-ᠨᠠ` 等）或显式祈使词尾（`-ᠭᠠᠷᠠᠢ/-ᠲᠤᠭᠠᠢ`）之后
            if i > 0 && cur.readings.len() == 1 && is_bare_ugei(cur.core) {
                let prev = &slice[i - 1];
                if prev.union_tags & TAG_UNKNOWN == 0
                    && prev.detached_cases.is_empty()
                    && !has_loan_letter(prev.core)
                {
                    let prev_clean = strip_letters_only(prev.core);
                    let all_explicit_finite_or_imp = !prev.readings.is_empty()
                        && prev.readings.iter().all(|r| {
                            (r.tags & (TAG_FINITE | TAG_IMPERATIVE) != 0)
                                && (r.tags & (TAG_NOMINAL | TAG_PARTICIPLE) == 0)
                                && r.stem != prev_clean
                        });
                    if all_explicit_finite_or_imp {
                        let repl = suggest_participle_for_ugei(prev, self);
                        if let Some(ref fixed_prev) = repl {
                            out_chunks[prev.chunk_idx] =
                                format!("{}{}{}", prev.lead, fixed_prev, prev.trail);
                        }
                        issues.push(GrammarIssue {
                            rule: GrammarRule::PostNegationFiniteConflict,
                            severity: GrammarSeverity::Hard,
                            token_index: prev.token_index,
                            related_token_index: Some(cur.token_index),
                            span: format!("{} {}", prev.core, cur.core),
                            latin: format!("{} {}", tr(prev.core), tr(cur.core)),
                            replacement: repl.map(|p| format!("{} {}", p, cur.core)),
                            message: "后置否定词 ᠦᠭᠡᠢ 前应使用形动词（如 -ᠭᠰᠠᠨ / -ᠬᠤ / -ᠳᠠᠭ）或静词，不能直接接陈述终结或祈使词尾".to_string(),
                        });
                    }
                }
            }
        }

        // ── 规则组 B：小句块内的态词缀代数与动词配价检查 ──
        // 任何带副动词、终结或祈使读法的词元都闭合小句块（含歧义读法），
        // 宾格只在所属小句块内与句终谓语配对，避免跨块误判。
        let mut chunk_start = 0usize;
        for idx in 0..slice.len() {
            let tok = &slice[idx];
            let closes_chunk = tok.detached_cases.is_empty()
                && tok
                    .readings
                    .iter()
                    .any(|r| r.tags & (TAG_FINITE | TAG_IMPERATIVE | TAG_CONVERB) != 0);
            if !closes_chunk {
                continue;
            }
            let is_unambiguous_clause_verb = (tok.union_tags & TAG_UNKNOWN == 0)
                && !tok.readings.is_empty()
                && tok.readings.iter().all(|r| {
                    (r.tags & (TAG_FINITE | TAG_IMPERATIVE | TAG_CONVERB) != 0)
                        && (r.tags & (TAG_NOMINAL | TAG_PARTICIPLE) == 0)
                });
            if !is_unambiguous_clause_verb {
                chunk_start = idx + 1;
                continue;
            }

            // 只对句终封闭谓语做宾格排他检查：副动词小句中的宾格可能投射到主句及物动词
            let is_sentence_final_verb = idx + 1 == slice.len()
                && tok
                    .readings
                    .iter()
                    .all(|r| r.tags & (TAG_FINITE | TAG_IMPERATIVE) != 0);

            if is_sentence_final_verb && idx > chunk_start {
                // 检查全部合法动词读法是否一致拒绝直接宾格：
                // 1) 被动态且无使动态后缀（`+pass` 且无 `+caus`）
                // 2) 纯不及物词根且无使动态后缀（`TAG_INTRANS_ROOT` 且无 `+caus`）
                let all_passive_no_caus = tok
                    .readings
                    .iter()
                    .all(|r| (r.tags & TAG_VOICE_PASS != 0) && (r.tags & TAG_VOICE_CAUS == 0));
                let all_intrans_no_caus = !all_passive_no_caus
                    && tok.readings.iter().all(|r| {
                        (r.tags & TAG_INTRANS_ROOT != 0) && (r.tags & TAG_VOICE_CAUS == 0)
                    });

                if all_passive_no_caus || all_intrans_no_caus {
                    // 在当前最终小句块 `[chunk_start..idx]` 内，检查是否存在未被块内形动词吸收的显式分写宾格词元
                    let has_intervening_participle = slice[chunk_start..idx].iter().any(|w| {
                        w.union_tags & (TAG_PARTICIPLE | TAG_UNKNOWN) != 0
                            && w.detached_cases.is_empty()
                    });

                    if !has_intervening_participle {
                        for arg in &slice[chunk_start..idx] {
                            let is_explicit_acc = arg.detached_cases.last().copied()
                                == Some(ParticleCase::Accusative);
                            if !is_explicit_acc {
                                continue;
                            }
                            let arg_stem =
                                arg.readings.first().map(|r| r.stem.as_str()).unwrap_or("");
                            if is_temporal_or_measure_noun(arg_stem) {
                                continue;
                            }
                            let rule = if all_passive_no_caus {
                                GrammarRule::PassiveWithAccusative
                            } else {
                                GrammarRule::IntransitiveWithAccusative
                            };
                            let msg = if all_passive_no_caus {
                                "被动态谓语动词（无使动态后缀）不支配显式直接宾格"
                            } else {
                                "不及物谓语动词（无使动态后缀）不支配显式直接宾格"
                            };
                            issues.push(GrammarIssue {
                                rule,
                                severity: GrammarSeverity::Soft,
                                token_index: arg.token_index,
                                related_token_index: Some(tok.token_index),
                                span: format!("{} ... {}", arg.core, tok.core),
                                latin: format!("{} ... {}", tr(arg.core), tr(tok.core)),
                                replacement: None,
                                message: msg.to_string(),
                            });
                        }
                    }
                }
            }

            // 副动词/终结动词闭合当前小句块，开启下一小句块
            chunk_start = idx + 1;
        }
    }
}

fn is_bare_ugei(core: &str) -> bool {
    let clean = strip_letters_only(&standard_iy(&lookup_form(core).0));
    matches!(clean.as_str(), "ᠦᠭᠡᠢ" | "ᠦᠭᠡᠶ") && !core.contains(NNBSP) && !core.contains(MVS)
}

/// 当过去终结词尾 `-ᠪᠠ/-ᠪᠡ/-ᠯᠠ/-ᠯᠡ/-ᠵᠠᠢ/-ᠵᠡᠢ/-ᠴᠠᠢ/-ᠴᠡᠢ` 后误接 `ᠦᠭᠡᠢ` 时，给出对应的完成形动词 `-ᠭᠰᠠᠨ/-ᠭᠰᠡᠨ` 修复形式。
fn suggest_participle_for_ugei(prev: &TokInfo<'_>, engine: &Engine) -> Option<String> {
    if prev.core.chars().any(is_variation_selector) || prev.core.contains(NNBSP) {
        return None;
    }
    let (grammar_auto, morph_lex) = engine.morph();
    let clean = strip_letters_only(&standard_iy(&lookup_form(prev.core).0));
    let ranked = grammar_auto.analyze_ranked(&clean, morph_lex);
    let top = ranked
        .iter()
        .find(|r| r.stem_known && r.analysis.chain.len() == 1)?;
    let seg = &top.analysis.chain[0];
    let rule = grammar_auto.rule(seg.rule);
    if !matches!(
        rule.id.as_str(),
        "fin_ba" | "fin_bai" | "fin_la" | "fin_lai" | "fin_jai" | "fin_juqui"
    ) {
        return None;
    }
    let stem = &top.analysis.stem;
    let info = morph_lex.get(stem)?;
    let cls = definite_class(stem).unwrap_or(VowelClass::Back);
    let consonant_final = stem
        .chars()
        .last()
        .map(|c| !matches!(c, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ' | 'ᠧ'))
        .unwrap_or(false);
    let mut built = stem.clone();
    if consonant_final && info.connect_rate >= 30 {
        built.push(match cls {
            VowelClass::Back => 'ᠤ',
            VowelClass::Front => 'ᠦ',
        });
    }
    built.push_str(match cls {
        VowelClass::Back => "ᠭᠰᠠᠨ",
        VowelClass::Front => "ᠭᠰᠡᠨ",
    });
    if grammar_auto.accepts(&built, morph_lex) {
        Some(built)
    } else {
        None
    }
}

fn rebuild_with_seps(stem: &str, suffixes: &[String], seps: &[char]) -> String {
    let stem_seps = stem.chars().filter(|&c| c == MVS || c == NNBSP).count();
    let mut out = stem.to_string();
    for (i, sf) in suffixes.iter().enumerate() {
        let sep = seps.get(stem_seps + i).copied().unwrap_or(NNBSP);
        out.push(sep);
        out.push_str(sf);
    }
    out
}
