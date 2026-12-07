//! 传统蒙古文六步文本修复（`fix`）：编码转换、传输控制符清理、分隔符统一、冗余控制符精简、同形码位恢复与拼写纠错。

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use crate::encoding::{self, Encoding};
use crate::model::Engine;
use crate::rules::{
    has_loan_letter, particle_case, split_token_punctuation, split_word, standard_iy,
};
use crate::shaping::{is_variation_selector, lookup_form, project_to_raw, MVS, NNBSP};
use crate::translit::tr;

const ZWJ: char = '\u{200d}';
const ZWNJ: char = '\u{200c}';
const TATWEEL: char = '\u{0640}';

/// 原词保留项的默认对数先验权重（在 `dev` 集标定）。
pub const DEFAULT_KEEP_PRIOR: f64 = 3.0;
/// 阶段 3–6 的收敛迭代轮数上限。
const MAX_PASSES: usize = 3;
/// 字形编辑代价权重 λ。
const EDIT_LAMBDA: f64 = 4.0;

/// 附加成分分隔符规范策略。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SeparatorPolicy {
    /// 按 GB/T 25914-2023：附加成分前使用 `NNBSP U+202F`，词尾分写元音前使用 `MVS U+180E`。
    Standard,
    /// 保留输入原有的分隔符码位。
    Keep,
}

/// 拼写纠错模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpellMode {
    /// 关闭拼写纠错。
    Off,
    /// 保留原词并返回候选建议。
    Suggest,
    /// 达到阈值的候选自动替换，其余返回建议。
    Auto,
}

/// `fix` 流水线选项。
#[derive(Clone, Debug)]
pub struct FixOptions {
    /// 启用蒙科立 PUA → Unicode 转换。
    pub encoding: bool,
    /// 启用传输控制符与多余字形控制符清理。
    pub invisible: bool,
    /// 附加成分分隔符策略。
    pub separators: SeparatorPolicy,
    /// 启用同形码位恢复。
    pub lookalike: bool,
    /// 同步规范可见的格附加成分音变形式。
    pub grammar: bool,
    /// 启用辅音同形归并（`t/d`、`q/g`）字形编码模式。
    pub glyph_mode: bool,
    /// 拼写纠错模式。
    pub spelling: SpellMode,
    /// 自动替换的后验概率阈值（0–1）。
    pub min_confidence: f64,
    /// 原词保留项的对数先验权重（越大越倾向保留原词）。
    pub keep_prior: f64,
}

impl Default for FixOptions {
    fn default() -> Self {
        Self {
            encoding: true,
            invisible: true,
            separators: SeparatorPolicy::Standard,
            lookalike: true,
            grammar: false,
            glyph_mode: false,
            spelling: SpellMode::Auto,
            min_confidence: 0.80,
            keep_prior: DEFAULT_KEEP_PRIOR,
        }
    }
}

/// 修复阶段。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FixStage {
    /// 编码转换。
    Encoding,
    /// 零宽杂质与冗余控制符。
    Invisible,
    /// 附加成分分隔符。
    Separator,
    /// 同形码位恢复。
    Lookalike,
    /// 拼写纠错。
    Spelling,
    /// 形态与句法铁律。
    Grammar,
}

/// 单条修改记录。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FixEdit {
    pub stage: FixStage,
    pub before: String,
    pub after: String,
    pub detail: String,
    pub confidence: f64,
}

/// 拼写候选。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpellCandidate {
    pub word: String,
    pub latin: String,
    pub cost: f64,
    pub probability: f64,
}

/// 拼写建议。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SpellSuggestion {
    pub raw: String,
    pub latin_raw: String,
    pub applied: bool,
    pub candidates: Vec<SpellCandidate>,
}

/// `fix` 输出报告。
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct FixReport {
    pub text: String,
    pub input_encoding: String,
    pub edits: Vec<FixEdit>,
    pub suggestions: Vec<SpellSuggestion>,
}

/// 拼写假设的编辑类型。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum EditOp {
    Keep = 0,
    Substitute = 1,
    Delete = 2,
    Insert = 3,
    Transpose = 4,
    SplitSuffix = 5,
    FinalVowel = 6,
}

/// 折叠空间近邻。
pub(crate) struct Neighbor {
    word: String,
    freq: u32,
    cost: f64,
    op: EditOp,
    rel_pos: f64,
}

/// 字形编辑邻域代价上限。
const MORPH_EDIT_BUDGET: f64 = 2.0;
/// 纯形态确认候选的编辑代价上限。
const MORPH_ONLY_BUDGET: f64 = 1.2;

/// 拼写重排特征维数。
pub const SPELL_FEATURES: usize = 20;

/// 拼写假设及其特征向量。
#[derive(Clone, Debug)]
pub struct SpellHypothesis {
    pub word: String,
    pub cost: f64,
    pub is_keep: bool,
    pub features: [f64; SPELL_FEATURES],
}

/// 同形折叠词表索引：折叠键 → `(标准写法, 频次)`。
pub struct SpellIndex {
    by_key: HashMap<String, Vec<(String, u32)>>,
    alphabet: Vec<char>,
}

#[inline]
fn is_mongolian_letter(ch: char) -> bool {
    ('\u{1820}'..='\u{18aa}').contains(&ch)
}

#[inline]
fn is_mongolian_block(ch: char) -> bool {
    ('\u{1800}'..='\u{18af}').contains(&ch) || ch == NNBSP
}

/// 蒙古文语境下清理的零宽与格式控制符。
#[inline]
fn is_transport_noise(ch: char) -> bool {
    matches!(
        ch,
        '\u{200b}'
            | '\u{feff}'
            | '\u{2060}'
            | '\u{00ad}'
            | '\u{200e}'
            | '\u{200f}'
            | '\u{061c}'
            | '\u{034f}'
            | '\u{fe00}'..='\u{fe0f}'
    )
}

/// 词形内可由字形引擎判定冗余的控制符。自由变体选择符承载作者的显式字形选择，予以保留。
#[inline]
fn is_shaping_control(ch: char) -> bool {
    ch == ZWJ || ch == ZWNJ || ch == MVS
}

/// 同形折叠：视觉相同或高度近似的字母映射到同一键，供拼写候选检索。
fn fold_char(ch: char) -> char {
    match ch {
        'ᠠ' | 'ᠡ' => 'ᠠ',
        'ᠣ' | 'ᠤ' => 'ᠤ',
        'ᠥ' | 'ᠦ' => 'ᠦ',
        'ᠲ' | 'ᠳ' => 'ᠳ',
        'ᠬ' | 'ᠭ' => 'ᠭ',
        'ᠶ' => 'ᠢ',
        other => other,
    }
}

fn fold_key(plain: &str) -> String {
    plain
        .chars()
        .filter(|&c| is_mongolian_letter(c) || c == MVS)
        .map(fold_char)
        .collect()
}

/// 字形相似先验下的替换代价（折叠后字母）。点画差异、齿数差异与同类笔形取较低代价。
fn sub_cost(a: char, b: char) -> f64 {
    if a == b {
        return 0.0;
    }
    let pair = |x: char, y: char| (a == x && b == y) || (a == y && b == x);
    if pair('ᠤ', 'ᠦ') {
        0.3
    } else if pair('ᠠ', 'ᠨ') || pair('ᠰ', 'ᠱ') || pair('ᠭ', 'ᠺ') || pair('ᠬ', 'ᠺ') {
        0.4
    } else if pair('ᠢ', 'ᠠ')
        || pair('ᠢ', 'ᠨ')
        || pair('ᠤ', 'ᠪ')
        || pair('ᠴ', 'ᠵ')
        || pair('ᠪ', 'ᠫ')
        || pair('ᠯ', 'ᠮ')
        || pair('ᠷ', 'ᠸ')
        || pair('ᠳ', 'ᠯ')
        || pair('ᠭ', 'ᠬ')
    {
        0.6
    } else {
        1.0
    }
}

/// 插入或删除代价：单齿字母（`ᠠ/ᠡ/ᠨ/ᠢ`）的齿数增减最常见。
fn indel_cost(ch: char) -> f64 {
    match ch {
        'ᠠ' | 'ᠨ' | 'ᠢ' => 0.5,
        'ᠤ' | 'ᠦ' => 0.7,
        _ => 1.0,
    }
}

impl SpellIndex {
    fn build(engine: &Engine) -> Self {
        let mut counts: HashMap<String, u32> = HashMap::new();
        let mut add = |w: &str, c: u32| {
            if w.chars().count() < 2 || !w.chars().all(|ch| is_mongolian_letter(ch) || ch == MVS) {
                return;
            }
            let e = counts.entry(w.to_string()).or_insert(0);
            *e = (*e).max(c);
        };
        for (w, &c) in &engine.formal_stems {
            if c >= 2 {
                add(w, c);
            }
        }
        for (w, &c) in &engine.ctx_stems {
            if c >= 2 {
                add(w, c);
            }
        }
        for w in engine.gege_attested.keys() {
            add(w, 1);
        }
        for v in &engine.vocab {
            let c = v.formal_count.max(v.ctx_count);
            if c >= 2 || v.in_dictionary {
                add(&v.word, c.max(1));
            }
        }
        let mut by_key: HashMap<String, Vec<(String, u32)>> = HashMap::new();
        let mut alpha: std::collections::BTreeSet<char> = std::collections::BTreeSet::new();
        for (w, c) in counts {
            let k = fold_key(&w);
            alpha.extend(k.chars().filter(|&ch| ch != MVS));
            by_key.entry(k).or_default().push((w, c));
        }
        for list in by_key.values_mut() {
            list.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        }
        Self {
            by_key,
            alphabet: alpha.into_iter().collect(),
        }
    }

    /// 以折叠键检索编辑距离 ≤1 的已登录词：返回 `(标准写法, 频次, 代价, 编辑类型, 相对位置)`。
    fn neighbors(&self, key: &str) -> Vec<Neighbor> {
        let chars: Vec<char> = key.chars().collect();
        let n = chars.len();
        let mut best: HashMap<String, Neighbor> = HashMap::new();
        let mut probe = |cand: &[char], cost: f64, op: EditOp, pos: usize| {
            let k: String = cand.iter().collect();
            if let Some(list) = self.by_key.get(&k) {
                for (w, c) in list {
                    let rel = if n > 1 {
                        pos as f64 / (n - 1) as f64
                    } else {
                        0.0
                    };
                    let e = best.entry(w.clone()).or_insert(Neighbor {
                        word: w.clone(),
                        freq: *c,
                        cost: f64::INFINITY,
                        op,
                        rel_pos: rel,
                    });
                    if cost < e.cost {
                        e.cost = cost;
                        e.op = op;
                        e.rel_pos = rel;
                    }
                }
            }
        };
        probe(&chars, 0.0, EditOp::Keep, 0);
        let mut buf: Vec<char> = Vec::with_capacity(n + 1);
        for i in 0..n {
            buf.clear();
            buf.extend_from_slice(&chars[..i]);
            buf.extend_from_slice(&chars[i + 1..]);
            if buf.len() >= 2 {
                probe(&buf, indel_cost(chars[i]), EditOp::Delete, i);
            }
            for &a in &self.alphabet {
                if a != chars[i] {
                    buf.clear();
                    buf.extend_from_slice(&chars);
                    buf[i] = a;
                    probe(&buf, sub_cost(chars[i], a), EditOp::Substitute, i);
                }
            }
            if i + 1 < n && chars[i] != chars[i + 1] {
                buf.clear();
                buf.extend_from_slice(&chars);
                buf.swap(i, i + 1);
                probe(&buf, 0.8, EditOp::Transpose, i);
            }
        }
        for i in 0..=n {
            for &a in &self.alphabet {
                buf.clear();
                buf.extend_from_slice(&chars[..i]);
                buf.push(a);
                buf.extend_from_slice(&chars[i..]);
                probe(
                    &buf,
                    indel_cost(a),
                    EditOp::Insert,
                    i.min(n.saturating_sub(1)),
                );
            }
        }
        best.into_values().collect()
    }
}

fn strip_fvs(s: &str) -> String {
    s.chars().filter(|c| !is_variation_selector(*c)).collect()
}

/// 格与反身附加成分（含与派生词缀同形的歧义形式）。
fn is_case_suffix(s: &str) -> bool {
    use crate::rules::ParticleCase as P;
    matches!(
        particle_case(s),
        Some(
            P::Genitive
                | P::Accusative
                | P::Dative
                | P::DativeDur
                | P::Attributive
                | P::Instrumental
                | P::Reflexive
                | P::Ablative
                | P::Comitative
        )
    )
}

/// 可安全执行粘连切分的格附加成分：形式唯一对应格范畴，与派生词缀（`-tu/-tai` 等）、单字母词尾及动词形式各自独立。
fn is_unambiguous_case_suffix(s: &str) -> bool {
    matches!(
        s,
        "ᠶᠢᠨ"
            | "ᠤᠨ"
            | "ᠦᠨ"
            | "ᠶᠢ"
            | "ᠠᠴᠠ"
            | "ᠡᠴᠡ"
            | "ᠪᠠᠷ"
            | "ᠪᠡᠷ"
            | "ᠢᠶᠠᠷ"
            | "ᠢᠶᠡᠷ"
            | "ᠢᠶᠠᠨ"
            | "ᠢᠶᠡᠨ"
            | "ᠳᠤᠷ"
            | "ᠲᠤᠷ"
            | "ᠳᠦᠷ"
            | "ᠲᠦᠷ"
            | "ᠳᠠᠬᠢ"
            | "ᠲᠠᠬᠢ"
            | "ᠳᠡᠬᠢ"
            | "ᠲᠡᠬᠢ"
            | "ᠠᠴᠠᠭᠠᠨ"
            | "ᠡᠴᠡᠭᠡᠨ"
    )
}

/// 词元核心串信息：`(前导标点, 核心串, 尾随标点)`。
fn core_of(seg: &str) -> (&str, &str, &str) {
    split_token_punctuation(seg)
}

impl Engine {
    fn spell_index(&self) -> &SpellIndex {
        self.spell_index.get_or_init(|| SpellIndex::build(self))
    }

    /// 词干（已去除 FVS 并统一 `i/y`）是否由词表、词典、构词回查或外来词字母确认。
    fn stem_known(&self, norm_stem: &str) -> bool {
        self.formal_stems.get(norm_stem).copied().unwrap_or(0) >= 2
            || self.ctx_stems.get(norm_stem).copied().unwrap_or(0) >= 2
            || self.gege_attested.contains_key(norm_stem)
            || has_loan_letter(norm_stem)
            || self.is_known_word_or_root_opt(norm_stem, false)
    }

    fn suffix_known(&self, suffix: &str) -> bool {
        if particle_case(suffix).is_some() || self.is_detached_suffix(suffix) {
            return true;
        }
        let (plain, _) = lookup_form(suffix);
        let ps = standard_iy(&plain);
        self.formal_stems.get(&ps).copied().unwrap_or(0) >= 2
            || self.is_known_word_or_root_opt(&ps, false)
    }

    /// 判断蒙古文核心串（可含 `NNBSP/MVS` 连接的附加成分）是否为已确认词形。
    pub fn is_known_core(&self, core: &str) -> bool {
        let core_mvs = core.replace(NNBSP, "\u{180e}");
        let (stem, suffixes) = split_word(&core_mvs);
        let (plain, _) = lookup_form(&stem);
        let ns = standard_iy(&plain);
        self.stem_known(&ns) && suffixes.iter().all(|s| self.suffix_known(s))
    }

    /// 核心串是否为以附加成分开头的附加成分链（要求首段为纯附加成分形式，使 `ᠨᠡᠷ᠎ᠡ` 等含词尾分写元音的实词保持独立）。
    fn is_suffix_chain(&self, core: &str) -> bool {
        let core_mvs = strip_fvs(core).replace(NNBSP, "\u{180e}");
        let (head, rest) = split_word(&core_mvs);
        !head.contains(MVS)
            && self.is_detached_suffix(&head)
            && rest.iter().all(|s| self.suffix_known(s))
    }

    fn word_freq(&self, plain: &str) -> u32 {
        self.formal_stems
            .get(plain)
            .copied()
            .unwrap_or(0)
            .max(self.ctx_stems.get(plain).copied().unwrap_or(0))
    }

    // ── 阶段 2：零宽传输噪声 ──

    fn strip_transport_noise(&self, text: &str, edits: &mut Vec<FixEdit>) -> String {
        let chars: Vec<char> = text.chars().collect();
        let mut out = String::with_capacity(text.len());
        let mut removed: Vec<char> = Vec::new();
        for (i, &ch) in chars.iter().enumerate() {
            let noise = is_transport_noise(ch) || ch == TATWEEL;
            if noise {
                let left = chars[..i]
                    .iter()
                    .rev()
                    .find(|c| !is_transport_noise(**c) && **c != TATWEEL);
                let right = chars[i + 1..]
                    .iter()
                    .find(|c| !is_transport_noise(**c) && **c != TATWEEL);
                let mongolian_ctx = left.is_some_and(|c| is_mongolian_block(*c))
                    || right.is_some_and(|c| is_mongolian_block(*c));
                if mongolian_ctx {
                    if ch == TATWEEL
                        && left.is_some_and(|c| is_mongolian_letter(*c))
                        && right.is_some_and(|c| is_mongolian_letter(*c))
                    {
                        // 塔特维尔在词内仅起强制连写作用，交由分隔符阶段按 ZWJ 处理。
                        out.push(ZWJ);
                    }
                    removed.push(ch);
                    continue;
                }
            }
            out.push(ch);
        }
        if !removed.is_empty() {
            let mut names: Vec<String> = removed
                .iter()
                .map(|c| format!("U+{:04X}", *c as u32))
                .collect();
            names.sort();
            names.dedup();
            edits.push(FixEdit {
                stage: FixStage::Invisible,
                before: format!("{} 个零宽/格式字符", removed.len()),
                after: String::new(),
                detail: format!("remove_transport_noise: {}", names.join(",")),
                confidence: 1.0,
            });
        }
        out
    }

    // ── 阶段 3：附加成分分隔符 ──

    /// 词元内部：`MVS/ZWJ` 后接附加成分 → `NNBSP`；`NNBSP` 后仅接词尾 `ᠠ/ᠡ` → `MVS`；连续分隔符合并。
    fn fix_inner_separators(&self, token: &str) -> String {
        let chars: Vec<char> = token.chars().collect();
        let mut out: Vec<char> = Vec::with_capacity(chars.len());
        let mut i = 0usize;
        while i < chars.len() {
            let ch = chars[i];
            let is_sep = ch == MVS || ch == NNBSP || ch == ZWJ;
            let left_letter = out
                .last()
                .is_some_and(|c| is_mongolian_letter(*c) || is_variation_selector(*c));
            if is_sep && left_letter {
                // 合并连续分隔符：取后一段起点
                let mut j = i + 1;
                let mut seps = vec![ch];
                while j < chars.len() && (chars[j] == MVS || chars[j] == NNBSP || chars[j] == ZWJ) {
                    seps.push(chars[j]);
                    j += 1;
                }
                let mut k = j;
                while k < chars.len()
                    && (is_mongolian_letter(chars[k]) || is_variation_selector(chars[k]))
                {
                    k += 1;
                }
                let right: String = chars[j..k].iter().collect();
                let right_plain: String =
                    right.chars().filter(|c| is_mongolian_letter(*c)).collect();
                let at_end = k == chars.len() || !is_mongolian_letter(chars[k]);
                let target = if right.is_empty() {
                    None
                } else if (right_plain == "ᠠ" || right_plain == "ᠡ") && at_end {
                    Some(MVS)
                } else if self.is_detached_suffix(&strip_fvs(&right)) {
                    Some(NNBSP)
                } else if seps.len() == 1 && ch == ZWJ {
                    None
                } else if seps.contains(&NNBSP) {
                    Some(NNBSP)
                } else {
                    Some(seps[0])
                };
                match target {
                    Some(t) => out.push(t),
                    None => out.extend(seps.iter().copied()),
                }
                i = j;
                continue;
            }
            out.push(ch);
            i += 1;
        }
        out.into_iter().collect()
    }

    fn fix_separators(&self, text: &str, edits: &mut Vec<FixEdit>) -> String {
        let segs = Self::split_whitespace_preserving(text);
        let mut toks: Vec<(bool, String)> = segs.iter().map(|(w, s)| (*w, s.to_string())).collect();

        // 词元内部分隔符
        for (is_ws, tok) in toks.iter_mut() {
            if *is_ws || !tok.chars().any(is_mongolian_letter) {
                continue;
            }
            let fixed = self.fix_inner_separators(tok);
            if fixed != *tok {
                edits.push(FixEdit {
                    stage: FixStage::Separator,
                    before: tok.clone(),
                    after: fixed.clone(),
                    detail: "suffix_separator".into(),
                    confidence: 0.95,
                });
                *tok = fixed;
            }
        }

        // 词元之间：空格类字符后接附加成分 → 并入前词并以 NNBSP 连接
        let mut out: Vec<(bool, String)> = Vec::with_capacity(toks.len());
        let mut i = 0usize;
        while i < toks.len() {
            let (is_ws, tok) = &toks[i];
            if *is_ws
                && !tok.contains('\n')
                && !tok.contains('\r')
                && i + 1 < toks.len()
                && !out.is_empty()
            {
                let left = &out.last().unwrap().1;
                let right = &toks[i + 1].1;
                let left_ends_letter = left.chars().last().is_some_and(|c| {
                    is_mongolian_letter(c) || is_variation_selector(c) || c == NNBSP
                });
                let right_starts_sep = right.starts_with(NNBSP) || right.starts_with(MVS);
                let right_core: String = right.trim_start_matches([NNBSP, MVS]).to_string();
                let (lead, rc, _) = core_of(&right_core);
                let right_is_suffix = lead.is_empty()
                    && !rc.is_empty()
                    && right_core.starts_with(rc)
                    && self.is_suffix_chain(rc);
                if left_ends_letter && (right_starts_sep || right_is_suffix) {
                    let joiner = if left.ends_with(NNBSP) {
                        String::new()
                    } else {
                        NNBSP.to_string()
                    };
                    let before = format!("{left}{tok}{right}");
                    let merged = format!("{left}{joiner}{right_core}");
                    let merged = self.fix_inner_separators(&merged);
                    edits.push(FixEdit {
                        stage: FixStage::Separator,
                        before,
                        after: merged.clone(),
                        detail: "space_before_suffix".into(),
                        confidence: 0.9,
                    });
                    out.last_mut().unwrap().1 = merged;
                    i += 2;
                    continue;
                }
                // 蒙古文词之间的特殊空格统一为普通空格
                if tok.chars().all(|c| c != ' ' && c.is_whitespace())
                    && left.chars().any(is_mongolian_letter)
                    && right.chars().any(is_mongolian_letter)
                {
                    edits.push(FixEdit {
                        stage: FixStage::Separator,
                        before: tok.clone(),
                        after: " ".into(),
                        detail: "word_space".into(),
                        confidence: 0.9,
                    });
                    out.push((true, " ".into()));
                    i += 1;
                    continue;
                }
            }
            out.push((*is_ws, tok.clone()));
            i += 1;
        }
        out.into_iter().map(|(_, s)| s).collect()
    }

    // ── 阶段 4：冗余控制符 ──

    /// `include_fvs` 为真时同时删除冗余 FVS（用于编码转换器按旧版规则插入的显现层 FVS）。
    fn minimize_controls(&self, text: &str, include_fvs: bool, edits: &mut Vec<FixEdit>) -> String {
        let is_ctrl = |c: char| is_shaping_control(c) || (include_fvs && is_variation_selector(c));
        let mut out = String::with_capacity(text.len());
        for (is_ws, seg) in Self::split_whitespace_preserving(text) {
            if is_ws || !seg.chars().any(is_ctrl) {
                out.push_str(seg);
                continue;
            }
            let (lead, core, trail) = core_of(seg);
            let Ok(base) = self.shaper.shape(core) else {
                out.push_str(seg);
                continue;
            };
            let mut cur: Vec<char> = core.chars().collect();
            let mut i = 0usize;
            while i < cur.len() {
                if is_ctrl(cur[i]) {
                    let mut t = cur.clone();
                    t.remove(i);
                    let ts: String = t.iter().collect();
                    if self.shaper.shape(&ts).is_ok_and(|u| u == base) {
                        cur = t;
                        continue;
                    }
                }
                i += 1;
            }
            let fixed: String = cur.into_iter().collect();
            if fixed != core {
                edits.push(FixEdit {
                    stage: FixStage::Invisible,
                    before: core.to_string(),
                    after: fixed.clone(),
                    detail: if include_fvs {
                        "redundant_control_or_fvs".into()
                    } else {
                        "redundant_control".into()
                    },
                    confidence: 1.0,
                });
            }
            out.push_str(lead);
            out.push_str(&fixed);
            out.push_str(trail);
        }
        out
    }

    // ── 阶段 6：拼写纠错 ──

    /// 比较语料频次切分粘连写法（如 `ᠳᠡᠭᠡᠷᠡ → ᠳᠡᠭᠡᠷ᠎ᠡ`、`ᠨᠡᠢᠲᠡᠶᠢᠨ → ᠨᠡᠢᠲᠡ ᠶᠢᠨ`）；含 `FVS` 的词保持原样。
    fn resegment(&self, core: &str) -> Option<String> {
        if core.chars().any(is_variation_selector) {
            return None;
        }
        let (head, tail) = match core.find(NNBSP) {
            Some(p) => (&core[..p], &core[p..]),
            None => (core, ""),
        };
        let mut head_s = head.to_string();
        let mut changed = false;
        let letters: Vec<char> = head.chars().collect();
        let n = letters.len();
        // 词尾分写元音
        if !head.contains(MVS) && n >= 3 && matches!(letters[n - 1], 'ᠠ' | 'ᠡ') {
            let left: String = letters[..n - 1].iter().collect();
            let alt = format!("{left}{MVS}{}", letters[n - 1]);
            let fa = self.word_freq(&standard_iy(&alt));
            let fg = self.word_freq(&standard_iy(head));
            if fa >= 5 && fa >= 5 * fg.max(1) {
                head_s = alt;
                changed = true;
            }
        }
        // 粘连格附加成分
        if !changed && !head.contains(MVS) {
            let fg = self.word_freq(&standard_iy(head));
            for k in (2..n).rev() {
                let right: String = letters[k..].iter().collect();
                let unambiguous = is_unambiguous_case_suffix(&right);
                if !unambiguous && !is_case_suffix(&right) {
                    continue;
                }
                let left: String = letters[..k].iter().collect();
                let left_std = standard_iy(&left);
                let mut fl = self.word_freq(&left_std);
                let mut left_form = left.clone();
                let ln = letters[..k].len();
                if ln >= 3 && matches!(letters[k - 1], 'ᠠ' | 'ᠡ') {
                    let lm: String = letters[..k - 1].iter().collect();
                    let alt = format!("{lm}{MVS}{}", letters[k - 1]);
                    let fa = self.word_freq(&standard_iy(&alt));
                    if fa > fl {
                        fl = fa;
                        left_form = alt;
                    }
                }
                // 歧义附加成分要求粘连词频次为 0、词干高频且满足格变体音变条件。
                let accept = if unambiguous {
                    fl >= 20 && (fg as u64) * 20 < fl as u64
                } else {
                    fg == 0
                        && fl >= 50
                        && !self.is_known_word_or_root_opt(&standard_iy(head), false)
                        && self
                            .standard_suffixes_opts(
                                &left_form,
                                std::slice::from_ref(&right),
                                true,
                                false,
                            )
                            .first()
                            .is_some_and(|f| *f == right)
                };
                if accept {
                    head_s = format!("{left_form}{NNBSP}{right}");
                    changed = true;
                    break;
                }
            }
        }
        changed.then(|| format!("{head_s}{tail}"))
    }

    /// 拼写阶段的词形确认：外来词字母仅在该词形已有语料记录时视为确认，
    /// 使拼写错误产生的 `ᠺ/ᠸ` 等字母同样进入纠错流程。
    fn is_confirmed_for_spelling(&self, core: &str) -> bool {
        let core_mvs = core.replace(NNBSP, "\u{180e}");
        let (stem, suffixes) = split_word(&core_mvs);
        let (plain, _) = lookup_form(&stem);
        let ns = standard_iy(&plain);
        let stem_ok = self.formal_stems.get(&ns).copied().unwrap_or(0) >= 2
            || self.ctx_stems.get(&ns).copied().unwrap_or(0) >= 2
            || self.gege_attested.contains_key(&ns)
            || (has_loan_letter(&ns) && self.word_freq(&ns) >= 1)
            || self.is_known_word_or_root_opt(&ns, false);
        stem_ok && suffixes.iter().all(|s| self.suffix_known(s))
    }

    /// 归一表查询：同时尝试标准化后与原始写法的词干。
    fn norm_lookup(&self, core: &str) -> Option<String> {
        let core_mvs = core.replace(NNBSP, "\u{180e}");
        let raw_plain = lookup_form(&split_word(&core_mvs).0).0;
        let n = self.normalization();
        n.lookup(&Self::stem_plain(core))
            .or_else(|| n.lookup(&raw_plain))
            .map(|(t, _)| t.to_string())
    }

    fn stem_plain(core: &str) -> String {
        let core_mvs = core.replace(NNBSP, "\u{180e}");
        standard_iy(&lookup_form(&split_word(&core_mvs).0).0)
    }

    /// 生成拼写假设（含原词）并计算重排特征：粘连附加成分切分、词尾分写元音、
    /// 同形折叠空间编辑距离 1。
    pub fn spell_hypotheses(
        &self,
        core: &str,
        prev_word: &str,
        next_word: &str,
        keep_prior: f64,
    ) -> Vec<SpellHypothesis> {
        let core_mvs = core.replace(NNBSP, "\u{180e}");
        let (stem, suffixes) = split_word(&core_mvs);
        let (plain, _) = lookup_form(&stem);
        let ns = standard_iy(&plain);
        let suffix_tail: String = suffixes.iter().map(|s| format!("{NNBSP}{s}")).collect();
        let suffixes_ok = suffixes.iter().all(|s| self.suffix_known(s));

        let mut raw: Vec<Neighbor> = Vec::new();
        let letters: Vec<char> = ns.chars().collect();
        let n_letters = letters.len();
        if suffixes.is_empty() && !ns.contains(MVS) {
            for k in (2..n_letters).rev() {
                let left: String = letters[..k].iter().collect();
                let right: String = letters[k..].iter().collect();
                if (particle_case(&right).is_some() || self.is_detached_suffix(&right))
                    && self.stem_known(&left)
                {
                    raw.push(Neighbor {
                        word: format!("{left}{NNBSP}{right}"),
                        freq: self.word_freq(&left).max(1),
                        cost: 0.3,
                        op: EditOp::SplitSuffix,
                        rel_pos: k as f64 / n_letters.max(1) as f64,
                    });
                }
            }
            if n_letters >= 3 && matches!(letters[n_letters - 1], 'ᠠ' | 'ᠡ') {
                let left: String = letters[..n_letters - 1].iter().collect();
                let with_mvs = format!("{left}{MVS}{}", letters[n_letters - 1]);
                if self.stem_known(&with_mvs) {
                    raw.push(Neighbor {
                        freq: self.word_freq(&with_mvs).max(1),
                        word: with_mvs,
                        cost: 0.3,
                        op: EditOp::FinalVowel,
                        rel_pos: 1.0,
                    });
                }
            }
        }
        if suffixes_ok {
            if let Some(target) = self.norm_lookup(core) {
                raw.push(Neighbor {
                    word: format!("{target}{suffix_tail}"),
                    freq: self.word_freq(&target).max(50),
                    cost: 0.1,
                    op: EditOp::Substitute,
                    rel_pos: 0.5,
                });
            }
            for mut nb in self.spell_index().neighbors(&fold_key(&ns)) {
                if nb.cost > 0.0 {
                    nb.word = format!("{}{suffix_tail}", nb.word);
                    raw.push(nb);
                }
            }
            // 词表近邻为空时，按字形编辑代价与形态分析补充屈折候选。
            let vocab_has_candidates = raw.iter().any(|nb| nb.cost > 0.0);
            let mut neighborhood = if vocab_has_candidates {
                HashMap::new()
            } else {
                crate::morph::Grammar::edit_neighborhood_depth(&ns, MORPH_EDIT_BUDGET, 1)
            };
            let any_hit = neighborhood.keys().any(|w| {
                w != &ns
                    && (self.word_freq(w) > 0
                        || (self.morph().1.has_stem_prefix(w) && self.morph_accepts(w)))
            });
            if !vocab_has_candidates && !any_hit {
                neighborhood =
                    crate::morph::Grammar::edit_neighborhood_depth(&ns, MORPH_EDIT_BUDGET, 2);
            }
            for (w, cost) in neighborhood {
                if w == ns || !w.chars().all(is_mongolian_letter) {
                    continue;
                }
                let vocab_freq = self.word_freq(&w);
                let morph_freq = if vocab_freq == 0 {
                    if cost > MORPH_ONLY_BUDGET {
                        continue;
                    }
                    let (g, lex) = self.morph();
                    if !lex.has_stem_prefix(&w) {
                        continue;
                    }
                    match g
                        .analyze_ranked(&w, lex)
                        .into_iter()
                        .find(|r| r.stem_known && !r.analysis.chain.iter().any(|sg| sg.glued))
                    {
                        Some(r) => lex
                            .get(&r.analysis.stem)
                            .map(|i| i.types as u32 * 8)
                            .unwrap_or(8),
                        None => continue,
                    }
                } else {
                    0
                };
                raw.push(Neighbor {
                    word: format!("{w}{suffix_tail}"),
                    freq: vocab_freq.max(morph_freq),
                    cost,
                    op: EditOp::Substitute,
                    rel_pos: 0.5,
                });
            }
        }
        let mut dedup: HashMap<String, Neighbor> = HashMap::new();
        for nb in raw {
            if nb.word == core {
                continue;
            }
            match dedup.get_mut(&nb.word) {
                Some(e) => {
                    if nb.cost < e.cost {
                        e.cost = nb.cost;
                        e.op = nb.op;
                        e.rel_pos = nb.rel_pos;
                    }
                    e.freq = e.freq.max(nb.freq);
                }
                None => {
                    dedup.insert(nb.word.clone(), nb);
                }
            }
        }

        let prev_s = Self::stem_plain(prev_word);
        let next_s = Self::stem_plain(next_word);
        let bg = |l: &str, r: &str| -> f64 {
            if l.is_empty() || r.is_empty() {
                0.0
            } else {
                (1.0 + self.bigram_count(l, r) as f64).ln()
            }
        };
        let orig_freq = self.word_freq(&ns);
        let orig_loan = has_loan_letter(&ns) as u8 as f64;
        let orig_morph = self.is_known_word_or_root_opt(&ns, false) as u8 as f64;
        let bg_prev_orig = bg(&prev_s, &ns);
        let bg_orig_next = bg(&ns, &next_s);

        // 启发式噪声信道得分：log P(w) + 语境二元组 − λ·字形编辑代价；原词得分加先验。
        let mut hyps: Vec<(Neighbor, f64)> = dedup
            .into_values()
            .map(|nb| {
                let ws = Self::stem_plain(&nb.word);
                let h =
                    (1.0 + nb.freq as f64).ln() + 1.5 * bg(&prev_s, &ws) + 1.5 * bg(&ws, &next_s)
                        - EDIT_LAMBDA * nb.cost;
                (nb, h)
            })
            .collect();
        let keep_score =
            (1.0 + orig_freq as f64).ln() + 1.5 * bg_prev_orig + 1.5 * bg_orig_next + keep_prior;
        hyps.push((
            Neighbor {
                word: core.to_string(),
                freq: orig_freq,
                cost: 0.0,
                op: EditOp::Keep,
                rel_pos: 0.0,
            },
            keep_score,
        ));
        hyps.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap()
                .then_with(|| a.0.word.cmp(&b.0.word))
        });
        hyps.truncate(12);
        let n_h = hyps.len() as f64;
        let scores: Vec<f64> = hyps.iter().map(|h| h.1).collect();
        hyps.into_iter()
            .enumerate()
            .map(|(rank, (nb, h))| {
                let best_other = scores
                    .iter()
                    .enumerate()
                    .filter(|(j, _)| *j != rank)
                    .map(|(_, v)| *v)
                    .fold(f64::NEG_INFINITY, f64::max);
                let ws = Self::stem_plain(&nb.word);
                let is_keep = nb.op == EditOp::Keep;
                let f = [
                    is_keep as u8 as f64,
                    nb.op as u8 as f64,
                    nb.cost,
                    nb.rel_pos,
                    (1.0 + nb.freq as f64).ln(),
                    (1.0 + orig_freq as f64).ln(),
                    (1.0 + self.formal_stems.get(&ws).copied().unwrap_or(0) as f64).ln(),
                    self.gege_attested.contains_key(&ws) as u8 as f64,
                    bg(&prev_s, &ws),
                    bg(&ws, &next_s),
                    bg_prev_orig,
                    bg_orig_next,
                    h,
                    if best_other.is_finite() {
                        h - best_other
                    } else {
                        10.0
                    },
                    rank as f64,
                    n_h,
                    n_letters as f64,
                    orig_loan,
                    orig_morph,
                    suffixes.len() as f64,
                ];
                SpellHypothesis {
                    word: nb.word,
                    cost: nb.cost,
                    is_keep,
                    features: f,
                }
            })
            .collect()
    }

    /// 为待确认词生成按概率排序的拼写候选（含原词）。有重排模型时使用 LightGBM 打分，
    /// 否则使用启发式噪声信道得分的 softmax。
    pub fn spell_candidates(
        &self,
        core: &str,
        prev_word: &str,
        next_word: &str,
        keep_prior: f64,
    ) -> Vec<SpellCandidate> {
        let hyps = self.spell_hypotheses(core, prev_word, next_word, keep_prior);
        if hyps.is_empty() {
            return Vec::new();
        }
        // 归一表命中时直接赋予正字高后验概率。
        let table_hit = self.norm_lookup(core);
        let probs: Vec<f64> = match (self.spell_ranker.as_ref(), table_hit) {
            (_, Some(target)) => {
                let hit: Vec<bool> = hyps
                    .iter()
                    .map(|h| Self::stem_plain(&h.word) == target)
                    .collect();
                let n_other = hit.iter().filter(|x| !**x).count().max(1) as f64;
                hit.iter()
                    .map(|&x| if x { 0.97 } else { 0.03 / n_other })
                    .collect()
            }
            (Some(rk), None) => {
                let raw: Vec<f64> = hyps.iter().map(|h| rk.predict_proba(&h.features)).collect();
                let z: f64 = raw.iter().sum::<f64>().max(1e-12);
                raw.iter().map(|p| p / z).collect()
            }
            (None, None) => {
                let max_s = hyps
                    .iter()
                    .map(|h| h.features[12])
                    .fold(f64::NEG_INFINITY, f64::max);
                let ex: Vec<f64> = hyps
                    .iter()
                    .map(|h| (h.features[12] - max_s).exp())
                    .collect();
                let z: f64 = ex.iter().sum();
                ex.iter().map(|e| e / z).collect()
            }
        };
        let mut out: Vec<SpellCandidate> = hyps
            .into_iter()
            .zip(probs)
            .map(|(h, p)| SpellCandidate {
                latin: tr(&h.word),
                word: h.word,
                cost: h.cost,
                probability: p,
            })
            .collect();
        out.sort_by(|a, b| {
            b.probability
                .partial_cmp(&a.probability)
                .unwrap()
                .then_with(|| a.word.cmp(&b.word))
        });
        out
    }

    /// 判定词元是否进入拼写纠错（含蒙古文字母且处于待确认状态）。
    pub fn needs_spelling(&self, core: &str) -> bool {
        if core.chars().filter(|c| is_mongolian_letter(*c)).count() < 2 {
            return false;
        }
        if self.norm_lookup(core).is_some() {
            return true;
        }
        if !self.is_confirmed_for_spelling(core) {
            return true;
        }
        // 元音阴阳混杂且需形态复核的词形同样进入拼写阶段。
        let ns = Self::stem_plain(core);
        !has_loan_letter(&ns) && Self::mixed_harmony(&ns) && !self.morph_accepts(&ns)
    }

    /// 词内同时含阳性与阴性定类元音。
    fn mixed_harmony(plain: &str) -> bool {
        let back = plain.chars().any(|c| matches!(c, 'ᠠ' | 'ᠣ' | 'ᠤ'));
        let front = plain.chars().any(|c| matches!(c, 'ᠡ' | 'ᠥ' | 'ᠦ'));
        back && front
    }

    fn fix_spelling(
        &self,
        text: &str,
        opts: &FixOptions,
        edits: &mut Vec<FixEdit>,
        suggestions: &mut Vec<SpellSuggestion>,
    ) -> String {
        let segs = Self::split_whitespace_preserving(text);
        // 先完成粘连切分，再以切分结果作为左右语境
        let mut cores: Vec<Option<(String, String, String)>> = Vec::with_capacity(segs.len());
        for (is_ws, seg) in &segs {
            if *is_ws {
                cores.push(None);
                continue;
            }
            let (lead, core0, trail) = core_of(seg);
            let reseg = if opts.separators == SeparatorPolicy::Standard {
                self.resegment(core0)
            } else {
                None
            };
            let core = match reseg {
                Some(r) => {
                    edits.push(FixEdit {
                        stage: FixStage::Separator,
                        before: core0.to_string(),
                        after: r.clone(),
                        detail: "resegment_by_frequency".into(),
                        confidence: 0.9,
                    });
                    r
                }
                None => core0.to_string(),
            };
            cores.push(Some((lead.to_string(), core, trail.to_string())));
        }
        let word_idx: Vec<usize> = (0..cores.len()).filter(|&i| cores[i].is_some()).collect();
        let mut out = String::with_capacity(text.len());
        let mut prev_core = String::new();
        for (wi, &i) in word_idx.iter().enumerate() {
            // 补回此前的空白片段
            let start = if wi == 0 { 0 } else { word_idx[wi - 1] + 1 };
            for (_, ws) in segs.iter().take(i).skip(start) {
                out.push_str(ws);
            }
            let (lead, core, trail) = cores[i].clone().unwrap();
            let next_core = word_idx
                .get(wi + 1)
                .and_then(|&j| cores[j].as_ref())
                .map(|c| c.1.clone())
                .unwrap_or_default();
            let mut chosen = core.clone();
            if opts.spelling != SpellMode::Off && self.needs_spelling(&core) {
                let cands = self.spell_candidates(&core, &prev_core, &next_core, opts.keep_prior);
                if cands.len() > 1 {
                    let top = &cands[0];
                    // 原词含 FVS 时按位投影保留作者的显式字形选择；长度变化时以建议形式返回。
                    let projected = if core.chars().any(is_variation_selector) {
                        project_to_raw(&core, &top.word)
                    } else {
                        Some(top.word.clone())
                    };
                    let applied = opts.spelling == SpellMode::Auto
                        && top.word != core
                        && top.probability >= opts.min_confidence
                        && projected.is_some();
                    if applied {
                        chosen = projected.unwrap();
                        edits.push(FixEdit {
                            stage: FixStage::Spelling,
                            before: core.clone(),
                            after: chosen.clone(),
                            detail: format!("spelling(cost={:.1})", top.cost),
                            confidence: top.probability,
                        });
                    }
                    suggestions.push(SpellSuggestion {
                        raw: core.clone(),
                        latin_raw: tr(&core),
                        applied,
                        candidates: cands,
                    });
                }
            }
            out.push_str(&lead);
            out.push_str(&chosen);
            out.push_str(&trail);
            if chosen.chars().any(is_mongolian_letter) {
                prev_core = chosen;
            }
        }
        let tail_start = word_idx.last().map(|&i| i + 1).unwrap_or(0);
        for (_, ws) in segs.iter().skip(tail_start) {
            out.push_str(ws);
        }
        out
    }

    /// 语法分析前的输入统一：蒙科立编码转换、传输控制符清理、附加成分分隔符统一与冗余控制符精简。
    pub(crate) fn normalize_for_grammar(&self, text: &str) -> String {
        let mut scratch = Vec::new();
        let enc = encoding::detect_encoding(text);
        let converted = enc != Encoding::Unicode;
        let mut cur = if converted {
            encoding::convert_menksoft_to_unicode(text)
        } else {
            text.to_string()
        };
        cur = self.strip_transport_noise(&cur, &mut scratch);
        cur = self.fix_separators(&cur, &mut scratch);
        self.minimize_controls(&cur, converted, &mut scratch)
    }

    /// 铁律改写所要求的词干确认：语料高频、词典收录或形态分析通过；
    /// 阴阳混杂的词干须通过形态分析，避免在拼写有误的词上改写附加成分。
    pub(crate) fn stem_confirmed(&self, norm_stem: &str) -> bool {
        let morph_ok = self.morph_accepts(norm_stem);
        if Self::mixed_harmony(norm_stem) && !morph_ok {
            return false;
        }
        morph_ok
            || self.gege_attested.contains_key(norm_stem)
            || self.formal_stems.get(norm_stem).copied().unwrap_or(0) >= 5
            || self.ctx_stems.get(norm_stem).copied().unwrap_or(0) >= 5
    }

    /// 执行文本修复流水线，返回结果文本、逐级修改明细与拼写建议。
    pub fn fix_text(&self, text: &str, opts: &FixOptions) -> FixReport {
        let mut edits = Vec::new();
        let mut suggestions = Vec::new();
        let enc = encoding::detect_encoding(text);
        let input_encoding = match enc {
            Encoding::Unicode => "unicode",
            Encoding::Menksoft => "menksoft",
            Encoding::Mixed => "mixed",
        }
        .to_string();

        let mut cur = text.to_string();
        let converted = opts.encoding && enc != Encoding::Unicode;
        if converted {
            let conv = encoding::convert_menksoft_to_unicode(&cur);
            edits.push(FixEdit {
                stage: FixStage::Encoding,
                before: input_encoding.clone(),
                after: "unicode".into(),
                detail: "menksoft_pua_to_unicode".into(),
                confidence: 1.0,
            });
            cur = conv;
        }
        if opts.invisible {
            cur = self.strip_transport_noise(&cur, &mut edits);
        }
        // 阶段 3–6 循环至输出收敛：拼写与切分产生的新词形继续经过分隔符、控制符与同形恢复处理，
        // 满足 `fix(fix(x)) == fix(x)`。
        for pass in 0..MAX_PASSES {
            let before = cur.clone();
            if opts.separators == SeparatorPolicy::Standard {
                cur = self.fix_separators(&cur, &mut edits);
            }
            if opts.invisible {
                cur = self.minimize_controls(&cur, converted, &mut edits);
            }
            if opts.lookalike {
                let (fixed, word_edits) =
                    self.correct_text_with_options(&cur, opts.glyph_mode, !opts.grammar);
                for e in word_edits {
                    edits.push(FixEdit {
                        stage: FixStage::Lookalike,
                        before: e.before,
                        after: e.after,
                        detail: format!("{}:{}", e.source, e.kinds.join("+")),
                        confidence: 0.9,
                    });
                }
                cur = fixed;
            }
            // 拼写纠错位于同形恢复之后：候选取自词表标准写法，待确认词在折叠空间检索。
            if opts.spelling != SpellMode::Off || opts.separators == SeparatorPolicy::Standard {
                let mut sugg = Vec::new();
                cur = self.fix_spelling(&cur, opts, &mut edits, &mut sugg);
                if pass == 0 {
                    suggestions = sugg;
                } else {
                    for sg in sugg {
                        if !suggestions.iter().any(|x| x.raw == sg.raw) {
                            suggestions.push(sg);
                        }
                    }
                }
            }
            if cur == before {
                break;
            }
        }
        if opts.grammar {
            let g_rep = self.analyze_grammar(&cur);
            if g_rep.fixed_text != cur {
                for iss in &g_rep.issues {
                    if let Some(ref repl) = iss.replacement {
                        edits.push(FixEdit {
                            stage: FixStage::Grammar,
                            before: iss.span.clone(),
                            after: repl.clone(),
                            detail: iss.rule.code().to_string(),
                            confidence: 1.0,
                        });
                    }
                }
                cur = g_rep.fixed_text;
            }
        }
        FixReport {
            text: cur,
            input_encoding,
            edits,
            suggestions,
        }
    }

    /// 按默认选项修复文本并返回结果字符串。
    pub fn fix(&self, text: &str) -> String {
        self.fix_text(text, &FixOptions::default()).text
    }
}
