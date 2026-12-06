//! 传统蒙古文正字法核心引擎：负责 `MNOR` v1 二进制模型解码、规律 + 词表 + LightGBM 混合正字法恢复、
//! 词典与构词核验（`check`）以及同形容错前缀与格词缀输入预测（`predict`）。

use std::collections::HashMap;
use std::io::{self, ErrorKind, Read};

use crate::norm::Shaper;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};

use crate::lgbm::{read_u16, read_u32, read_u64, read_u8, LgbmEnsemble};
use crate::rules::{
    definite_class, extract_oov_slot_features, final_kind, has_loan_letter, is_back_vowel,
    is_front_vowel, is_native_vowel, is_vowel, particle_case, particle_form_raw,
    split_token_punctuation, split_word, standard_iy, to_back_str, to_front_str, vowel_class,
    FinalSound, ParticleCase, SlotKind, VowelClass, PRODUCTIVE_SUFFIXES,
};
use crate::shaping::{
    default_shaper, edit_kinds, fold_ou, has_non_palatal_front_velar, is_variation_selector,
    lookup_form, project_to_raw, same_shape_true, shape_key, to_back_vowel, to_front_vowel,
    ShapeKey, MVS, NNBSP,
};
use crate::translit::tr;

const EMBEDDED_MODEL_GZ: &[u8] = include_bytes!("../data/orthography.bin.gz");
const EMBEDDED_SPELL_RANKER_GZ: &[u8] = include_bytes!("../data/spell_ranker.bin.gz");

/// 正字法推理架构模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize, clap::ValueEnum)]
#[serde(rename_all = "snake_case")]
pub enum EngineMode {
    /// 音系与形态规律 + UTN #57 视觉等价类词表 + LightGBM 词源后验校验与上下文同形词重排。
    Hybrid,
    /// 音系与形态规律 + UTN #57 视觉等价类词表 + 西里尔核实词表。
    Laws,
    /// 音系边界和谐律 + LightGBM 音位配列决策树分类器。
    Lgbm,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct VocabEntry {
    pub word: String,
    pub formal_count: u32,
    pub ctx_count: u32,
    pub in_dictionary: bool,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WordEdit {
    pub token_index: usize,
    pub before: String,
    pub after: String,
    pub kinds: Vec<String>,
    pub source: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckStatus {
    ValidFormal,
    ValidDictionary,
    ValidStemAndSuffix,
    ValidInflectedRoot,
    /// 由形态分析器（词干词典 + 词缀语法）确认。
    ValidMorphology,
    ValidLoanOrProper,
    OrthographicMismatch,
    UnlistedStem,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HomographInfo {
    pub spelling: String,
    pub latin: String,
    pub formal_count: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct WordCheck {
    pub raw: String,
    pub latin_raw: String,
    pub suggested: String,
    pub latin_suggested: String,
    pub status: CheckStatus,
    pub stem: String,
    pub suffixes: Vec<String>,
    pub harmony: VowelClass,
    pub edit_kinds: Vec<String>,
    pub source: String,
    pub formal_count: u32,
    pub in_dictionary: bool,
    pub homographs: Vec<HomographInfo>,
    /// 最优形态切分（词干+词缀 id 链），如 `ᠪᠣᠯ+V+ptcp_gsan`。
    pub analysis: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PredictionKind {
    WordCompletion,
    AttachedSuffix,
    NextWord,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PredictionItem {
    pub candidate: String,
    pub latin: String,
    pub kind: PredictionKind,
    pub score: f64,
    pub formal_count: u32,
}

pub struct Engine {
    pub(crate) shaper: Shaper,
    pub mode: EngineMode,
    pub dominance: f64,
    pub oov_threshold: f64,
    pub ctx_ratio_threshold: f64,

    pub(crate) vocab: Vec<VocabEntry>,
    pub(crate) word_to_id: HashMap<String, u32>,
    folded_prefix_index: Vec<(String, u32)>,

    pub(crate) formal_stems: HashMap<String, u32>,
    pub(crate) ctx_stems: HashMap<String, u32>,
    pub(crate) gege_attested: HashMap<String, ()>,

    classes: HashMap<ShapeKey, Vec<(String, u32)>>,
    table_spellings: HashMap<String, String>,
    cyr_dict: HashMap<ShapeKey, String>,
    cyr_roots: HashMap<ShapeKey, String>,
    allomorphs: HashMap<String, (String, String)>,
    canonical_particles: HashMap<String, ()>,

    homograph_groups: HashMap<String, Vec<String>>,
    ctx_total: f64,
    bigrams: HashMap<(u32, u32), u32>,
    next_by_left: HashMap<u32, Vec<(u32, u32)>>,
    prev_suf: HashMap<(String, u32), u32>,
    right_punct: HashMap<(u32, u32), u32>,

    lgbm_oov: LgbmEnsemble,
    lgbm_ctx: LgbmEnsemble,

    pub(crate) spell_index: std::sync::OnceLock<crate::robust::SpellIndex>,
    /// 显性词缀语法 + 归纳词干词典，首次使用时构建。
    morph: std::sync::OnceLock<(crate::morph::Grammar, crate::morph::Lexicon)>,
    normalization: std::sync::OnceLock<crate::morph::Normalization>,
    pub(crate) spell_ranker: Option<LgbmEnsemble>,
}

fn read_str(bytes: &[u8], cursor: &mut usize) -> io::Result<String> {
    let len = read_u16(bytes, cursor)? as usize;
    let slice = bytes
        .get(*cursor..*cursor + len)
        .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated string"))?;
    *cursor += len;
    String::from_utf8(slice.to_vec())
        .map_err(|e| io::Error::new(ErrorKind::InvalidData, format!("invalid utf8: {e}")))
}

fn read_front_coded_strings(bytes: &[u8], cursor: &mut usize) -> io::Result<Vec<String>> {
    let count = read_u32(bytes, cursor)? as usize;
    let mut out = Vec::with_capacity(count);
    let mut prev: Vec<u8> = Vec::new();
    for _ in 0..count {
        let common = read_u16(bytes, cursor)? as usize;
        let suf_len = read_u16(bytes, cursor)? as usize;
        if common > prev.len() {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "invalid front-coding prefix length",
            ));
        }
        let suf = bytes
            .get(*cursor..*cursor + suf_len)
            .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated front-coded"))?;
        *cursor += suf_len;
        let mut cur = Vec::with_capacity(common + suf_len);
        cur.extend_from_slice(&prev[..common]);
        cur.extend_from_slice(suf);
        let s = String::from_utf8(cur.clone())
            .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
        prev = cur;
        out.push(s);
    }
    Ok(out)
}

impl Engine {
    /// 以默认混合模式（`EngineMode::Hybrid`）加载内置的压缩模型与拼写候选重排模型。
    pub fn embedded() -> io::Result<Self> {
        Self::embedded_with_mode(EngineMode::Hybrid)
    }

    /// 以指定的 [`EngineMode`] 加载内置的压缩模型与拼写候选重排模型。
    pub fn embedded_with_mode(mode: EngineMode) -> io::Result<Self> {
        let mut engine = Self::from_gzip_bytes(EMBEDDED_MODEL_GZ, mode)?;
        // 内置重排模型与当前特征维数不一致时退回启发式打分，不阻断引擎构建
        let _ = engine.load_spell_ranker(EMBEDDED_SPELL_RANKER_GZ);
        Ok(engine)
    }

    /// 解压并加载 `MNOR` v1 格式的 gzip 模型字节流。
    pub fn from_gzip_bytes(gz_bytes: &[u8], mode: EngineMode) -> io::Result<Self> {
        let mut decoder = GzDecoder::new(gz_bytes);
        let mut raw = Vec::new();
        decoder.read_to_end(&mut raw)?;
        Self::from_raw_bytes(&raw, mode)
    }

    /// 解析 `MNOR` v1 二进制模型字节流并构建内存索引。
    pub fn from_raw_bytes(bytes: &[u8], mode: EngineMode) -> io::Result<Self> {
        if bytes.len() < 8 || &bytes[0..8] != b"MNOR\x01\x00\x00\x00" {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "invalid MNOR model header",
            ));
        }
        let mut cursor = 8usize;
        let shaper = default_shaper();

        // 1. 前缀压缩词表（含正式文献频次、语境频次与词典收录标记）
        let vocab_len = read_u32(bytes, &mut cursor)? as usize;
        let mut vocab = Vec::with_capacity(vocab_len);
        let mut word_to_id = HashMap::with_capacity(vocab_len);
        let mut formal_stems = HashMap::new();
        let mut ctx_stems = HashMap::new();
        let mut gege_attested = HashMap::new();
        let mut prev: Vec<u8> = Vec::new();

        for id in 0..vocab_len {
            let common = read_u16(bytes, &mut cursor)? as usize;
            let suf_len = read_u16(bytes, &mut cursor)? as usize;
            let formal_count = read_u32(bytes, &mut cursor)?;
            let ctx_count = read_u32(bytes, &mut cursor)?;
            let flags = read_u8(bytes, &mut cursor)?;
            if common > prev.len() {
                return Err(io::Error::new(
                    ErrorKind::InvalidData,
                    "corrupt vocab prefix length",
                ));
            }
            let suf = bytes
                .get(cursor..cursor + suf_len)
                .ok_or_else(|| io::Error::new(ErrorKind::UnexpectedEof, "truncated vocab"))?;
            cursor += suf_len;
            let mut cur = Vec::with_capacity(common + suf_len);
            cur.extend_from_slice(&prev[..common]);
            cur.extend_from_slice(suf);
            let word = String::from_utf8(cur.clone())
                .map_err(|e| io::Error::new(ErrorKind::InvalidData, e))?;
            prev = cur;

            let in_dictionary = (flags & 1) != 0;
            word_to_id.insert(word.clone(), id as u32);
            if formal_count > 0 {
                formal_stems.insert(word.clone(), formal_count);
            }
            if ctx_count > 0 {
                ctx_stems.insert(word.clone(), ctx_count);
            }
            if in_dictionary {
                gege_attested.insert(word.clone(), ());
            }
            vocab.push(VocabEntry {
                word,
                formal_count,
                ctx_count,
                in_dictionary,
            });
        }

        // 构建 o/u、ö/ü 折叠有序前缀索引，用于同形容错输入补全
        let mut folded_prefix_index: Vec<(String, u32)> = vocab
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.word != "<s>"
                    && e.word != "</s>"
                    && (e.formal_count >= 2 || e.ctx_count >= 5 || e.in_dictionary)
            })
            .map(|(i, e)| (fold_ou(&e.word), i as u32))
            .collect();
        folded_prefix_index.sort_unstable_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

        // 按 UTN #57 书写单元序列聚合高频词干的视觉等价类
        let mut class_accum: HashMap<ShapeKey, HashMap<String, u32>> = HashMap::new();
        for (stem, &cnt) in &formal_stems {
            if cnt < 3 || stem == "<s>" || stem == "</s>" {
                continue;
            }
            let sk = shape_key(&shaper, stem);
            *class_accum
                .entry(sk)
                .or_default()
                .entry(stem.clone())
                .or_insert(0) += cnt;
            if let Some((body_raw, _)) = stem.split_once(MVS) {
                let body = standard_iy(body_raw);
                if body.chars().count() >= 2 {
                    let b_sk = shape_key(&shaper, &body);
                    *class_accum
                        .entry(b_sk)
                        .or_default()
                        .entry(body)
                        .or_insert(0) += cnt;
                }
            }
        }
        let mut classes: HashMap<ShapeKey, Vec<(String, u32)>> =
            HashMap::with_capacity(class_accum.len());
        let mut homograph_groups: HashMap<String, Vec<String>> = HashMap::new();

        for (sk, bag) in class_accum {
            let mut vec_entries: Vec<(String, u32)> = bag.into_iter().collect();
            vec_entries.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

            // 按等长单纯词干聚合多拼法同形词簇，供上下文模型消岐
            let mut by_len: HashMap<usize, Vec<String>> = HashMap::new();
            for (sp, cnt) in &vec_entries {
                if *cnt >= 3 && !sp.contains(MVS) {
                    by_len
                        .entry(sp.chars().count())
                        .or_default()
                        .push(sp.clone());
                }
            }
            for members in by_len.into_values() {
                if members.len() >= 2 {
                    let top4: Vec<String> = members.into_iter().take(4).collect();
                    for m in &top4 {
                        homograph_groups.insert(m.clone(), top4.clone());
                    }
                }
            }
            classes.insert(sk, vec_entries);
        }

        // 2. 圆唇元音等价类标准写法表
        let ts_len = read_u32(bytes, &mut cursor)? as usize;
        let mut table_spellings = HashMap::with_capacity(ts_len);
        for _ in 0..ts_len {
            let k = read_str(bytes, &mut cursor)?;
            let v = read_str(bytes, &mut cursor)?;
            table_spellings.insert(k, v);
        }

        // 3. 西里尔词头交叉核实的传统蒙古文整词与动词词根
        let cyr_full_list = read_front_coded_strings(bytes, &mut cursor)?;
        let mut cyr_dict = HashMap::with_capacity(cyr_full_list.len());
        for w in cyr_full_list {
            cyr_dict.entry(shape_key(&shaper, &w)).or_insert(w);
        }
        let cyr_root_list = read_front_coded_strings(bytes, &mut cursor)?;
        let mut cyr_roots = HashMap::with_capacity(cyr_root_list.len());
        for w in cyr_root_list {
            cyr_roots.entry(shape_key(&shaper, &w)).or_insert(w);
        }

        // 4. 阴阳配对的 MVS/NNBSP 附加成分表
        let suf_len = read_u32(bytes, &mut cursor)? as usize;
        let mut allomorphs: HashMap<String, (String, String)> = HashMap::new();
        for _ in 0..suf_len {
            let back = read_str(bytes, &mut cursor)?;
            let front = read_str(bytes, &mut cursor)?;
            let b_std = standard_iy(&back);
            let f_std = standard_iy(&front);
            if b_std == f_std {
                continue;
            }
            let b_o: String = b_std
                .chars()
                .map(|c| if c == 'ᠤ' { 'ᠣ' } else { c })
                .collect();
            let f_o: String = f_std
                .chars()
                .map(|c| if c == 'ᠦ' { 'ᠥ' } else { c })
                .collect();
            let pair = (b_std.clone(), f_std.clone());
            for key in [back, front, b_std, f_std, b_o, f_o] {
                allomorphs.entry(key).or_insert_with(|| pair.clone());
            }
        }

        let mut canonical_particles = HashMap::new();
        for &case in ParticleCase::ALL {
            for sound in [
                FinalSound::Vowel,
                FinalSound::N,
                FinalSound::SonorantD,
                FinalSound::ObstruentT,
            ] {
                let bf = case.back_allomorph(sound);
                canonical_particles.insert(bf.to_string(), ());
                canonical_particles.insert(to_front_str(bf), ());
            }
        }

        // 5. 双侧词干二元共现、前接词缀转移与句末标点统计
        let ctx_total = read_u64(bytes, &mut cursor)? as f64;
        let bi_len = read_u32(bytes, &mut cursor)? as usize;
        let mut bigrams = HashMap::with_capacity(bi_len);
        let mut next_by_left: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
        for _ in 0..bi_len {
            let id1 = read_u32(bytes, &mut cursor)?;
            let id2 = read_u32(bytes, &mut cursor)?;
            let cnt = read_u32(bytes, &mut cursor)?;
            bigrams.insert((id1, id2), cnt);
            next_by_left.entry(id1).or_default().push((cnt, id2));
        }
        for list in next_by_left.values_mut() {
            list.sort_unstable_by(|a, b| b.0.cmp(&a.0));
        }

        let psuf_len = read_u32(bytes, &mut cursor)? as usize;
        let mut prev_suf = HashMap::with_capacity(psuf_len);
        for _ in 0..psuf_len {
            let suf = read_str(bytes, &mut cursor)?;
            let wid = read_u32(bytes, &mut cursor)?;
            let cnt = read_u32(bytes, &mut cursor)?;
            prev_suf.insert((suf, wid), cnt);
        }

        let rp_len = read_u32(bytes, &mut cursor)? as usize;
        let mut right_punct = HashMap::with_capacity(rp_len);
        for _ in 0..rp_len {
            let wid = read_u32(bytes, &mut cursor)?;
            let cp = read_u32(bytes, &mut cursor)?;
            let cnt = read_u32(bytes, &mut cursor)?;
            right_punct.insert((wid, cp), cnt);
        }

        // 6. LightGBM 树集成模型（音位配列模型与上下文消岐模型）
        let lgbm_oov = LgbmEnsemble::decode(bytes, &mut cursor)?;
        let lgbm_ctx = LgbmEnsemble::decode(bytes, &mut cursor)?;

        Ok(Self {
            shaper,
            mode,
            dominance: 0.90,
            oov_threshold: 0.99,
            ctx_ratio_threshold: 35.0,
            vocab,
            word_to_id,
            folded_prefix_index,
            formal_stems,
            ctx_stems,
            gege_attested,
            classes,
            table_spellings,
            cyr_dict,
            cyr_roots,
            allomorphs,
            canonical_particles,
            homograph_groups,
            ctx_total: ctx_total.max(1.0),
            bigrams,
            next_by_left,
            prev_suf,
            right_punct,
            lgbm_oov,
            lgbm_ctx,
            spell_index: std::sync::OnceLock::new(),
            morph: std::sync::OnceLock::new(),
            normalization: std::sync::OnceLock::new(),
            spell_ranker: None,
        })
    }

    /// 加载拼写候选重排模型（可为 gzip 压缩；`MNSR` 格式：4 字节魔数、`u16` 版本、`u16` 特征维数、LightGBM 树集成）。
    pub fn load_spell_ranker(&mut self, bytes: &[u8]) -> io::Result<()> {
        if bytes.starts_with(&[0x1f, 0x8b]) {
            let mut raw = Vec::new();
            GzDecoder::new(bytes).read_to_end(&mut raw)?;
            return self.load_spell_ranker(&raw);
        }
        if bytes.len() < 8 || &bytes[..4] != b"MNSR" {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                "invalid spell ranker magic",
            ));
        }
        let mut cursor = 4usize;
        let version = read_u16(bytes, &mut cursor)?;
        let n_feat = read_u16(bytes, &mut cursor)? as usize;
        if version != 1 || n_feat != crate::robust::SPELL_FEATURES {
            return Err(io::Error::new(
                ErrorKind::InvalidData,
                format!("unsupported spell ranker v{version} with {n_feat} features"),
            ));
        }
        self.spell_ranker = Some(LgbmEnsemble::decode(bytes, &mut cursor)?);
        Ok(())
    }

    /// 是否已加载拼写候选重排模型。
    pub fn has_spell_ranker(&self) -> bool {
        self.spell_ranker.is_some()
    }

    /// 形态分析器（显性词缀语法 + 归纳词干词典）。
    pub fn morph(&self) -> &(crate::morph::Grammar, crate::morph::Lexicon) {
        self.morph.get_or_init(|| {
            (
                crate::morph::Grammar::embedded(),
                crate::morph::Lexicon::embedded(),
            )
        })
    }

    /// 写法归一表（误拼与同形异码 → 正字）。
    pub fn normalization(&self) -> &crate::morph::Normalization {
        self.normalization
            .get_or_init(crate::morph::Normalization::embedded)
    }

    /// 词形能否被"已知词干 + 合法词缀链"解释。
    pub fn morph_accepts(&self, plain_word: &str) -> bool {
        let (g, lex) = self.morph();
        g.accepts(plain_word, lex)
    }

    /// 最优形态切分的可读描述（词干+词缀 id 链），无合法切分时为 None。
    pub fn morph_describe(&self, plain_word: &str) -> Option<String> {
        let (g, lex) = self.morph();
        if g.is_detached_form(plain_word) {
            return Some(format!("={plain_word}"));
        }
        let ranked = g.analyze_ranked(plain_word, lex);
        ranked
            .iter()
            .find(|r| r.stem_known && !r.analysis.chain.iter().any(|s| s.glued))
            .map(|r| r.analysis.describe(g))
    }

    /// 西里尔词头交叉核实的动词词根（词首形式）。
    pub fn verified_verb_roots(&self) -> impl Iterator<Item = &str> {
        self.cyr_roots.values().map(String::as_str)
    }

    /// 西里尔词头交叉核实的整词。
    pub fn verified_words(&self) -> impl Iterator<Item = &str> {
        self.cyr_dict.values().map(String::as_str)
    }

    pub fn vocab_len(&self) -> usize {
        self.vocab.len()
    }

    pub fn oov_trees(&self) -> usize {
        self.lgbm_oov.num_trees()
    }

    pub fn ctx_trees(&self) -> usize {
        self.lgbm_ctx.num_trees()
    }

    #[inline]
    pub fn is_attested_anywhere(&self, plain_word: &str) -> bool {
        self.formal_stems.get(plain_word).copied().unwrap_or(0) >= 2
            || self.ctx_stems.get(plain_word).copied().unwrap_or(0) >= 2
            || self.gege_attested.contains_key(plain_word)
    }

    pub(crate) fn bigram_count(&self, left: &str, right: &str) -> u32 {
        let Some(&id1) = self.word_to_id.get(left) else {
            return 0;
        };
        let Some(&id2) = self.word_to_id.get(right) else {
            return 0;
        };
        self.bigrams.get(&(id1, id2)).copied().unwrap_or(0)
    }

    fn prev_suf_count(&self, cue: &str, cand: &str) -> u32 {
        if cue.is_empty() {
            return 0;
        }
        let Some(&wid) = self.word_to_id.get(cand) else {
            return 0;
        };
        self.prev_suf
            .get(&(cue.to_string(), wid))
            .copied()
            .unwrap_or(0)
    }

    fn right_punct_count(&self, cand: &str, p_ch: Option<char>) -> u32 {
        let Some(ch) = p_ch else {
            return 0;
        };
        let Some(&wid) = self.word_to_id.get(cand) else {
            return 0;
        };
        self.right_punct
            .get(&(wid, ch as u32))
            .copied()
            .unwrap_or(0)
    }

    fn ctx_features(
        &self,
        cand: &str,
        group: &[String],
        prev_stem: &str,
        next_stem: &str,
        prev_cue: &str,
        trail_punct: &str,
    ) -> [f64; 14] {
        let g_len = group.len() as f64;
        let f_tot: f64 = group
            .iter()
            .map(|m| self.formal_stems.get(m).copied().unwrap_or(0) as f64)
            .sum::<f64>()
            + g_len * 0.5;
        let c_tot: f64 = group
            .iter()
            .map(|m| self.ctx_stems.get(m).copied().unwrap_or(0) as f64)
            .sum::<f64>()
            + g_len * 0.5;

        let f_cnt = self.formal_stems.get(cand).copied().unwrap_or(0) as f64 + 0.5;
        let c_cnt = self.ctx_stems.get(cand).copied().unwrap_or(0) as f64 + 0.5;

        let log_formal_share = (f_cnt / f_tot).ln();
        let log_ctx_share = (c_cnt / c_tot).ln();

        let left_c = self.bigram_count(prev_stem, cand) as f64;
        let prev_c = self.ctx_stems.get(prev_stem).copied().unwrap_or(0) as f64
            + if prev_stem == "<s>" { 50000.0 } else { 1.0 };
        let p_cand = c_cnt / self.ctx_total;
        let p_given_left = (left_c + 0.2 * p_cand) / (prev_c + 0.2);
        let left_pmi = (p_given_left / p_cand.max(1e-9)).max(1e-6).ln();

        let right_c = self.bigram_count(cand, next_stem) as f64;
        let next_c = self.ctx_stems.get(next_stem).copied().unwrap_or(0) as f64
            + if next_stem == "</s>" { 50000.0 } else { 1.0 };
        let p_next = next_c / self.ctx_total;
        let p_right_given_cand = (right_c + 0.2 * p_next) / (c_cnt + 0.2);
        let right_pmi = (p_right_given_cand / p_next.max(1e-9)).max(1e-6).ln();

        let grp_left_tot: f64 = group
            .iter()
            .map(|m| self.bigram_count(prev_stem, m) as f64)
            .sum::<f64>()
            + g_len * 0.25;
        let left_grp_share = ((left_c + 0.25) / grp_left_tot).ln();

        let grp_right_tot: f64 = group
            .iter()
            .map(|m| self.bigram_count(m, next_stem) as f64)
            .sum::<f64>()
            + g_len * 0.25;
        let right_grp_share = ((right_c + 0.25) / grp_right_tot).ln();

        let psuf_grp_share = if !prev_cue.is_empty() {
            let psuf_c = self.prev_suf_count(prev_cue, cand) as f64;
            let grp_psuf_tot: f64 = group
                .iter()
                .map(|m| self.prev_suf_count(prev_cue, m) as f64)
                .sum::<f64>()
                + g_len * 0.25;
            ((psuf_c + 0.25) / grp_psuf_tot).ln()
        } else {
            0.0
        };

        let first_p = trail_punct.chars().next();
        let punct_grp_share = if first_p.is_some() {
            let rp_c = self.right_punct_count(cand, first_p) as f64;
            let grp_rp_tot: f64 = group
                .iter()
                .map(|m| self.right_punct_count(m, first_p) as f64)
                .sum::<f64>()
                + g_len * 0.25;
            ((rp_c + 0.25) / grp_rp_tot).ln()
        } else {
            0.0
        };

        let folded = fold_ou(cand);
        let table_flag = match self.table_spellings.get(&folded) {
            Some(ts) if ts == cand => 1.0,
            Some(ts) if group.iter().any(|m| m == ts) => -1.0,
            _ => 0.0,
        };

        let raw = [
            log_formal_share,
            log_ctx_share,
            left_pmi,
            right_pmi,
            (1.0 + left_c).ln(),
            (1.0 + right_c).ln(),
            left_grp_share,
            right_grp_share,
            psuf_grp_share,
            punct_grp_share,
            table_flag,
            cand.chars().count() as f64,
            if next_stem == "</s>" { 1.0 } else { 0.0 },
            if prev_stem == "<s>" { 1.0 } else { 0.0 },
        ];
        raw.map(|v| (v as f32) as f64)
    }

    pub fn harmonize_suffix_raw(&self, raw_suffix: &str, stem_class: VowelClass) -> String {
        let (plain, _) = lookup_form(raw_suffix);
        let plain_std = standard_iy(&plain);
        let Some((back, front)) = self.allomorphs.get(&plain_std) else {
            return standard_iy(raw_suffix);
        };
        let target = match stem_class {
            VowelClass::Back => back,
            VowelClass::Front => front,
        };
        project_to_raw(raw_suffix, target).unwrap_or_else(|| standard_iy(raw_suffix))
    }

    pub fn standard_suffixes_opts(
        &self,
        stem: &str,
        suffixes: &[String],
        by_sound: bool,
        preserve_length: bool,
    ) -> Vec<String> {
        let stem_class = if definite_class(stem).is_none() && has_non_palatal_front_velar(stem) {
            VowelClass::Front
        } else {
            vowel_class(stem)
        };
        let mut base = stem.to_string();
        let mut out = Vec::with_capacity(suffixes.len());
        for suf in suffixes {
            let fixed = if particle_case(suf).is_some() {
                particle_form_raw(suf, &base, stem_class, by_sound, preserve_length)
            } else {
                self.harmonize_suffix_raw(suf, stem_class)
            };
            base.push_str(&fixed);
            out.push(fixed);
        }
        out
    }

    pub fn standard_suffixes(
        &self,
        stem: &str,
        suffixes: &[String],
        by_sound: bool,
    ) -> Vec<String> {
        self.standard_suffixes_opts(stem, suffixes, by_sound, true)
    }

    pub(crate) fn is_known_word_or_root(&self, plain_word: &str) -> bool {
        self.is_known_word_or_root_opt(plain_word, true)
    }

    /// 同上；`use_morph=false` 时不用形态分析兜底（拼写阶段的免检判定用它，
    /// 让词表之外、仅形态上成立的词形仍进入候选重排，由模型权衡是否保留）。
    pub(crate) fn is_known_word_or_root_opt(&self, plain_word: &str, use_morph: bool) -> bool {
        if self.canonical_particles.contains_key(plain_word)
            || self.formal_stems.get(plain_word).copied().unwrap_or(0) >= 2
        {
            return true;
        }
        if let Some(ts) = self.table_spellings.get(&fold_ou(plain_word)) {
            if definite_class(ts) == definite_class(plain_word) {
                return true;
            }
        }
        let vk = shape_key(&self.shaper, plain_word);
        if self.cyr_dict.get(&vk).map(String::as_str) == Some(plain_word)
            || self.cyr_roots.get(&vk).map(String::as_str) == Some(plain_word)
        {
            return true;
        }
        let pu: String = plain_word
            .chars()
            .map(|c| match c {
                'ᠣ' => 'ᠤ',
                'ᠥ' => 'ᠦ',
                other => other,
            })
            .collect();
        let p_chars: Vec<char> = plain_word.chars().collect();
        for &(bs, fs) in PRODUCTIVE_SUFFIXES {
            for (suf, scls) in [(bs, VowelClass::Back), (fs, VowelClass::Front)] {
                let s_len = suf.chars().count();
                if p_chars.len() > s_len + 1 && pu.ends_with(suf) {
                    let root: String = p_chars[..p_chars.len() - s_len].iter().collect();
                    let r_def = definite_class(&root);
                    if r_def == Some(scls) || r_def.is_none() {
                        let r_vk = shape_key(&self.shaper, &root);
                        if self.formal_stems.get(&root).copied().unwrap_or(0) >= 3
                            || self.cyr_roots.get(&r_vk).map(String::as_str) == Some(root.as_str())
                        {
                            return true;
                        }
                    }
                }
            }
        }
        // 兜底：显性词缀语法 + 归纳词干词典的完整形态分析
        use_morph && self.morph_accepts(plain_word)
    }

    fn has_three_consecutive_vowels(plain: &str) -> bool {
        let mut run = 0usize;
        for ch in plain.chars() {
            if is_native_vowel(ch) {
                run += 1;
                if run >= 3 {
                    return true;
                }
            } else {
                run = 0;
            }
        }
        false
    }

    fn harmonize_body_laws(&self, raw_body: &str, has_mvs_tail: bool) -> String {
        if raw_body.chars().any(is_variation_selector) || has_loan_letter(raw_body) {
            return raw_body.to_string();
        }
        if !raw_body
            .chars()
            .all(|c| ('\u{1820}'..='\u{18aa}').contains(&c))
        {
            return raw_body.to_string();
        }

        let s_iy = if has_mvs_tail {
            raw_body.to_string()
        } else {
            standard_iy(raw_body)
        };
        let (plain, _) = lookup_form(&s_iy);
        if plain.ends_with("ᠭᠦᠢ") || Self::has_three_consecutive_vowels(&plain) {
            return if same_shape_true(&self.shaper, &s_iy, raw_body, false) {
                s_iy
            } else {
                raw_body.to_string()
            };
        }

        if self.formal_stems.get(&plain).copied().unwrap_or(0) >= 2
            || self.ctx_stems.get(&plain).copied().unwrap_or(0) >= 3
            || self.gege_attested.contains_key(&plain)
        {
            return if same_shape_true(&self.shaper, &s_iy, raw_body, false) {
                s_iy
            } else {
                raw_body.to_string()
            };
        }

        let mut chars: Vec<char> = plain.chars().collect();
        let front_velar_lock = has_non_palatal_front_velar(raw_body);
        let back_pos: Vec<usize> = chars
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| if is_back_vowel(c) { Some(i) } else { None })
            .collect();
        let front_pos: Vec<usize> = chars
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| if is_front_vowel(c) { Some(i) } else { None })
            .collect();

        let mut target_harmony: Option<VowelClass> = None;
        if front_velar_lock && !back_pos.is_empty() {
            target_harmony = Some(VowelClass::Front);
        } else if !back_pos.is_empty() && !front_pos.is_empty() {
            if front_pos.len() == 1 && back_pos.len() == 1 {
                let front_hyp: String = chars.iter().copied().map(to_front_vowel).collect();
                let back_hyp: String = chars.iter().copied().map(to_back_vowel).collect();
                let f_ok = self.is_known_word_or_root(&front_hyp);
                let b_ok = self.is_known_word_or_root(&back_hyp);
                if f_ok && !b_ok {
                    target_harmony = Some(VowelClass::Front);
                } else if b_ok && !f_ok {
                    target_harmony = Some(VowelClass::Back);
                }
            } else if front_pos.len() >= 2 && back_pos.len() == 1 {
                let locked_f = (0..chars.len().saturating_sub(1)).any(|i| {
                    (matches!(chars[i], 'ᠬ' | 'ᠭ') && matches!(chars[i + 1], 'ᠡ' | 'ᠥ' | 'ᠦ'))
                        || (matches!(chars[i], 'ᠡ' | 'ᠥ' | 'ᠦ')
                            && matches!(chars[i + 1], 'ᠬ' | 'ᠭ'))
                });
                if locked_f || plain.ends_with("ᠪᠡ") || plain.ends_with("ᠪᠡᠢ") {
                    target_harmony = Some(VowelClass::Front);
                }
            } else if back_pos.len() >= 2 && front_pos.len() == 1 {
                let locked_b = (0..chars.len().saturating_sub(1)).any(|i| {
                    (matches!(chars[i], 'ᠬ' | 'ᠭ') && matches!(chars[i + 1], 'ᠠ' | 'ᠣ' | 'ᠤ'))
                        || (matches!(chars[i], 'ᠠ' | 'ᠣ' | 'ᠤ')
                            && matches!(chars[i + 1], 'ᠬ' | 'ᠭ'))
                });
                let any_front_velar = (0..chars.len().saturating_sub(1)).any(|i| {
                    matches!(chars[i], 'ᠬ' | 'ᠭ') && matches!(chars[i + 1], 'ᠡ' | 'ᠥ' | 'ᠦ')
                });
                if locked_b && !any_front_velar && (plain.ends_with("ᠪᠠ") || plain.ends_with("ᠪᠠᠢ"))
                {
                    target_harmony = Some(VowelClass::Back);
                }
            }
        }

        match target_harmony {
            Some(VowelClass::Front) => {
                for c in &mut chars {
                    if is_back_vowel(*c) {
                        *c = to_front_vowel(*c);
                    }
                }
            }
            Some(VowelClass::Back) => {
                for c in &mut chars {
                    if is_front_vowel(*c) && *c != 'ᠧ' {
                        *c = to_back_vowel(*c);
                    }
                }
            }
            None => {}
        }

        for i in 0..chars.len().saturating_sub(1) {
            match (chars[i], chars[i + 1]) {
                ('ᠤ', 'ᠣ' | 'ᠦ') => chars[i + 1] = 'ᠤ',
                ('ᠦ', 'ᠥ' | 'ᠤ') => chars[i + 1] = 'ᠦ',
                _ => {}
            }
        }

        let vowels: Vec<usize> = chars
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| if is_native_vowel(c) { Some(i) } else { None })
            .collect();
        if vowels.len() >= 2 {
            let first_v = chars[vowels[0]];
            let mut later = &vowels[1..];
            if !later.is_empty() && later[0] == vowels[0] + 1 {
                later = &later[1..];
            }
            match first_v {
                'ᠠ' | 'ᠤ' => {
                    for &idx_v in later {
                        if matches!(chars[idx_v], 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ') {
                            chars[idx_v] = 'ᠤ';
                        }
                    }
                }
                'ᠡ' | 'ᠦ' => {
                    for &idx_v in later {
                        if matches!(chars[idx_v], 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ') {
                            chars[idx_v] = 'ᠦ';
                        }
                    }
                }
                'ᠢ' => {
                    let cur_s: String = chars.iter().collect();
                    let cls_now = if front_velar_lock {
                        VowelClass::Front
                    } else {
                        definite_class(&cur_s).unwrap_or(VowelClass::Front)
                    };
                    let rep = match cls_now {
                        VowelClass::Front => 'ᠦ',
                        VowelClass::Back => 'ᠤ',
                    };
                    for &idx_v in later {
                        if matches!(chars[idx_v], 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ') {
                            chars[idx_v] = rep;
                        }
                    }
                }
                _ => {}
            }
        }

        let target_str: String = chars.into_iter().collect();
        if let Some(cand) = project_to_raw(&s_iy, &target_str) {
            if same_shape_true(&self.shaper, &cand, raw_body, false) {
                return cand;
            }
        }
        if same_shape_true(&self.shaper, &s_iy, raw_body, false) {
            s_iy
        } else {
            raw_body.to_string()
        }
    }

    fn allowed_stem_edit(
        &self,
        raw_stem: &str,
        cand: &str,
        dom_cnt: u32,
        dom_share: f64,
        own_share: f64,
        glyph_mode: bool,
    ) -> bool {
        if !same_shape_true(&self.shaper, cand, raw_stem, true) {
            return false;
        }
        let (pa, _) = lookup_form(raw_stem);
        let (pb, _) = lookup_form(cand);
        if pa == pb {
            return true;
        }
        if has_loan_letter(&pa) {
            return self.table_spellings.get(&fold_ou(&pa)).map(String::as_str)
                == Some(pb.as_str());
        }
        if glyph_mode {
            if self.formal_stems.get(&pa).copied().unwrap_or(0) >= 5 && own_share > 0.05 {
                return false;
            }
            return true;
        }

        let kinds = edit_kinds(&pa, &pb);
        let only_ou_iy = kinds.iter().all(|&k| k == "ou" || k == "oeue" || k == "iy");
        if only_ou_iy {
            if self.is_attested_anywhere(&pa) && dom_share < 0.92 {
                return false;
            }
            return true;
        }

        let only_ou_iy_td_gq = kinds
            .iter()
            .all(|&k| matches!(k, "ou" | "oeue" | "iy" | "td" | "gq"));
        if only_ou_iy_td_gq {
            if !self.is_attested_anywhere(&pa)
                && !raw_stem.chars().any(is_variation_selector)
                && dom_cnt >= 200
                && dom_share >= 0.96
            {
                return true;
            }
            return false;
        }

        let only_harmony = kinds
            .iter()
            .all(|&k| matches!(k, "ou" | "oeue" | "iy" | "harmony"));
        if only_harmony {
            if dom_cnt >= 500 && dom_share >= 0.985 && own_share <= 0.015 {
                return true;
            }
            if self.is_attested_anywhere(&pa) || raw_stem.chars().any(is_variation_selector) {
                return false;
            }
            if has_non_palatal_front_velar(raw_stem) {
                return true;
            }
            let has_b = pa.chars().any(is_back_vowel);
            let has_f = pa.chars().any(is_front_vowel);
            if has_b && has_f && dom_cnt >= 30 && dom_share >= 0.92 {
                return true;
            }
        }
        false
    }

    fn lgbm_confirms_first_vowel(&self, plain_chars: &[char], pos: usize, target_v: char) -> bool {
        if self.mode != EngineMode::Hybrid {
            return true;
        }
        let sk = if matches!(target_v, 'ᠣ' | 'ᠤ') {
            SlotKind::OuInit
        } else {
            SlotKind::OeueInit
        };
        let feats = extract_oov_slot_features(plain_chars, pos, sk);
        let prob_u = self.lgbm_oov.predict_proba(&feats);
        let prob_target = if matches!(target_v, 'ᠤ' | 'ᠦ') {
            prob_u
        } else {
            1.0 - prob_u
        };
        prob_target >= 0.65
    }

    fn decompose_root_lookup(&self, s_body: &str, glyph_mode: bool) -> Option<String> {
        if s_body.contains(MVS)
            || s_body.chars().any(is_variation_selector)
            || has_loan_letter(s_body)
        {
            return None;
        }
        let (plain, _) = lookup_form(s_body);
        let plain_chars: Vec<char> = plain.chars().collect();
        if plain_chars.len() < 4 || self.is_attested_anywhere(&plain) {
            return None;
        }
        let plain_u: String = plain
            .chars()
            .map(|c| match c {
                'ᠣ' => 'ᠤ',
                'ᠥ' => 'ᠦ',
                other => other,
            })
            .collect();
        let front_lock = has_non_palatal_front_velar(s_body);

        for &(back_suf, front_suf) in PRODUCTIVE_SUFFIXES {
            for suf_cand in [back_suf, front_suf] {
                let suf_len = suf_cand.chars().count();
                if plain_chars.len() <= suf_len + 1 || !plain_u.ends_with(suf_cand) {
                    continue;
                }
                let root_len = plain_chars.len() - suf_len;
                let raw_root_chars = &plain_chars[..root_len];
                if root_len < 3 || !raw_root_chars.iter().copied().any(is_vowel) {
                    continue;
                }
                // Poppe §224：以喉音 `ᠭ` 起始的使动与副动词后缀（`-ᠭᠤᠯ/-ᠭᠦᠯ`、`-ᠭᠠᠳ/-ᠭᠡᠳ`、`-ᠭᠠᠷᠠᠢ/-ᠭᠡᠷᠡᠢ`）
                // 连接在元音、双元音或流音 `ᠯ/ᠷ` 结尾的动词词根之后。
                if suf_cand.starts_with('ᠭ')
                    && matches!(suf_cand, "ᠭᠤᠯ" | "ᠭᠦᠯ" | "ᠭᠠᠳ" | "ᠭᠡᠳ" | "ᠭᠠᠷᠠᠢ" | "ᠭᠡᠷᠡᠢ")
                {
                    let last_rc = raw_root_chars[root_len - 1];
                    if !is_vowel(last_rc) && !matches!(last_rc, 'ᠯ' | 'ᠷ' | 'ᠶ') {
                        continue;
                    }
                }
                let raw_root: String = raw_root_chars.iter().collect();
                let vk_root = shape_key(&self.shaper, &raw_root);

                let mut chosen_root: Option<String> = None;
                let mut dom_c: u32 = 35;
                let min_root_cnt: u32 = if root_len == 3 { 150 } else { 15 };

                if let Some(bag) = self.classes.get(&vk_root) {
                    let full_tot: u32 = bag
                        .iter()
                        .filter(|(sp, _)| sp.chars().count() == root_len)
                        .map(|(_, c)| *c)
                        .sum();
                    if let Some((dom, cnt)) = bag.iter().find(|(sp, _)| {
                        sp.chars().count() == root_len
                            && (!front_lock || definite_class(sp) != Some(VowelClass::Back))
                    }) {
                        if *cnt >= min_root_cnt
                            && full_tot > 0
                            && (*cnt as f64) / (full_tot as f64) >= self.dominance
                        {
                            chosen_root = Some(dom.clone());
                            dom_c = *cnt;
                        }
                    }
                } else if root_len >= 4 {
                    if let Some(ref_sp) = self
                        .cyr_roots
                        .get(&vk_root)
                        .or_else(|| self.cyr_dict.get(&vk_root))
                    {
                        let ref_chars: Vec<char> = ref_sp.chars().collect();
                        if ref_chars.len() == root_len {
                            let mut r_chars = raw_root_chars.to_vec();
                            if glyph_mode
                                && matches!(r_chars[0], 'ᠲ' | 'ᠳ')
                                && matches!(ref_chars[0], 'ᠲ' | 'ᠳ')
                            {
                                r_chars[0] = ref_chars[0];
                            }
                            let ov = r_chars.iter().position(|&c| is_vowel(c));
                            let rv = ref_chars.iter().copied().find(|&c| is_vowel(c));
                            let mut lgbm_ok = true;
                            if let (Some(ov_idx), Some(mut ref_v)) = (ov, rv) {
                                if matches!(r_chars[ov_idx], 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ')
                                    && matches!(ref_v, 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ')
                                {
                                    if front_lock && matches!(ref_v, 'ᠣ' | 'ᠤ') {
                                        ref_v = to_front_vowel(ref_v);
                                    }
                                    if ref_v != r_chars[ov_idx]
                                        && !self.lgbm_confirms_first_vowel(
                                            &plain_chars,
                                            ov_idx,
                                            ref_v,
                                        )
                                    {
                                        lgbm_ok = false;
                                    } else {
                                        r_chars[ov_idx] = ref_v;
                                    }
                                }
                            }
                            if lgbm_ok {
                                chosen_root = Some(r_chars.into_iter().collect());
                            }
                        }
                    }
                }

                if let Some(mut cr) = chosen_root {
                    if front_lock {
                        cr = to_front_str(&cr);
                    }
                    let r_cls = vowel_class(&cr);
                    let re_suf = match r_cls {
                        VowelClass::Back => back_suf,
                        VowelClass::Front => front_suf,
                    };
                    let combined = format!("{cr}{re_suf}");
                    let rebuilt = self.harmonize_body_laws(&combined, false);
                    let ae_diffs = plain
                        .chars()
                        .zip(rebuilt.chars())
                        .filter(|&(x, y)| {
                            (x == 'ᠠ' && y == 'ᠡ')
                                || (x == 'ᠡ' && y == 'ᠠ')
                                || (matches!(x, 'ᠣ' | 'ᠤ') && matches!(y, 'ᠥ' | 'ᠦ'))
                                || (matches!(x, 'ᠥ' | 'ᠦ') && matches!(y, 'ᠣ' | 'ᠤ'))
                        })
                        .count();
                    if ae_diffs >= 2 && !front_lock && !glyph_mode {
                        continue;
                    }
                    if let Some(proj) = project_to_raw(s_body, &rebuilt) {
                        if self.allowed_stem_edit(
                            s_body,
                            &proj,
                            dom_c.max(35),
                            0.95,
                            0.0,
                            glyph_mode,
                        ) {
                            return Some(proj);
                        }
                    }
                }
            }
        }
        None
    }

    fn predict_lgbm_oov(&self, s_harm: &str) -> String {
        if self.mode == EngineMode::Laws {
            return s_harm.to_string();
        }
        if s_harm.chars().any(is_variation_selector) || has_loan_letter(s_harm) {
            return s_harm.to_string();
        }
        let (plain, _) = lookup_form(s_harm);
        if self.mode != EngineMode::Lgbm && self.is_attested_anywhere(&plain) {
            return s_harm.to_string();
        }
        let plain_chars: Vec<char> = plain.chars().collect();
        if self.mode != EngineMode::Lgbm && plain_chars.len() < 7 {
            return s_harm.to_string();
        }
        let vowels: Vec<usize> = plain_chars
            .iter()
            .enumerate()
            .filter_map(|(i, &c)| if is_vowel(c) { Some(i) } else { None })
            .collect();
        if vowels.is_empty() {
            return s_harm.to_string();
        }
        let v0 = vowels[0];
        let mut chars = plain_chars.clone();
        let mut queries: Vec<(usize, SlotKind, char, char)> = Vec::new();

        match chars[v0] {
            'ᠣ' | 'ᠤ' => queries.push((v0, SlotKind::OuInit, 'ᠣ', 'ᠤ')),
            'ᠥ' | 'ᠦ' => queries.push((v0, SlotKind::OeueInit, 'ᠥ', 'ᠦ')),
            _ => {}
        }
        if matches!(chars[v0], 'ᠣ' | 'ᠥ') {
            for &idx in &vowels[1..] {
                if idx == v0 + 1 {
                    continue;
                }
                match chars[idx] {
                    'ᠣ' | 'ᠤ' => queries.push((idx, SlotKind::OuLater, 'ᠣ', 'ᠤ')),
                    'ᠥ' | 'ᠦ' => queries.push((idx, SlotKind::OeueLater, 'ᠥ', 'ᠦ')),
                    _ => {}
                }
            }
        }
        if queries.is_empty() {
            return s_harm.to_string();
        }
        let mut changed = false;
        for (pos, sk, c0, c1) in queries {
            let slot_thr = if self.mode == EngineMode::Lgbm {
                0.52
            } else if matches!(sk, SlotKind::OuLater | SlotKind::OeueLater) {
                0.985
            } else {
                self.oov_threshold
            };
            let feats = extract_oov_slot_features(&plain_chars, pos, sk);
            let p = self.lgbm_oov.predict_proba(&feats);
            if p >= slot_thr && chars[pos] != c1 {
                chars[pos] = c1;
                changed = true;
            } else if p <= 1.0 - slot_thr && chars[pos] != c0 {
                chars[pos] = c0;
                changed = true;
            }
        }
        if !changed {
            return s_harm.to_string();
        }
        let target_str: String = chars.into_iter().collect();
        if let Some(proj) = project_to_raw(s_harm, &target_str) {
            if same_shape_true(&self.shaper, &proj, s_harm, false) {
                return self.harmonize_body_laws(&proj, false);
            }
        }
        s_harm.to_string()
    }

    pub fn choose_stem(
        &self,
        raw_stem: &str,
        prev_stem: &str,
        next_stem: &str,
        prev_cue: &str,
        trail_punct: &str,
        glyph_mode: bool,
    ) -> (String, &'static str) {
        if raw_stem.is_empty() {
            return (String::new(), "none");
        }
        let s_iy_cand = standard_iy(raw_stem);
        let s_iy = if same_shape_true(&self.shaper, &s_iy_cand, raw_stem, false) {
            s_iy_cand
        } else {
            raw_stem.to_string()
        };

        if self.mode == EngineMode::Lgbm {
            if let Some((body, sep_v)) = s_iy.rsplit_once(MVS) {
                let b_harm = self.harmonize_body_laws(body, true);
                let b_out = self.predict_lgbm_oov(&b_harm);
                let mut sv = sep_v.to_string();
                if let Some(cls) = definite_class(&b_out) {
                    if sv == "ᠠ" || sv == "ᠡ" {
                        sv = if cls == VowelClass::Back {
                            "ᠠ".to_string()
                        } else {
                            "ᠡ".to_string()
                        };
                    }
                }
                let cand = standard_iy(&format!("{b_out}{MVS}{sv}"));
                if same_shape_true(&self.shaper, &cand, raw_stem, false) {
                    return (cand, "lgbm");
                }
                return (s_iy, "rules");
            }
            let harm = self.harmonize_body_laws(&s_iy, false);
            return (self.predict_lgbm_oov(&harm), "lgbm");
        }

        if let Some((body_raw, sep_v_str)) = s_iy.rsplit_once(MVS) {
            let (plain_body, _) = lookup_form(body_raw);
            let b_cls = definite_class(&plain_body);
            let v_cls = match sep_v_str {
                "ᠠ" => Some(VowelClass::Back),
                "ᠡ" => Some(VowelClass::Front),
                _ => None,
            };
            if let (Some(bc_val), Some(vc_val)) = (b_cls, v_cls) {
                if bc_val != vc_val && !s_iy.chars().any(is_variation_selector) {
                    let front_b = to_front_str(&plain_body);
                    let back_b = to_back_str(&plain_body);
                    let front_full = standard_iy(&format!("{front_b}{MVS}ᠡ"));
                    let back_full = standard_iy(&format!("{back_b}{MVS}ᠠ"));
                    let fc = self.formal_stems.get(&front_full).copied().unwrap_or(0)
                        + self.ctx_stems.get(&front_full).copied().unwrap_or(0);
                    let bc = self.formal_stems.get(&back_full).copied().unwrap_or(0)
                        + self.ctx_stems.get(&back_full).copied().unwrap_or(0);
                    if fc >= 20 && (fc as u64) >= 15 * (bc.max(1) as u64) {
                        if let Some(cand) = project_to_raw(&s_iy, &front_full) {
                            if same_shape_true(&self.shaper, &cand, raw_stem, glyph_mode) {
                                return (cand, "lexicon");
                            }
                        }
                    } else if bc >= 20 && (bc as u64) >= 15 * (fc.max(1) as u64) {
                        if let Some(cand) = project_to_raw(&s_iy, &back_full) {
                            if same_shape_true(&self.shaper, &cand, raw_stem, glyph_mode) {
                                return (cand, "lexicon");
                            }
                        }
                    }
                }
            }

            let (chosen_body, src) = self.choose_body(
                body_raw, prev_stem, next_stem, prev_cue, "", true, glyph_mode,
            );
            let mut cls = definite_class(&chosen_body);
            if cls.is_none() && has_non_palatal_front_velar(&chosen_body) {
                cls = Some(VowelClass::Front);
            }
            let mut sv = sep_v_str.to_string();
            if let Some(c) = cls {
                if sv == "ᠠ" || sv == "ᠡ" {
                    sv = if c == VowelClass::Back {
                        "ᠠ".to_string()
                    } else {
                        "ᠡ".to_string()
                    };
                }
            }
            let cand = standard_iy(&format!("{chosen_body}{MVS}{sv}"));
            if same_shape_true(&self.shaper, &cand, raw_stem, glyph_mode) {
                return (cand, src);
            }
            return (s_iy, "iy_law");
        }

        self.choose_body(
            &s_iy,
            prev_stem,
            next_stem,
            prev_cue,
            trail_punct,
            false,
            glyph_mode,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn choose_body(
        &self,
        s_body: &str,
        prev_stem: &str,
        next_stem: &str,
        prev_cue: &str,
        trail_punct: &str,
        has_mvs_tail: bool,
        glyph_mode: bool,
    ) -> (String, &'static str) {
        if !s_body
            .chars()
            .all(|c| ('\u{1820}'..='\u{18aa}').contains(&c) || is_variation_selector(c))
        {
            return (s_body.to_string(), "none");
        }

        let front_lock = has_non_palatal_front_velar(s_body);
        let (plain, _) = lookup_form(s_body);
        let plain_q = if front_lock {
            to_front_str(&plain)
        } else {
            plain
        };
        let plain_lookup = if has_mvs_tail {
            standard_iy(&plain_q)
        } else {
            plain_q
        };
        let plain_len = plain_lookup.chars().count();

        // 阶段 1：基于上下文特征的 LightGBM 同形词重排器
        if self.mode == EngineMode::Hybrid && !has_mvs_tail && !front_lock && !glyph_mode {
            if let Some(group) = self.homograph_groups.get(&plain_lookup) {
                let grp_formal_tot: u32 = group
                    .iter()
                    .map(|m| self.formal_stems.get(m).copied().unwrap_or(0))
                    .sum();
                let own_formal = self.formal_stems.get(&plain_lookup).copied().unwrap_or(0);
                let own_f_share = (own_formal as f64) / (grp_formal_tot.max(1) as f64);
                if own_f_share <= 0.12 {
                    if let Some(own_idx) = group.iter().position(|m| m == &plain_lookup) {
                        let probs: Vec<f64> = group
                            .iter()
                            .map(|c| {
                                let f = self.ctx_features(
                                    c,
                                    group,
                                    prev_stem,
                                    next_stem,
                                    prev_cue,
                                    trail_punct,
                                );
                                self.lgbm_ctx.predict_proba(&f)
                            })
                            .collect();
                        let mut best_idx = 0usize;
                        for (i, &p) in probs.iter().enumerate() {
                            if p > probs[best_idx] {
                                best_idx = i;
                            }
                        }
                        let own_prob = probs[own_idx].max(1e-4);
                        let best_prob = probs[best_idx];
                        if best_idx != own_idx
                            && (best_prob / own_prob) >= self.ctx_ratio_threshold
                            && best_prob >= 0.90
                        {
                            if let Some(proj) = project_to_raw(s_body, &group[best_idx]) {
                                if self.allowed_stem_edit(s_body, &proj, 100, 0.95, 0.0, glyph_mode)
                                {
                                    return (proj, "lgbm_ctx");
                                }
                            }
                        }
                    }
                }
            }
        }

        // 阶段 2：基于 UTN #57 书写单元的正式词表视觉等价类检索
        let vk = shape_key(&self.shaper, &plain_lookup);
        let spellings = self.classes.get(&vk);
        if let Some(sp_list) = spellings {
            let full_class_tot: u32 = sp_list
                .iter()
                .filter(|(sp, _)| sp.chars().count() == plain_len)
                .map(|(_, c)| *c)
                .sum();

            let mut filtered: Vec<(&str, u32)> = Vec::new();
            for (sp, cnt) in sp_list {
                if sp.chars().count() != plain_len {
                    continue;
                }
                if front_lock && definite_class(sp) == Some(VowelClass::Back) {
                    continue;
                }
                if let Some(proj_sp) = project_to_raw(s_body, sp) {
                    if same_shape_true(&self.shaper, &proj_sp, s_body, glyph_mode) {
                        filtered.push((sp.as_str(), *cnt));
                    }
                }
            }

            if !filtered.is_empty() && full_class_tot > 0 {
                let (dom, dom_cnt) = filtered[0];
                let dom_share = (dom_cnt as f64) / (full_class_tot as f64);
                let ts = self.table_spellings.get(&fold_ou(&plain_lookup));

                if let Some(&(_, own_cnt)) = filtered
                    .iter()
                    .find(|&&(sp, _)| sp == plain_lookup.as_str())
                {
                    let own_share = (own_cnt as f64) / (full_class_tot as f64);
                    if full_class_tot >= 25 && dom_share >= 0.91 && own_share <= 0.09 {
                        if let Some(proj_dom) = project_to_raw(s_body, dom) {
                            if self.allowed_stem_edit(
                                s_body, &proj_dom, dom_cnt, dom_share, own_share, glyph_mode,
                            ) {
                                return (proj_dom, "lexicon");
                            }
                        }
                    }
                    if let Some(ts_val) = ts {
                        if ts_val != &plain_lookup && own_share <= 0.12 {
                            if let Some(&(_, ts_cnt)) =
                                filtered.iter().find(|&&(sp, _)| sp == ts_val.as_str())
                            {
                                let ts_share = (ts_cnt as f64) / (full_class_tot as f64);
                                if ts_share >= 0.85 {
                                    if let Some(proj_ts) = project_to_raw(s_body, ts_val) {
                                        if self.allowed_stem_edit(
                                            s_body, &proj_ts, ts_cnt, ts_share, own_share,
                                            glyph_mode,
                                        ) {
                                            return (proj_ts, "table");
                                        }
                                    }
                                }
                            }
                        }
                    }
                    let proj_own =
                        project_to_raw(s_body, &plain_lookup).unwrap_or_else(|| s_body.to_string());
                    return (proj_own, "lexicon");
                }

                if dom_share >= self.dominance
                    && !(plain_lookup.ends_with("ᠢᠢ") && dom.ends_with("ᠢᠶ") && full_class_tot < 15)
                {
                    if let Some(proj_dom) = project_to_raw(s_body, dom) {
                        if self.allowed_stem_edit(
                            s_body, &proj_dom, dom_cnt, dom_share, 0.0, glyph_mode,
                        ) {
                            return (proj_dom, "lexicon");
                        }
                    }
                }
                if let Some(ts_val) = ts {
                    if let Some(&(_, ts_cnt)) =
                        filtered.iter().find(|&&(sp, _)| sp == ts_val.as_str())
                    {
                        if (ts_cnt as f64) / (full_class_tot as f64) >= 0.50 {
                            if let Some(proj_ts) = project_to_raw(s_body, ts_val) {
                                if self.allowed_stem_edit(
                                    s_body,
                                    &proj_ts,
                                    ts_cnt,
                                    dom_share.max(0.92),
                                    0.0,
                                    glyph_mode,
                                ) {
                                    return (proj_ts, "table");
                                }
                            }
                        }
                    }
                }
            }
        }

        // 阶段 3：圆唇元音标准写法表精确检索
        if let Some(ts) = self.table_spellings.get(&fold_ou(&plain_lookup)) {
            if ts.chars().count() == plain_len
                && (!front_lock || definite_class(ts) != Some(VowelClass::Back))
            {
                if let Some(proj) = project_to_raw(s_body, ts) {
                    if self.allowed_stem_edit(s_body, &proj, 50, 0.95, 0.0, glyph_mode) {
                        return (proj, "table");
                    }
                }
            }
        }

        // 阶段 4：西里尔词头核实词典检索（混合模式下结合 LightGBM 首音节音位后验联合判定）
        if !self.is_attested_anywhere(&plain_lookup) && spellings.is_none() {
            if let Some(listed) = self.cyr_dict.get(&vk).or_else(|| self.cyr_roots.get(&vk)) {
                let listed_chars: Vec<char> = listed.chars().collect();
                let mut chars: Vec<char> = plain_lookup.chars().collect();
                if listed_chars.len() == chars.len() {
                    if glyph_mode
                        && matches!(chars[0], 'ᠲ' | 'ᠳ')
                        && matches!(listed_chars[0], 'ᠲ' | 'ᠳ')
                    {
                        chars[0] = listed_chars[0];
                    }
                    let ov = chars.iter().position(|&c| is_vowel(c));
                    let rv = listed_chars.iter().copied().find(|&c| is_vowel(c));
                    let mut lgbm_ok = true;
                    let orig_chars: Vec<char> = plain_lookup.chars().collect();
                    if let (Some(ov_idx), Some(mut ref_v)) = (ov, rv) {
                        if matches!(chars[ov_idx], 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ')
                            && matches!(ref_v, 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ')
                        {
                            if front_lock && matches!(ref_v, 'ᠣ' | 'ᠤ') {
                                ref_v = to_front_vowel(ref_v);
                            }
                            if ref_v != chars[ov_idx]
                                && !self.lgbm_confirms_first_vowel(&orig_chars, ov_idx, ref_v)
                            {
                                lgbm_ok = false;
                            } else {
                                chars[ov_idx] = ref_v;
                            }
                        }
                    }
                    if lgbm_ok {
                        let cand_str: String = chars.into_iter().collect();
                        if let Some(cand_raw) = project_to_raw(s_body, &cand_str) {
                            let cand_harm = self.harmonize_body_laws(&cand_raw, has_mvs_tail);
                            if self.allowed_stem_edit(s_body, &cand_harm, 35, 0.95, 0.0, glyph_mode)
                            {
                                return (cand_harm, "cyrillic+lgbm");
                            }
                        }
                    }
                }
            }
        }

        // 阶段 5：屈折/派生后缀剥离与词根形态回查
        if !has_mvs_tail {
            if let Some(decomp) = self.decompose_root_lookup(s_body, glyph_mode) {
                return (decomp, "root_decomp");
            }
        }

        // 阶段 6：词干内部音系和谐律与长词 LightGBM 音位推断
        let harm = self.harmonize_body_laws(s_body, has_mvs_tail);
        if self.mode == EngineMode::Hybrid && !has_mvs_tail && !glyph_mode {
            let lgbm_out = self.predict_lgbm_oov(&harm);
            if lgbm_out != harm {
                return (lgbm_out, "lgbm_oov");
            }
        }
        let src = if harm != s_body {
            "harmony_law"
        } else {
            "none"
        };
        (harm, src)
    }

    pub fn is_detached_suffix(&self, core_mvs: &str) -> bool {
        if core_mvs.contains(MVS) || core_mvs.chars().any(is_variation_selector) {
            return false;
        }
        let (plain, _) = lookup_form(core_mvs);
        let plain_std = standard_iy(&plain);
        if matches!(
            plain_std.as_str(),
            "ᠪᠣᠯ"
                | "ᠪᠤᠯ"
                | "ᠪᠠ"
                | "ᠪᠡ"
                | "ᠳᠠ"
                | "ᠳᠡ"
                | "ᠤᠤ"
                | "ᠦᠦ"
                | "ᠴᠤ"
                | "ᠴᠦ"
                | "ᠣᠨ"
                | "ᠲᠣ"
        ) {
            return false;
        }
        if particle_case(core_mvs).is_some() {
            return true;
        }
        self.allomorphs.contains_key(&plain_std)
            && self.formal_stems.get(&plain_std).copied().unwrap_or(0) < 30
    }

    #[inline]
    pub(crate) fn is_word_space(ch: char) -> bool {
        ch.is_whitespace() && ch != NNBSP
    }

    pub(crate) fn split_whitespace_preserving(text: &str) -> Vec<(bool, &str)> {
        let mut out = Vec::new();
        let mut last = 0usize;
        let mut in_ws: Option<bool> = None;
        for (idx, ch) in text.char_indices() {
            let ws = Self::is_word_space(ch);
            match in_ws {
                None => in_ws = Some(ws),
                Some(prev) if prev != ws => {
                    out.push((prev, &text[last..idx]));
                    last = idx;
                    in_ws = Some(ws);
                }
                _ => {}
            }
        }
        if let Some(prev) = in_ws {
            out.push((prev, &text[last..]));
        }
        out
    }

    fn is_clause_end(trail: &str) -> bool {
        trail
            .chars()
            .any(|c| matches!(c, '᠃' | '᠉' | '!' | '?' | '！' | '？' | '。'))
    }

    fn parse_stem_punct_suffix(orig_core: &str) -> Option<(&str, &str, &str)> {
        // 解析形如 `词干 + 书名号/引号 + MVS/NNBSP + 附加成分` 的复合词元
        let mut s1_end = 0usize;
        for (idx, ch) in orig_core.char_indices() {
            if ('\u{1820}'..='\u{18aa}').contains(&ch)
                || matches!(ch, '\u{180b}' | '\u{180c}' | '\u{180d}' | '\u{180f}')
            {
                s1_end = idx + ch.len_utf8();
            } else {
                break;
            }
        }
        if s1_end == 0 || s1_end >= orig_core.len() {
            return None;
        }
        let rem = &orig_core[s1_end..];
        let mut m_end = 0usize;
        for (idx, ch) in rem.char_indices() {
            if ch == MVS || ch == NNBSP {
                m_end = idx;
                break;
            }
            if ('\u{1820}'..='\u{18aa}').contains(&ch) {
                return None;
            }
        }
        if m_end == 0 {
            return None;
        }
        let suf_part = &rem[m_end..];
        let valid_suf = suf_part.chars().skip(1).all(|ch| {
            ('\u{1820}'..='\u{18aa}').contains(&ch)
                || is_variation_selector(ch)
                || ch == MVS
                || ch == NNBSP
        });
        if !valid_suf || suf_part.chars().count() < 2 {
            return None;
        }
        Some((&orig_core[..s1_end], &rem[..m_end], suf_part))
    }

    /// 对输入文本执行视觉等价正字法恢复，返回 `(规范化文本, 修改明细列表)`。
    pub fn correct_text_detailed(&self, text: &str, glyph_mode: bool) -> (String, Vec<WordEdit>) {
        self.correct_text_with_options(text, glyph_mode, true)
    }

    /// 同时执行同形码位恢复与格附加成分音变校对（Poppe §§281–309）。
    pub fn correct_grammar(&self, text: &str) -> String {
        self.correct_text_with_options(text, false, false).0
    }

    pub fn correct_text_with_options(
        &self,
        text: &str,
        glyph_mode: bool,
        same_rendering: bool,
    ) -> (String, Vec<WordEdit>) {
        let (first_text, mut edits) = self.correct_single_pass(text, glyph_mode, same_rendering);
        if edits.is_empty() {
            return (first_text, edits);
        }
        let (second_text, second_edits) =
            self.correct_single_pass(&first_text, glyph_mode, same_rendering);
        if second_edits.is_empty() {
            return (first_text, edits);
        }
        for se in second_edits {
            if let Some(existing) = edits.iter_mut().find(|e| e.token_index == se.token_index) {
                existing.after = se.after;
                existing.kinds = edit_kinds(&existing.before, &existing.after)
                    .into_iter()
                    .map(str::to_string)
                    .collect();
            } else {
                edits.push(se);
            }
        }
        edits.sort_by_key(|e| e.token_index);
        (second_text, edits)
    }

    fn correct_single_pass(
        &self,
        text: &str,
        glyph_mode: bool,
        same_rendering: bool,
    ) -> (String, Vec<WordEdit>) {
        let chunks = Self::split_whitespace_preserving(text);
        let mut out_chunks: Vec<String> = chunks.iter().map(|(_, s)| (*s).to_string()).collect();

        struct TokenSlot<'a> {
            chunk_idx: usize,
            lead: &'a str,
            core: &'a str,
            trail: &'a str,
        }

        let mut slots: Vec<TokenSlot<'_>> = Vec::new();
        for (ci, &(is_ws, seg)) in chunks.iter().enumerate() {
            if !is_ws && !seg.is_empty() {
                let (lead, core, trail) = split_token_punctuation(seg);
                slots.push(TokenSlot {
                    chunk_idx: ci,
                    lead,
                    core,
                    trail,
                });
            }
        }

        let mut edits = Vec::new();
        let mut prev_fixed_mvs: Option<String> = None;

        for idx in 0..slots.len() {
            let orig_core = slots[idx].core;
            if orig_core.is_empty() {
                continue;
            }
            let lead = slots[idx].lead;
            let trail = slots[idx].trail;
            let ci = slots[idx].chunk_idx;

            // 处理以 MVS/NNBSP 起始的独立附加成分片段
            let first_ch = orig_core.chars().next().unwrap_or('\0');
            if (first_ch == MVS || first_ch == NNBSP) && prev_fixed_mvs.is_some() {
                let p_prev = prev_fixed_mvs.as_deref().unwrap_or("");
                let rest = &orig_core[first_ch.len_utf8()..];
                let seps_rest: Vec<char> =
                    rest.chars().filter(|&c| c == MVS || c == NNBSP).collect();
                let rest_mvs = rest.replace(NNBSP, "\u{180e}");
                let sub_parts: Vec<String> = rest_mvs
                    .split(MVS)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
                let (p_stem, mut p_sufs) = split_word(p_prev);
                let base_n = p_sufs.len();
                p_sufs.extend(sub_parts);
                let all_fixed = self.standard_suffixes(&p_stem, &p_sufs, false);
                let fixed_subs = &all_fixed[base_n..];
                let cand_rest = fixed_subs.join("\u{180e}");
                if fixed_subs.len() == seps_rest.len() + 1
                    && same_shape_true(&self.shaper, &cand_rest, &rest_mvs, true)
                {
                    let mut restored_rest = fixed_subs[0].clone();
                    for (sep, part) in seps_rest.iter().zip(&fixed_subs[1..]) {
                        restored_rest.push(*sep);
                        restored_rest.push_str(part);
                    }
                    let new_tok = format!("{lead}{first_ch}{restored_rest}{trail}");
                    if new_tok != out_chunks[ci] {
                        let kinds = edit_kinds(&rest_mvs, &cand_rest)
                            .into_iter()
                            .map(str::to_string)
                            .collect();
                        edits.push(WordEdit {
                            token_index: idx,
                            before: out_chunks[ci].clone(),
                            after: new_tok.clone(),
                            kinds,
                            source: "detached_mvs_suffix".to_string(),
                        });
                        out_chunks[ci] = new_tok;
                    }
                    prev_fixed_mvs = Some(format!("{p_prev}{MVS}{cand_rest}"));
                    continue;
                }
            }

            // 处理词干与附加成分之间带有书名号或引号的词元
            let has_non_mn = orig_core.chars().any(|ch| {
                !(('\u{1820}'..='\u{18aa}').contains(&ch)
                    || is_variation_selector(ch)
                    || ch == MVS
                    || ch == NNBSP)
            });
            if has_non_mn {
                if let Some((st_part, mid_punct, suf_part)) =
                    Self::parse_stem_punct_suffix(orig_core)
                {
                    let (fixed_st, src) =
                        self.choose_stem(st_part, "<s>", "</s>", "", "", glyph_mode);
                    let sep_ch = suf_part.chars().next().unwrap_or(MVS);
                    let suf_after = &suf_part[sep_ch.len_utf8()..];
                    let suf_body = suf_after.replace(NNBSP, "\u{180e}");
                    let suf_list: Vec<String> = suf_body.split(MVS).map(str::to_string).collect();
                    let fixed_sufs = self.standard_suffixes(&fixed_st, &suf_list, true);
                    let cand_suf = fixed_sufs.join("\u{180e}");
                    let new_tok = if same_shape_true(&self.shaper, &cand_suf, &suf_body, true) {
                        let suf_seps: Vec<char> = suf_after
                            .chars()
                            .filter(|&c| c == MVS || c == NNBSP)
                            .collect();
                        let mut restored_suf = fixed_sufs[0].clone();
                        for (s, p) in suf_seps.iter().zip(&fixed_sufs[1..]) {
                            restored_suf.push(*s);
                            restored_suf.push_str(p);
                        }
                        format!("{lead}{fixed_st}{mid_punct}{sep_ch}{restored_suf}{trail}")
                    } else {
                        format!("{lead}{fixed_st}{mid_punct}{suf_part}{trail}")
                    };
                    if new_tok != out_chunks[ci] {
                        edits.push(WordEdit {
                            token_index: idx,
                            before: out_chunks[ci].clone(),
                            after: new_tok.clone(),
                            kinds: vec!["ou".to_string()],
                            source: src.to_string(),
                        });
                        out_chunks[ci] = new_tok;
                    }
                    prev_fixed_mvs = Some(fixed_st);
                } else {
                    prev_fixed_mvs = Some(orig_core.replace(NNBSP, "\u{180e}"));
                }
                continue;
            }

            let seps: Vec<char> = orig_core
                .chars()
                .filter(|&c| c == MVS || c == NNBSP)
                .collect();
            let core_mvs = orig_core.replace(NNBSP, "\u{180e}");
            let (stem, sufs) = split_word(&core_mvs);

            let (fixed_mvs, edit_src): (String, String) = if self.mode != EngineMode::Lgbm
                && sufs.is_empty()
                && prev_fixed_mvs.is_some()
                && self.is_detached_suffix(&core_mvs)
            {
                let p_prev = prev_fixed_mvs.as_deref().unwrap_or("");
                let (p_stem, mut p_sufs) = split_word(p_prev);
                let p_stem_norm = if p_stem.contains(MVS) {
                    p_stem
                } else {
                    self.harmonize_body_laws(&p_stem, false)
                };
                p_sufs.push(core_mvs.clone());
                let cand_suf = self
                    .standard_suffixes(&p_stem_norm, &p_sufs, false)
                    .pop()
                    .unwrap_or_else(|| core_mvs.clone());
                if cand_suf != core_mvs && same_shape_true(&self.shaper, &cand_suf, &core_mvs, true)
                {
                    (cand_suf, "detached_suffix".to_string())
                } else {
                    (core_mvs.clone(), "none".to_string())
                }
            } else {
                let (prev_stem, prev_cue) = if idx == 0 || Self::is_clause_end(slots[idx - 1].trail)
                {
                    ("<s>".to_string(), String::new())
                } else {
                    let (p_st, p_sf) = split_word(prev_fixed_mvs.as_deref().unwrap_or(""));
                    let ps = if p_st.is_empty() {
                        "<s>".to_string()
                    } else {
                        standard_iy(&lookup_form(&p_st).0)
                    };
                    let pc = if let Some(last_s) = p_sf.last() {
                        standard_iy(&lookup_form(last_s).0)
                    } else if ps.ends_with("ᠭᠰᠠᠨ") {
                        "ᠭᠰᠠᠨ".to_string()
                    } else if ps.ends_with("ᠭᠰᠡᠨ") {
                        "ᠭᠰᠡᠨ".to_string()
                    } else {
                        String::new()
                    };
                    (ps, pc)
                };

                let next_stem = if idx + 1 >= slots.len() || Self::is_clause_end(trail) {
                    "</s>".to_string()
                } else {
                    let nxt_c = slots[idx + 1].core.replace(NNBSP, "\u{180e}");
                    let (nxt_st, _) = split_word(&nxt_c);
                    if nxt_st.is_empty() {
                        "</s>".to_string()
                    } else {
                        standard_iy(&lookup_form(&nxt_st).0)
                    }
                };

                let (new_stem, st_src) =
                    self.choose_stem(&stem, &prev_stem, &next_stem, &prev_cue, trail, glyph_mode);
                let harm_sufs = self.standard_suffixes_opts(&new_stem, &sufs, true, same_rendering);
                let vow_sufs = self.standard_suffixes_opts(&new_stem, &sufs, false, same_rendering);

                let mut candidates: Vec<(String, Vec<String>)> = vec![
                    (new_stem.clone(), harm_sufs.clone()),
                    (new_stem.clone(), vow_sufs.clone()),
                ];
                if new_stem != stem {
                    candidates.push((stem.clone(), harm_sufs));
                    candidates.push((stem.clone(), vow_sufs));
                    candidates.push((new_stem, sufs.clone()));
                }

                let mut chosen = core_mvs.clone();
                let mut src_label = "none".to_string();
                for (c_st, c_sf) in candidates {
                    let mut cand = c_st.clone();
                    for sf in &c_sf {
                        cand.push(MVS);
                        cand.push_str(sf);
                    }
                    if cand != core_mvs
                        && (!same_rendering
                            || same_shape_true(&self.shaper, &cand, &core_mvs, true))
                    {
                        let mut parts_src = Vec::new();
                        if c_st != stem {
                            parts_src.push(st_src);
                        }
                        if c_sf != sufs {
                            parts_src.push("suffix");
                        }
                        src_label = parts_src.join("+");
                        chosen = cand;
                        break;
                    }
                }
                (chosen, src_label)
            };

            prev_fixed_mvs = Some(fixed_mvs.clone());
            let parts: Vec<&str> = fixed_mvs.split(MVS).collect();
            let restored = if parts.len() == seps.len() + 1 {
                let mut r = parts[0].to_string();
                for (sep, p) in seps.iter().zip(&parts[1..]) {
                    r.push(*sep);
                    r.push_str(p);
                }
                r
            } else {
                orig_core.to_string()
            };

            if restored != orig_core {
                let new_tok = format!("{lead}{restored}{trail}");
                let kinds = edit_kinds(orig_core, &restored)
                    .into_iter()
                    .map(str::to_string)
                    .collect();
                edits.push(WordEdit {
                    token_index: idx,
                    before: out_chunks[ci].clone(),
                    after: new_tok.clone(),
                    kinds,
                    source: edit_src,
                });
                out_chunks[ci] = new_tok;
            }
        }

        (out_chunks.concat(), edits)
    }

    pub fn correct_text(&self, text: &str) -> String {
        self.correct_text_detailed(text, false).0
    }

    /// 按文档或段落批量执行正字法恢复，自动识别辅音同形归并（`t/d`、`q/g`）达到字形编码密度阈值的文本段。
    pub fn correct_batch<S: AsRef<str>>(&self, sentences: &[S]) -> Vec<String> {
        let normal: Vec<String> = sentences
            .iter()
            .map(|s| self.correct_text_detailed(s.as_ref(), false).0)
            .collect();
        let glyph: Vec<String> = sentences
            .iter()
            .map(|s| self.correct_text_detailed(s.as_ref(), true).0)
            .collect();

        let mut tot_w = 0usize;
        let mut extra = 0usize;
        for (ns, gs) in normal.iter().zip(glyph.iter()) {
            for (a, b) in ns
                .split(Self::is_word_space)
                .zip(gs.split(Self::is_word_space))
            {
                let ca = split_token_punctuation(a).1;
                let cb = split_token_punctuation(b).1;
                if ca.chars().count() >= 2 {
                    tot_w += 1;
                    if ca != cb {
                        extra += 1;
                    }
                }
            }
        }
        if extra >= 4 && tot_w >= 15 && (extra as f64) / (tot_w as f64) >= 0.08 {
            glyph
        } else {
            normal
        }
    }

    // ── 词典与形态正字法核验（`check`） ──

    /// 对文本中的每个蒙古文词元进行词干/词缀切分、阴阳和谐判定、词表检索与同形词簇诊断。
    pub fn check_text(&self, text: &str) -> Vec<WordCheck> {
        let (_, edits) = self.correct_text_detailed(text, false);
        let mut edit_by_idx: HashMap<usize, &WordEdit> = HashMap::new();
        for e in &edits {
            edit_by_idx.insert(e.token_index, e);
        }

        let mut results = Vec::new();
        let mut tok_idx = 0usize;
        for (is_ws, seg) in Self::split_whitespace_preserving(text) {
            if is_ws || seg.is_empty() {
                continue;
            }
            let (_, orig_core, _) = split_token_punctuation(seg);
            if orig_core.is_empty() {
                tok_idx += 1;
                continue;
            }

            let suggested_core = if let Some(ed) = edit_by_idx.get(&tok_idx) {
                split_token_punctuation(&ed.after).1.to_string()
            } else {
                orig_core.to_string()
            };
            let source = edit_by_idx
                .get(&tok_idx)
                .map(|e| e.source.clone())
                .unwrap_or_else(|| "none".to_string());

            let core_mvs = orig_core.replace(NNBSP, "\u{180e}");
            let (stem, suffixes) = split_word(&core_mvs);
            let (plain_stem, _) = lookup_form(&stem);
            let norm_stem = standard_iy(&plain_stem);

            let formal_count = self.formal_stems.get(&norm_stem).copied().unwrap_or(0);
            let in_dict = self.gege_attested.contains_key(&norm_stem);
            let harmony = vowel_class(&norm_stem);
            let analysis = self.morph_describe(&norm_stem);

            let vk = shape_key(&self.shaper, &norm_stem);
            let homographs: Vec<HomographInfo> = self
                .classes
                .get(&vk)
                .map(|list| {
                    list.iter()
                        .take(5)
                        .map(|(sp, cnt)| HomographInfo {
                            spelling: sp.clone(),
                            latin: tr(sp),
                            formal_count: *cnt,
                        })
                        .collect()
                })
                .unwrap_or_default();

            let status = if suggested_core != orig_core {
                CheckStatus::OrthographicMismatch
            } else if suffixes.is_empty() && formal_count >= 2 {
                CheckStatus::ValidFormal
            } else if suffixes.is_empty() && in_dict {
                CheckStatus::ValidDictionary
            } else if !suffixes.is_empty() && (formal_count >= 2 || in_dict) {
                CheckStatus::ValidStemAndSuffix
            } else if has_loan_letter(&norm_stem) {
                CheckStatus::ValidLoanOrProper
            } else if self.is_known_word_or_root(&norm_stem) {
                if analysis.is_some() {
                    CheckStatus::ValidMorphology
                } else {
                    CheckStatus::ValidInflectedRoot
                }
            } else {
                CheckStatus::UnlistedStem
            };

            let kinds = edit_kinds(orig_core, &suggested_core)
                .into_iter()
                .map(str::to_string)
                .collect();

            results.push(WordCheck {
                raw: orig_core.to_string(),
                latin_raw: tr(orig_core),
                suggested: suggested_core.clone(),
                latin_suggested: tr(&suggested_core),
                status,
                stem,
                suffixes,
                harmony,
                edit_kinds: kinds,
                source,
                formal_count,
                in_dictionary: in_dict,
                homographs,
                analysis,
            });
            tok_idx += 1;
        }
        results
    }

    // ── 输入预测与形态补全（`predict`） ──

    /// 根据当前输入前缀与前文语境，返回词干补全、和谐格词缀补全及下词预测候选。
    pub fn predict(
        &self,
        prefix: &str,
        context: Option<&str>,
        top_k: usize,
    ) -> Vec<PredictionItem> {
        let k = top_k.max(1);
        let mut out: Vec<PredictionItem> = Vec::new();

        let prev_stem_opt: Option<String> = context.and_then(|ctx| {
            let fixed_ctx = self.correct_text(ctx);
            let last_tok = fixed_ctx
                .split(Self::is_word_space)
                .filter(|s| !s.is_empty())
                .last()?;
            let (_, core, _) = split_token_punctuation(last_tok);
            if core.is_empty() {
                return None;
            }
            let (st, _) = split_word(&core.replace(NNBSP, "\u{180e}"));
            Some(standard_iy(&lookup_form(&st).0))
        });
        let prev_id = prev_stem_opt
            .as_deref()
            .and_then(|s| self.word_to_id.get(s).copied());

        // 情形 1：前缀为空且提供上文时，联合输出高频下词预测与前词和谐格词缀建议
        if prefix.is_empty() {
            if let Some(pid) = prev_id {
                if let Some(nexts) = self.next_by_left.get(&pid) {
                    for &(cnt, nid) in nexts.iter().take(k) {
                        let entry = &self.vocab[nid as usize];
                        if entry.word == "<s>" || entry.word == "</s>" {
                            continue;
                        }
                        let score = (cnt as f64).ln_1p() * 2.0
                            + (entry.formal_count as f64 + 1.0).ln() * 0.25;
                        out.push(PredictionItem {
                            candidate: entry.word.clone(),
                            latin: tr(&entry.word),
                            kind: PredictionKind::NextWord,
                            score: (score * 1000.0).round() / 1000.0,
                            formal_count: entry.formal_count,
                        });
                    }
                }
            }
            if let Some(ref pst) = prev_stem_opt {
                for item in self
                    .suggest_suffixes_for_stem(pst)
                    .into_iter()
                    .take(k / 2 + 1)
                {
                    out.push(item);
                }
            }
            out.sort_by(|a, b| {
                b.score
                    .partial_cmp(&a.score)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            out.truncate(k);
            return out;
        }

        // 情形 2：前缀包含 MVS/NNBSP（如 `ᠮᠣᠩᠭᠣᠯ `），按词干末音与阴阳属性生成格词缀补全
        if prefix.contains(MVS) || prefix.contains(NNBSP) {
            let sep_char = if prefix.contains(NNBSP) { NNBSP } else { MVS };
            let norm_pref = prefix.replace(NNBSP, "\u{180e}");
            if let Some((stem_raw, suf_pref)) = norm_pref.rsplit_once(MVS) {
                let fixed_stem = self.correct_text(stem_raw);
                let suf_folded = fold_ou(suf_pref);
                for mut item in self.suggest_suffixes_for_stem(&fixed_stem) {
                    let raw_suf = item.candidate.trim_start_matches(NNBSP);
                    if suf_pref.is_empty() || fold_ou(raw_suf).starts_with(&suf_folded) {
                        let full = format!("{fixed_stem}{sep_char}{raw_suf}");
                        item.latin = tr(&full);
                        item.candidate = full;
                        out.push(item);
                    }
                }
                out.truncate(k);
                return out;
            }
        }

        // 情形 3：词干前缀补全（通过折叠索引同时召回 o/u 与 ö/ü 同形前缀候选，并结合二元语境排序）
        let (plain_pref, _) = lookup_form(prefix);
        let folded_pref = fold_ou(&plain_pref);
        let start_idx = self
            .folded_prefix_index
            .partition_point(|(fk, _)| fk.as_str() < folded_pref.as_str());

        let mut candidates_map: HashMap<u32, f64> = HashMap::new();
        for (fk, vid) in &self.folded_prefix_index[start_idx..] {
            if !fk.starts_with(&folded_pref) {
                break;
            }
            let entry = &self.vocab[*vid as usize];
            let bi_bonus = match prev_id {
                Some(pid) => {
                    let bc = self.bigrams.get(&(pid, *vid)).copied().unwrap_or(0);
                    if bc > 0 {
                        (bc as f64).ln_1p() * 2.5
                    } else {
                        0.0
                    }
                }
                None => 0.0,
            };
            let exact_bonus = if entry.word.starts_with(&plain_pref) {
                0.5
            } else {
                0.0
            };
            let dict_bonus = if entry.in_dictionary { 0.8 } else { 0.0 };
            let len_penalty = (entry
                .word
                .chars()
                .count()
                .saturating_sub(plain_pref.chars().count()) as f64)
                * 0.08;
            let eff_freq = (entry.formal_count as f64) + 0.35 * (entry.ctx_count as f64);
            let score = (eff_freq + 1.0).ln() + bi_bonus + exact_bonus + dict_bonus - len_penalty;
            candidates_map.insert(*vid, score);
        }

        let mut scored: Vec<(u32, f64)> = candidates_map.into_iter().collect();
        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        for (vid, sc) in scored.into_iter().take(k) {
            let entry = &self.vocab[vid as usize];
            out.push(PredictionItem {
                candidate: entry.word.clone(),
                latin: tr(&entry.word),
                kind: PredictionKind::WordCompletion,
                score: (sc * 1000.0).round() / 1000.0,
                formal_count: entry.formal_count,
            });
        }

        // 当前缀本身已构成有效词干且候选数富余时，追加对应的和谐格附加成分形式
        if out.len() < k && plain_pref.chars().count() >= 2 {
            let fixed_pref = self.correct_text(prefix);
            for mut item in self.suggest_suffixes_for_stem(&fixed_pref) {
                if out.len() >= k {
                    break;
                }
                let suf_str = item.candidate.clone();
                let full = format!("{fixed_pref}{suf_str}");
                item.latin = tr(&full);
                item.candidate = full;
                out.push(item);
            }
        }

        out
    }

    fn suggest_suffixes_for_stem(&self, stem: &str) -> Vec<PredictionItem> {
        let cls = vowel_class(stem);
        let snd = final_kind(stem).unwrap_or(FinalSound::SonorantD);
        let ranked_cases = [
            (ParticleCase::Genitive, 9.5),
            (ParticleCase::Dative, 9.0),
            (ParticleCase::Accusative, 8.6),
            (ParticleCase::Instrumental, 8.2),
            (ParticleCase::Ablative, 7.9),
            (ParticleCase::Reflexive, 7.6),
            (ParticleCase::Comitative, 7.3),
            (ParticleCase::PluralUd, 7.0),
        ];
        let mut out = Vec::with_capacity(ranked_cases.len());
        for (case, base_score) in ranked_cases {
            let back = case.back_allomorph(snd);
            let surface = match cls {
                VowelClass::Back => back.to_string(),
                VowelClass::Front => to_front_str(back),
            };
            let cand = format!("{NNBSP}{surface}");
            out.push(PredictionItem {
                latin: tr(&cand),
                candidate: cand,
                kind: PredictionKind::AttachedSuffix,
                score: base_score,
                formal_count: 0,
            });
        }
        out
    }
}
