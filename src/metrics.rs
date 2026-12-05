//! MultiLexNorm-compatible benchmark scoring (`lexnorm`) and reference-aligned OCR misuse rate (`ocr-rate`).

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::File;
use std::io::{self, BufRead, BufReader};
use std::path::Path;

use serde::{Deserialize, Serialize};
use unicode_normalization::UnicodeNormalization;

use crate::shaping::{is_mongolian_letter, pair_kind};
use crate::table::{core, is_separator, round4, split_with_separators, O_CHAR, OE_CHAR, U_CHAR, UE_CHAR};

pub const KINDS_ORDER: &[&str] = &["ou", "oeue", "harmony", "td", "iy", "gq", "other"];

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GoldUnit {
    #[serde(default)]
    pub start: Option<usize>,
    #[serde(default)]
    pub end: Option<usize>,
    pub raw: String,
    pub norm: Option<String>,
    #[serde(default)]
    pub latin_raw: Option<String>,
    #[serde(default)]
    pub latin_norm: Option<String>,
    #[serde(default)]
    pub kind: Vec<String>,
    #[serde(default)]
    pub points: Vec<(usize, Vec<String>)>,
    #[serde(default)]
    pub decided_by: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct GoldSentence {
    pub id: String,
    #[serde(default)]
    pub split: String,
    #[serde(default)]
    pub slice: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub doc: String,
    pub text: String,
    pub units: Vec<GoldUnit>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct PrfMetrics {
    pub tp: u64,
    pub fp: u64,
    #[serde(rename = "fn")]
    pub fn_: u64,
    pub p: f64,
    pub r: f64,
    #[serde(rename = "f0.5")]
    pub f0_5: f64,
}

pub fn compute_prf(tp: u64, fp: u64, fn_: u64) -> PrfMetrics {
    let p = if tp + fp > 0 {
        (tp as f64) / ((tp + fp) as f64)
    } else {
        1.0
    };
    let r = if tp + fn_ > 0 {
        (tp as f64) / ((tp + fn_) as f64)
    } else {
        1.0
    };
    let beta2 = 0.25_f64;
    let f = if p + r > 0.0 {
        (1.0 + beta2) * p * r / (beta2 * p + r)
    } else {
        0.0
    };
    PrfMetrics {
        tp,
        fp,
        fn_,
        p: round4(p),
        r: round4(r),
        f0_5: round4(f),
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LexnormScore {
    pub sentences: usize,
    pub units: u64,
    pub unscored_units: u64,
    pub units_to_change: u64,
    pub err: Option<f64>,
    pub lexnorm: BTreeMap<String, u64>,
    pub unit_edits: PrfMetrics,
    pub letter_edits: PrfMetrics,
    pub letter_edits_by_kind: BTreeMap<String, PrfMetrics>,
    pub letters: u64,
    pub rate_per_100_letters: f64,
    pub ou_per_100_letters: f64,
    pub oeue_per_100_letters: f64,
    pub input_rate_per_100_letters: f64,
    pub decision_points: BTreeMap<String, u64>,
}

/// Split `text` into unit cores (`split_units` in `lexnorm.py`).
pub fn split_units(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    for (idx, part) in split_with_separators(text).into_iter().enumerate() {
        if idx % 2 == 0 && !part.is_empty() {
            let c = core(part);
            if !c.is_empty() {
                out.push(c.to_string());
            }
        }
    }
    out
}

pub fn read_gold_jsonl(path: &Path) -> io::Result<Vec<GoldSentence>> {
    let reader = BufReader::new(File::open(path)?);
    let mut rows = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let s: GoldSentence = serde_json::from_str(&line)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
        rows.push(s);
    }
    Ok(rows)
}

pub fn to_multilexnorm_tsv(sentences: &[GoldSentence]) -> String {
    let mut out = String::new();
    for s in sentences {
        for u in &s.units {
            let norm = u.norm.as_deref().unwrap_or(&u.raw);
            out.push_str(&u.raw);
            out.push('\t');
            out.push_str(norm);
            out.push('\n');
        }
        out.push('\n');
    }
    out
}

pub fn predictions_from_texts(
    gold: &[GoldSentence],
    texts: &HashMap<String, String>,
) -> (HashMap<String, Vec<String>>, usize) {
    let mut out = HashMap::with_capacity(gold.len());
    let mut mismatched = 0usize;
    for s in gold {
        if let Some(txt) = texts.get(&s.id) {
            let pred_units = split_units(txt);
            if pred_units.len() == s.units.len() {
                out.insert(s.id.clone(), pred_units);
            } else {
                mismatched += 1;
                out.insert(
                    s.id.clone(),
                    s.units.iter().map(|u| u.raw.clone()).collect(),
                );
            }
        } else {
            out.insert(
                s.id.clone(),
                s.units.iter().map(|u| u.raw.clone()).collect(),
            );
        }
    }
    (out, mismatched)
}

pub fn read_predictions(
    path: &Path,
    gold: &[GoldSentence],
) -> io::Result<(HashMap<String, Vec<String>>, usize)> {
    let ext = path.extension().and_then(|s| s.to_str()).unwrap_or("");
    if ext == "tsv" || ext == "txt" {
        let content = std::fs::read_to_string(path)?;
        let mut sents: Vec<Vec<(String, String)>> = Vec::new();
        let mut cur: Vec<(String, String)> = Vec::new();
        for line in content.lines() {
            if line.is_empty() {
                if !cur.is_empty() {
                    sents.push(std::mem::take(&mut cur));
                }
                continue;
            }
            let (raw, val) = line.split_once('\t').unwrap_or((line, ""));
            cur.push((raw.to_string(), val.to_string()));
        }
        if !cur.is_empty() {
            sents.push(cur);
        }
        if sents.len() != gold.len() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("TSV has {} sentences, gold has {}", sents.len(), gold.len()),
            ));
        }
        let mut out = HashMap::with_capacity(gold.len());
        for (g, rows) in gold.iter().zip(sents.into_iter()) {
            out.insert(g.id.clone(), rows.into_iter().map(|(_, v)| v).collect());
        }
        return Ok((out, 0));
    }

    let reader = BufReader::new(File::open(path)?);
    let mut raw_rows: Vec<serde_json::Value> = Vec::new();
    for line in reader.lines() {
        let line = line?;
        if !line.trim().is_empty() {
            raw_rows.push(
                serde_json::from_str(&line)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
            );
        }
    }
    if let Some(first) = raw_rows.first() {
        if first.get("pred").is_none() && first.get("units").is_none() {
            let mut texts = HashMap::with_capacity(raw_rows.len());
            for r in raw_rows {
                if let (Some(id), Some(txt)) = (
                    r.get("id").and_then(|v| v.as_str()),
                    r.get("text").and_then(|v| v.as_str()),
                ) {
                    texts.insert(id.to_string(), txt.to_string());
                }
            }
            return Ok(predictions_from_texts(gold, &texts));
        }
    }

    let mut out = HashMap::with_capacity(raw_rows.len());
    for r in raw_rows {
        let id = r
            .get("id")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_string();
        if let Some(arr) = r.get("pred").and_then(|v| v.as_array()) {
            let v: Vec<String> = arr
                .iter()
                .map(|x| x.as_str().unwrap_or("").to_string())
                .collect();
            out.insert(id, v);
        } else if let Some(arr) = r.get("units").and_then(|v| v.as_array()) {
            let v: Vec<String> = arr
                .iter()
                .map(|x| {
                    x.get("pred")
                        .and_then(|p| p.as_str())
                        .unwrap_or("")
                        .to_string()
                })
                .collect();
            out.insert(id, v);
        }
    }
    Ok((out, 0))
}

#[inline]
fn lookalike_pair_partner(ch: char) -> Option<char> {
    match ch {
        O_CHAR => Some(U_CHAR),
        U_CHAR => Some(O_CHAR),
        OE_CHAR => Some(UE_CHAR),
        UE_CHAR => Some(OE_CHAR),
        _ => None,
    }
}

/// Minimum edit-distance character alignment matching `rate.py::char_pairs`.
pub fn char_pairs(ref_str: &str, hyp_str: &str) -> Vec<(char, char)> {
    let r: Vec<char> = ref_str.chars().collect();
    let h: Vec<char> = hyp_str.chars().collect();
    let n = r.len();
    let m = h.len();
    let stride = m + 1;
    let mut dist = vec![0usize; (n + 1) * stride];
    for i in 0..=n {
        dist[i * stride] = i;
    }
    for j in 0..=m {
        dist[j] = j;
    }
    for i in 1..=n {
        for j in 1..=m {
            let cost = usize::from(r[i - 1] != h[j - 1]);
            let del = dist[(i - 1) * stride + j] + 1;
            let ins = dist[i * stride + (j - 1)] + 1;
            let sub = dist[(i - 1) * stride + (j - 1)] + cost;
            dist[i * stride + j] = del.min(ins).min(sub);
        }
    }
    let mut i = n;
    let mut j = m;
    let mut pairs = Vec::new();
    while i > 0 && j > 0 {
        let cur = dist[i * stride + j];
        let cost = usize::from(r[i - 1] != h[j - 1]);
        if cur == dist[(i - 1) * stride + (j - 1)] + cost {
            pairs.push((r[i - 1], h[j - 1]));
            i -= 1;
            j -= 1;
        } else if cur == dist[(i - 1) * stride + j] + 1 {
            i -= 1;
        } else {
            j -= 1;
        }
    }
    pairs
}

fn count_misuse(norm: &str, written: &str, ou: &mut u64, oeue: &mut u64) {
    let nc: Vec<char> = norm.chars().collect();
    let wc: Vec<char> = written.chars().collect();
    if nc.len() == wc.len() {
        for (&a, &b) in nc.iter().zip(wc.iter()) {
            if lookalike_pair_partner(a) == Some(b) {
                if a == O_CHAR || a == U_CHAR {
                    *ou += 1;
                } else {
                    *oeue += 1;
                }
            }
        }
    } else {
        for (a, b) in char_pairs(norm, written).into_iter().rev() {
            if lookalike_pair_partner(a) == Some(b) {
                if a == O_CHAR || a == U_CHAR {
                    *ou += 1;
                } else {
                    *oeue += 1;
                }
            }
        }
    }
}

pub fn score_lexnorm(
    gold: &[GoldSentence],
    predictions: &HashMap<String, Vec<String>>,
) -> LexnormScore {
    let mut units_scored = 0u64;
    let mut unscored = 0u64;
    let mut need_cnt = 0u64;
    let mut tp = 0u64;
    let mut fp = 0u64;
    let mut fn_ = 0u64;
    let mut edit_tp = 0u64;
    let mut edit_fp = 0u64;
    let mut edit_fn = 0u64;
    let mut letters = 0u64;
    let mut ou_mis = 0u64;
    let mut oeue_mis = 0u64;
    let mut in_ou_mis = 0u64;
    let mut in_oeue_mis = 0u64;
    let mut points_ou = 0u64;
    let mut points_oeue = 0u64;

    let mut l_tp: HashMap<&'static str, u64> = HashMap::new();
    let mut l_fp: HashMap<&'static str, u64> = HashMap::new();
    let mut l_fn: HashMap<&'static str, u64> = HashMap::new();

    for sentence in gold {
        let fallback: Vec<String>;
        let pred_slice: &[String] = match predictions.get(&sentence.id) {
            Some(v) if v.len() == sentence.units.len() => v.as_slice(),
            _ => {
                fallback = sentence.units.iter().map(|u| u.raw.clone()).collect();
                fallback.as_slice()
            }
        };

        for (unit, p) in sentence.units.iter().zip(pred_slice.iter()) {
            let Some(g) = unit.norm.as_deref() else {
                unscored += 1;
                continue;
            };
            let r = unit.raw.as_str();
            let need = r != g;
            let changed = p.as_str() != r;
            let correct = p.as_str() == g;

            units_scored += 1;
            if need {
                need_cnt += 1;
            }
            if need && correct {
                tp += 1;
                edit_tp += 1;
            }
            if need && !correct {
                fn_ += 1;
                edit_fn += 1;
            }
            if !need && changed {
                fp += 1;
            }
            if changed && !correct {
                edit_fp += 1;
            }

            letters += g.chars().filter(|&c| is_mongolian_letter(c)).count() as u64;

            let rc: Vec<char> = r.chars().collect();
            let gc: Vec<char> = g.chars().collect();
            let pc: Vec<char> = p.chars().collect();

            let gold_edits: HashSet<(usize, char)> = rc
                .iter()
                .zip(gc.iter())
                .enumerate()
                .filter_map(|(i, (&a, &b))| if a != b { Some((i, b)) } else { None })
                .collect();

            let (hyp_edits, unmatched): (HashSet<(usize, char)>, u64) = if rc.len() == pc.len() {
                (
                    rc.iter()
                        .zip(pc.iter())
                        .enumerate()
                        .filter_map(|(i, (&a, &b))| if a != b { Some((i, b)) } else { None })
                        .collect(),
                    0,
                )
            } else {
                (HashSet::new(), 1)
            };

            if unmatched > 0 {
                *l_fp.entry("other").or_insert(0) += unmatched;
            }
            for &(i, b) in gold_edits.intersection(&hyp_edits) {
                *l_tp.entry(pair_kind(rc[i], b)).or_insert(0) += 1;
            }
            for &(i, b) in hyp_edits.difference(&gold_edits) {
                *l_fp.entry(pair_kind(rc[i], b)).or_insert(0) += 1;
            }
            for &(i, b) in gold_edits.difference(&hyp_edits) {
                *l_fn.entry(pair_kind(rc[i], b)).or_insert(0) += 1;
            }

            count_misuse(g, p, &mut ou_mis, &mut oeue_mis);
            count_misuse(g, r, &mut in_ou_mis, &mut in_oeue_mis);

            for (_, kinds) in &unit.points {
                if kinds.iter().any(|k| k == "ou") {
                    points_ou += 1;
                }
                if kinds.iter().any(|k| k == "oeue") {
                    points_oeue += 1;
                }
            }
        }
    }

    let denom = letters.max(1) as f64;
    let err = if need_cnt > 0 {
        Some(round4(((tp as i64 - fp as i64) as f64) / (need_cnt as f64)))
    } else {
        None
    };

    let mut lex_map = BTreeMap::new();
    lex_map.insert("tp".to_string(), tp);
    lex_map.insert("fp".to_string(), fp);
    lex_map.insert("fn".to_string(), fn_);

    let mut by_kind = BTreeMap::new();
    for &k in KINDS_ORDER {
        let ktp = l_tp.get(k).copied().unwrap_or(0);
        let kfp = l_fp.get(k).copied().unwrap_or(0);
        let kfn = l_fn.get(k).copied().unwrap_or(0);
        if ktp > 0 || kfp > 0 || kfn > 0 {
            by_kind.insert(k.to_string(), compute_prf(ktp, kfp, kfn));
        }
    }

    let mut dp = BTreeMap::new();
    dp.insert("ou".to_string(), points_ou);
    dp.insert("oeue".to_string(), points_oeue);

    LexnormScore {
        sentences: gold.len(),
        units: units_scored,
        unscored_units: unscored,
        units_to_change: need_cnt,
        err,
        lexnorm: lex_map,
        unit_edits: compute_prf(edit_tp, edit_fp, edit_fn),
        letter_edits: compute_prf(
            l_tp.values().sum(),
            l_fp.values().sum(),
            l_fn.values().sum(),
        ),
        letter_edits_by_kind: by_kind,
        letters,
        rate_per_100_letters: round4(100.0 * ((ou_mis + oeue_mis) as f64) / denom),
        ou_per_100_letters: round4(100.0 * (ou_mis as f64) / denom),
        oeue_per_100_letters: round4(100.0 * (oeue_mis as f64) / denom),
        input_rate_per_100_letters: round4(100.0 * ((in_ou_mis + in_oeue_mis) as f64) / denom),
        decision_points: dp,
    }
}

pub fn score_lexnorm_by_slice(
    gold: &[GoldSentence],
    predictions: &HashMap<String, Vec<String>>,
) -> BTreeMap<String, LexnormScore> {
    let mut groups: BTreeMap<String, Vec<GoldSentence>> = BTreeMap::new();
    for s in gold {
        groups.entry(s.slice.clone()).or_default().push(s.clone());
    }
    let mut out = BTreeMap::new();
    out.insert("all".to_string(), score_lexnorm(gold, predictions));
    for (k, v) in groups {
        out.insert(k, score_lexnorm(&v, predictions));
    }
    out
}

// ── Reference-aligned OCR rate (matching `rate.py` SequenceMatcher) ──

#[derive(Clone, Debug, Default)]
pub struct OcrCounts {
    pub letters: u64,
    pub occ_ou: u64,
    pub occ_oeue: u64,
    pub mis_ou: u64,
    pub mis_oeue: u64,
    pub skipped_spans: u64,
    pub direction: BTreeMap<String, u64>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct OcrRateResult {
    pub letters: u64,
    pub ou_per_100_letters: f64,
    pub ou_per_occurrence: f64,
    pub ou_misused: u64,
    pub ou_occurrences: u64,
    pub oeue_per_100_letters: f64,
    pub oeue_per_occurrence: f64,
    pub oeue_misused: u64,
    pub oeue_occurrences: u64,
    pub rate_per_100_letters: f64,
    pub direction: BTreeMap<String, u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub skipped_spans: Option<u64>,
}

pub fn ocr_words(text: &str) -> Vec<String> {
    let nfc: String = text.nfc().collect();
    let mut cleaned = String::with_capacity(nfc.len());
    for ch in nfc.chars() {
        if matches!(
            ch,
            '\u{180b}' | '\u{180c}' | '\u{180d}' | '\u{180f}' | '\u{200c}' | '\u{200d}'
        ) {
            continue;
        }
        if is_separator(ch) {
            cleaned.push(' ');
        } else {
            cleaned.push(ch);
        }
    }
    cleaned
        .split_whitespace()
        .map(|s| s.to_string())
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum OpTag {
    Equal,
    Replace,
    Delete,
    Insert,
}

/// Ratcliff/Obershelp longest-contiguous-matching-subsequence opcodes (matching Python `difflib.SequenceMatcher(autojunk=False)`).
fn sequence_opcodes(a: &[String], b: &[String]) -> Vec<(OpTag, usize, usize, usize, usize)> {
    let mut b2j: HashMap<&str, Vec<usize>> = HashMap::new();
    for (j, item) in b.iter().enumerate() {
        b2j.entry(item.as_str()).or_default().push(j);
    }

    fn find_longest_match(
        a: &[String],
        alo: usize,
        ahi: usize,
        blo: usize,
        bhi: usize,
        b2j: &HashMap<&str, Vec<usize>>,
    ) -> (usize, usize, usize) {
        let mut best_i = alo;
        let mut best_j = blo;
        let mut best_size = 0usize;
        let mut j2len: HashMap<usize, usize> = HashMap::new();

        for i in alo..ahi {
            let mut new_j2len: HashMap<usize, usize> = HashMap::new();
            if let Some(indices) = b2j.get(a[i].as_str()) {
                for &j in indices {
                    if j < blo {
                        continue;
                    }
                    if j >= bhi {
                        break;
                    }
                    let k = j2len.get(&j.wrapping_sub(1)).copied().unwrap_or(0) + 1;
                    new_j2len.insert(j, k);
                    if k > best_size {
                        best_i = i + 1 - k;
                        best_j = j + 1 - k;
                        best_size = k;
                    }
                }
            }
            j2len = new_j2len;
        }
        (best_i, best_j, best_size)
    }

    let mut queue = vec![(0usize, a.len(), 0usize, b.len())];
    let mut matching_blocks = Vec::new();
    while let Some((alo, ahi, blo, bhi)) = queue.pop() {
        let (i, j, k) = find_longest_match(a, alo, ahi, blo, bhi, &b2j);
        if k > 0 {
            matching_blocks.push((i, j, k));
            if alo < i && blo < j {
                queue.push((alo, i, blo, j));
            }
            if i + k < ahi && j + k < bhi {
                queue.push((i + k, ahi, j + k, bhi));
            }
        }
    }
    matching_blocks.sort_unstable();

    let mut non_adjacent: Vec<(usize, usize, usize)> = Vec::new();
    let (mut i1, mut j1, mut k1) = (0usize, 0usize, 0usize);
    for (i2, j2, k2) in matching_blocks {
        if i1 + k1 == i2 && j1 + k1 == j2 {
            k1 += k2;
        } else {
            if k1 > 0 {
                non_adjacent.push((i1, j1, k1));
            }
            i1 = i2;
            j1 = j2;
            k1 = k2;
        }
    }
    if k1 > 0 {
        non_adjacent.push((i1, j1, k1));
    }
    non_adjacent.push((a.len(), b.len(), 0));

    let mut opcodes = Vec::new();
    let (mut i, mut j) = (0usize, 0usize);
    for (ai, bj, size) in non_adjacent {
        if i < ai && j < bj {
            opcodes.push((OpTag::Replace, i, ai, j, bj));
        } else if i < ai {
            opcodes.push((OpTag::Delete, i, ai, j, bj));
        } else if j < bj {
            opcodes.push((OpTag::Insert, i, ai, j, bj));
        }
        i = ai + size;
        j = bj + size;
        if size > 0 {
            opcodes.push((OpTag::Equal, ai, i, bj, j));
        }
    }
    opcodes
}

pub fn score_ocr_page(ref_text: &str, hyp_text: &str, counts: &mut OcrCounts) {
    let ref_w = ocr_words(ref_text);
    let hyp_w = ocr_words(hyp_text);
    for word in &ref_w {
        for ch in word.chars() {
            if is_mongolian_letter(ch) {
                counts.letters += 1;
            }
            if ch == O_CHAR || ch == U_CHAR {
                counts.occ_ou += 1;
            } else if ch == OE_CHAR || ch == UE_CHAR {
                counts.occ_oeue += 1;
            }
        }
    }

    for (op, i1, i2, j1, j2) in sequence_opcodes(&ref_w, &hyp_w) {
        if op != OpTag::Replace {
            continue;
        }
        let spans: Vec<(String, String)> = if i2 - i1 == j2 - j1 {
            ref_w[i1..i2]
                .iter()
                .cloned()
                .zip(hyp_w[j1..j2].iter().cloned())
                .collect()
        } else {
            vec![(ref_w[i1..i2].join(" "), hyp_w[j1..j2].join(" "))]
        };

        for (r, h) in spans {
            let r_len = r.chars().count();
            let h_len = h.chars().count();
            if r_len.max(h_len) > 400 {
                counts.skipped_spans += 1;
                continue;
            }
            for (a, b) in char_pairs(&r, &h) {
                if lookalike_pair_partner(a) == Some(b) {
                    if a == O_CHAR || a == U_CHAR {
                        counts.mis_ou += 1;
                    } else {
                        counts.mis_oeue += 1;
                    }
                    *counts.direction.entry(format!("{a}>{b}")).or_insert(0) += 1;
                }
            }
        }
    }
}

pub fn finalize_ocr_rates(counts: &OcrCounts) -> OcrRateResult {
    let denom = counts.letters.max(1) as f64;
    OcrRateResult {
        letters: counts.letters,
        ou_per_100_letters: round4(100.0 * (counts.mis_ou as f64) / denom),
        ou_per_occurrence: round4((counts.mis_ou as f64) / (counts.occ_ou.max(1) as f64)),
        ou_misused: counts.mis_ou,
        ou_occurrences: counts.occ_ou,
        oeue_per_100_letters: round4(100.0 * (counts.mis_oeue as f64) / denom),
        oeue_per_occurrence: round4((counts.mis_oeue as f64) / (counts.occ_oeue.max(1) as f64)),
        oeue_misused: counts.mis_oeue,
        oeue_occurrences: counts.occ_oeue,
        rate_per_100_letters: round4(
            100.0 * ((counts.mis_ou + counts.mis_oeue) as f64) / denom,
        ),
        direction: counts.direction.clone(),
        skipped_spans: if counts.skipped_spans > 0 {
            Some(counts.skipped_spans)
        } else {
            None
        },
    }
}
