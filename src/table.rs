//! Look-alike equivalence class table builder, standardizer, and reference-free misuse rate.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Write};
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::shaping::{is_mongolian_letter, MVS, NNBSP};

pub const O_CHAR: char = '\u{1823}';
pub const U_CHAR: char = '\u{1824}';
pub const OE_CHAR: char = '\u{1825}';
pub const UE_CHAR: char = '\u{1826}';

#[inline]
pub fn is_separator(ch: char) -> bool {
    ch.is_whitespace() || ch == MVS || ch == NNBSP || ch == '\u{00a0}'
}

#[inline]
pub fn is_ou_group(ch: char) -> bool {
    matches!(ch, O_CHAR | U_CHAR | OE_CHAR | UE_CHAR)
}

#[inline]
pub fn fold_u_to_o(word: &str) -> String {
    word.chars()
        .map(|c| match c {
            U_CHAR => O_CHAR,
            UE_CHAR => OE_CHAR,
            other => other,
        })
        .collect()
}

/// Strip leading and trailing characters outside `U+1820..=U+18AA`.
pub fn core(token: &str) -> &str {
    let mut start: Option<usize> = None;
    let mut end: usize = 0;
    for (idx, ch) in token.char_indices() {
        if ('\u{1820}'..='\u{18aa}').contains(&ch) {
            if start.is_none() {
                start = Some(idx);
            }
            end = idx + ch.len_utf8();
        }
    }
    match start {
        Some(s) => &token[s..end],
        None => "",
    }
}

/// Split `text` into alternating `[unit_0, sep_0, unit_1, sep_1, ..., unit_n]` slices
/// (matching Python `re.split(r"([\s\u180e\u202f\u00a0]+)", text)`).
pub fn split_with_separators(text: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut last_idx = 0usize;
    let mut in_sep: Option<bool> = None;

    for (idx, ch) in text.char_indices() {
        let sep = is_separator(ch);
        match in_sep {
            None => {
                if sep {
                    // Leading separator: emit empty unit first
                    parts.push(&text[0..0]);
                    last_idx = idx;
                }
                in_sep = Some(sep);
            }
            Some(prev_sep) if prev_sep != sep => {
                parts.push(&text[last_idx..idx]);
                last_idx = idx;
                in_sep = Some(sep);
            }
            _ => {}
        }
    }

    match in_sep {
        None => parts.push(""),
        Some(true) => {
            parts.push(&text[last_idx..]);
            parts.push(&text[text.len()..text.len()]);
        }
        Some(false) => {
            parts.push(&text[last_idx..]);
        }
    }
    parts
}

/// Non-empty unit pieces between separators.
pub fn units(text: &str) -> Vec<&str> {
    split_with_separators(text)
        .into_iter()
        .step_by(2)
        .filter(|s| !s.is_empty())
        .collect()
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StandardTableFile {
    pub min_count: u64,
    pub share: f64,
    pub standard: BTreeMap<String, String>,
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct BuildStats {
    pub classes: usize,
    pub classes_with_several_spellings: usize,
    pub decidable_classes: usize,
    pub word_tokens: u64,
    pub word_tokens_in_decidable_classes: f64,
}

pub fn round4(val: f64) -> f64 {
    (val * 10000.0).round() / 10000.0
}

pub fn build_classes_from_files<P: AsRef<Path>>(
    paths: &[P],
    min_count: u64,
    share: f64,
) -> io::Result<(BTreeMap<String, String>, HashMap<String, HashMap<String, u64>>, BuildStats)> {
    let mut counts: HashMap<String, u64> = HashMap::new();
    for p in paths {
        let reader = BufReader::new(File::open(p)?);
        for line in reader.lines() {
            let line = line?;
            if line.trim().is_empty() {
                continue;
            }
            let val: serde_json::Value = serde_json::from_str(&line)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            if let Some(text) = val.get("text").and_then(|v| v.as_str()) {
                for tok in units(text) {
                    let w = core(tok);
                    if !w.is_empty() && w.chars().any(is_ou_group) {
                        *counts.entry(w.to_string()).or_insert(0) += 1;
                    }
                }
            }
        }
    }

    let mut classes: HashMap<String, HashMap<String, u64>> = HashMap::new();
    for (word, n) in counts {
        classes
            .entry(fold_u_to_o(&word))
            .or_default()
            .insert(word, n);
    }

    let mut standard = BTreeMap::new();
    let mut multi = 0usize;
    let mut total_tokens = 0u64;
    let mut decided_tokens = 0u64;

    for (key, spellings) in &classes {
        if spellings.len() > 1 {
            multi += 1;
        }
        let tot: u64 = spellings.values().sum();
        total_tokens += tot;
        if let Some((top_w, &top_n)) = spellings
            .iter()
            .max_by(|(wa, na), (wb, nb)| na.cmp(nb).then_with(|| wb.cmp(wa)))
        {
            if tot >= min_count && (top_n as f64) / (tot as f64) >= share {
                standard.insert(key.clone(), top_w.clone());
                decided_tokens += tot;
            }
        }
    }

    let stats = BuildStats {
        classes: classes.len(),
        classes_with_several_spellings: multi,
        decidable_classes: standard.len(),
        word_tokens: total_tokens,
        word_tokens_in_decidable_classes: round4(
            (decided_tokens as f64) / (total_tokens.max(1) as f64),
        ),
    };
    Ok((standard, classes, stats))
}

#[derive(Clone, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub struct StandardizeCounts {
    pub docs: u64,
    pub words_changed: u64,
    pub letters_changed: u64,
}

/// Rewrite decidable units in `text` according to `standard`, preserving all separators and edge bytes.
pub fn standardize_text(
    text: &str,
    standard: &BTreeMap<String, String>,
    counts: &mut StandardizeCounts,
) -> String {
    let parts = split_with_separators(text);
    let mut out = String::with_capacity(text.len());
    for (idx, part) in parts.into_iter().enumerate() {
        if idx % 2 == 0 {
            let word = core(part);
            if !word.is_empty() && word.chars().any(is_ou_group) {
                let folded = fold_u_to_o(word);
                if let Some(target) = standard.get(&folded) {
                    if target != word {
                        if let Some(pos) = part.find(word) {
                            out.push_str(&part[..pos]);
                            out.push_str(target);
                            out.push_str(&part[pos + word.len()..]);
                            counts.words_changed += 1;
                            counts.letters_changed += word
                                .chars()
                                .zip(target.chars())
                                .filter(|(a, b)| a != b)
                                .count() as u64;
                            continue;
                        }
                    }
                }
            }
        }
        out.push_str(part);
    }
    out
}

pub fn standardize_files(
    standard_path: &Path,
    sources: &[String],
    out_dir: &Path,
) -> io::Result<BTreeMap<String, StandardizeCounts>> {
    let raw_tbl = fs::read_to_string(standard_path)?;
    let parsed: StandardTableFile = serde_json::from_str(&raw_tbl)
        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
    fs::create_dir_all(out_dir)?;

    let mut report = BTreeMap::new();
    let mut sums = Vec::new();

    for src_str in sources {
        let src = Path::new(src_str);
        let fname = src
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, "invalid file name"))?
            .to_string();
        let part_path = out_dir.join(format!("{fname}.part"));
        let final_path = out_dir.join(&fname);

        let mut counts = StandardizeCounts::default();
        let mut hasher = Sha256::new();
        {
            let reader = BufReader::new(File::open(src)?);
            let mut writer = BufWriter::new(File::create(&part_path)?);
            for line in reader.lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let mut row: serde_json::Value = serde_json::from_str(&line)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                if let Some(text) = row.get("text").and_then(|v| v.as_str()).map(str::to_string) {
                    let fixed = standardize_text(&text, &parsed.standard, &mut counts);
                    row["text"] = serde_json::Value::String(fixed);
                }
                let mut data = serde_json::to_string(&row)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                data.push('\n');
                writer.write_all(data.as_bytes())?;
                hasher.update(data.as_bytes());
                counts.docs += 1;
            }
            writer.flush()?;
        }
        fs::rename(&part_path, &final_path)?;
        let hex = format!("{:x}", hasher.finalize());
        sums.push(format!("{hex}  {fname}"));
        println!(
            "{fname} {}",
            serde_json::to_string(&counts).unwrap_or_default()
        );
        report.insert(fname, counts);
    }

    fs::write(out_dir.join("SHA256SUMS"), format!("{}\n", sums.join("\n")))?;
    let report_json = serde_json::json!({
        "source": sources,
        "standard": standard_path.to_string_lossy(),
        "files": report,
    });
    fs::write(
        out_dir.join("report.json"),
        serde_json::to_string_pretty(&report_json).unwrap_or_default(),
    )?;
    Ok(report)
}

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq)]
pub struct StdRateResult {
    pub letters: u64,
    pub rate_per_100_letters: f64,
    pub ou_per_100_letters: f64,
    pub oeue_per_100_letters: f64,
    pub misused: u64,
    pub decided_share: f64,
    pub direction: BTreeMap<String, u64>,
}

pub fn score_std_rate<S: AsRef<str>>(
    texts: &[S],
    standard: &BTreeMap<String, String>,
) -> StdRateResult {
    let mut letters = 0u64;
    let mut mis_ou = 0u64;
    let mut mis_oeue = 0u64;
    let mut decided = 0u64;
    let mut undecided = 0u64;
    let mut direction: BTreeMap<String, u64> = BTreeMap::new();

    for t in texts {
        for tok in units(t.as_ref()) {
            letters += tok.chars().filter(|&c| is_mongolian_letter(c)).count() as u64;
            let word = core(tok);
            if !word.chars().any(is_ou_group) {
                continue;
            }
            let occ = word.chars().filter(|&c| is_ou_group(c)).count() as u64;
            let folded = fold_u_to_o(word);
            let Some(target) = standard.get(&folded) else {
                undecided += occ;
                continue;
            };
            decided += occ;
            for (got, want) in word.chars().zip(target.chars()) {
                if got != want {
                    if want == O_CHAR || want == U_CHAR {
                        mis_ou += 1;
                    } else if want == OE_CHAR || want == UE_CHAR {
                        mis_oeue += 1;
                    }
                    *direction.entry(format!("{want}>{got}")).or_insert(0) += 1;
                }
            }
        }
    }

    let denom = letters.max(1) as f64;
    let tot_occ = (decided + undecided).max(1) as f64;
    StdRateResult {
        letters,
        rate_per_100_letters: round4(100.0 * ((mis_ou + mis_oeue) as f64) / denom),
        ou_per_100_letters: round4(100.0 * (mis_ou as f64) / denom),
        oeue_per_100_letters: round4(100.0 * (mis_oeue as f64) / denom),
        misused: mis_ou + mis_oeue,
        decided_share: round4((decided as f64) / tot_occ),
        direction,
    }
}
