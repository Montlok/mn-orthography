//! 基于 UTN #57 / GB/T 25914-2023（`mongol-norm`）的书写单元字形等价判定与原位槽位投影。

use crate::norm::{Locale, Shaper, WrittenUnit};

pub const MVS: char = '\u{180e}';
pub const NNBSP: char = '\u{202f}';

#[inline]
pub fn is_variation_selector(ch: char) -> bool {
    matches!(
        ch,
        '\u{180b}' | '\u{180c}' | '\u{180d}' | '\u{180f}' | '\u{200c}' | '\u{200d}'
    )
}

#[inline]
pub fn is_loan_letter(ch: char) -> bool {
    matches!(
        ch,
        'ᠧ' | 'ᠸ' | 'ᠹ' | 'ᠺ' | 'ᠻ' | 'ᠼ' | 'ᠽ' | 'ᠾ' | 'ᠿ' | 'ᡀ' | 'ᡁ' | 'ᡂ'
    )
}

#[inline]
pub fn is_mongolian_letter(ch: char) -> bool {
    ('\u{1820}'..='\u{18aa}').contains(&ch)
        && !matches!(
            ch,
            '\u{180b}' | '\u{180c}' | '\u{180d}' | '\u{180e}' | '\u{180f}'
        )
}

#[inline]
pub fn to_front_vowel(ch: char) -> char {
    match ch {
        'ᠠ' => 'ᠡ',
        'ᠣ' => 'ᠥ',
        'ᠤ' => 'ᠦ',
        other => other,
    }
}

#[inline]
pub fn to_back_vowel(ch: char) -> char {
    match ch {
        'ᠡ' => 'ᠠ',
        'ᠥ' => 'ᠣ',
        'ᠦ' => 'ᠤ',
        other => other,
    }
}

#[inline]
pub fn fold_ou(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            'ᠣ' => 'ᠤ',
            'ᠥ' => 'ᠦ',
            'ᢈ' => 'ᠬ',
            'ᢉ' => 'ᠭ',
            other => other,
        })
        .collect()
}

/// 检测词干在一般音节环境中是否包含文献前舌喉音字母（`ᢈ` `U+1888` / `ᢉ` `U+1889`），据此判定本土词干的阴性元音和谐锁定状态。
pub fn has_non_palatal_front_velar(raw_stem: &str) -> bool {
    if !raw_stem.contains('ᢈ') && !raw_stem.contains('ᢉ') {
        return false;
    }
    if raw_stem.chars().any(is_loan_letter) {
        return false;
    }
    let clean: Vec<char> = raw_stem
        .chars()
        .filter(|&c| !is_variation_selector(c))
        .collect();
    for (i, &ch) in clean.iter().enumerate() {
        if ch == 'ᢈ' || ch == 'ᢉ' {
            let nxt = clean.get(i + 1).copied().unwrap_or('\0');
            if nxt != 'ᠢ' {
                return true;
            }
        }
    }
    false
}

/// 生成用于词表检索的名义字母序列（折叠自由变体选择符并将 `ᢈ -> ᠬ`、`ᢉ -> ᠭ`），同时返回各名义字母在原串中的字符下标。
pub fn lookup_form(word: &str) -> (String, Vec<usize>) {
    let mut plain = String::with_capacity(word.len());
    let mut indices = Vec::with_capacity(word.chars().count());
    for (i, ch) in word.chars().enumerate() {
        if is_variation_selector(ch) {
            continue;
        }
        let mapped = match ch {
            'ᢈ' => 'ᠬ',
            'ᢉ' => 'ᠭ',
            other => other,
        };
        plain.push(mapped);
        indices.push(i);
    }
    (plain, indices)
}

/// 将名义字母序列上的替换逐位投影回原词对应字符下标，完整保留原有的自由变体选择符槽位与前舌喉音 `ᢈ`/`ᢉ` 编码。
pub fn project_to_raw(raw: &str, target_plain: &str) -> Option<String> {
    let (plain, idx) = lookup_form(raw);
    let plain_chars: Vec<char> = plain.chars().collect();
    let target_chars: Vec<char> = target_plain.chars().collect();
    if plain_chars.len() != target_chars.len() {
        return None;
    }
    let mut out: Vec<char> = raw.chars().collect();
    for (j, &new_ch) in target_chars.iter().enumerate() {
        if new_ch != plain_chars[j] {
            let orig_ch = out[idx[j]];
            if (orig_ch == 'ᢈ' || orig_ch == 'ᢉ') && (new_ch == 'ᠬ' || new_ch == 'ᠭ') {
                continue;
            }
            out[idx[j]] = new_ch;
        }
    }
    Some(out.into_iter().collect())
}

/// 将文献前舌喉音 `ᢈ`/`ᢉ` 及其相邻元音归一化为对应的阴性喉音弓形序列，以供 UTN #57 字形引擎计算书写单元。
pub fn natlib_fold_for_shaper(word: &str) -> String {
    if !word.contains('ᢈ') && !word.contains('ᢉ') {
        return word.to_string();
    }
    let front_lock = has_non_palatal_front_velar(word);
    let mut chars: Vec<char> = word.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        if ch == 'ᢈ' || ch == 'ᢉ' {
            chars[i] = if ch == 'ᢈ' { 'ᠬ' } else { 'ᠭ' };
            let mut j = i + 1;
            while j < chars.len() && is_variation_selector(chars[j]) {
                j += 1;
            }
            if j < chars.len() && matches!(chars[j], 'ᠠ' | 'ᠣ' | 'ᠤ') {
                chars[j] = to_front_vowel(chars[j]);
            }
            if front_lock && i > 0 {
                let mut p = i;
                while p > 0 {
                    p -= 1;
                    if !is_variation_selector(chars[p]) {
                        if matches!(chars[p], 'ᠠ' | 'ᠣ' | 'ᠤ') {
                            chars[p] = to_front_vowel(chars[p]);
                        }
                        break;
                    }
                }
            }
        }
    }
    chars.into_iter().collect()
}

/// 将内部以 `MVS` 连接的词串转换为 UTN #57 标准整词呈现形式（词干分写尾元音 `a/e` 前使用 `MVS`，附加成分前使用 `NNBSP`）。
pub fn presentation_for_shaper(word: &str) -> String {
    let folded = natlib_fold_for_shaper(word).replace(NNBSP, "\u{180e}");
    let parts: Vec<&str> = folded.split(MVS).collect();
    if parts.len() == 1 {
        return folded;
    }
    let mut stem = parts[0].to_string();
    let mut start_idx = 1;
    if parts.len() > 1 && (parts[1] == "ᠠ" || parts[1] == "ᠡ") {
        stem.push(MVS);
        stem.push_str(parts[1]);
        start_idx = 2;
    }
    for suf in &parts[start_idx..] {
        if !suf.is_empty() {
            stem.push(NNBSP);
            stem.push_str(suf);
        }
    }
    stem
}

/// UTN #57 规范书写单元序列对应的视觉等价键。
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ShapeKey {
    Units(Vec<WrittenUnit>),
    Raw(String),
}

pub fn shape_key(shaper: &Shaper, word: &str) -> ShapeKey {
    let pres = presentation_for_shaper(word);
    if let Ok(units) = shaper.shape(&pres) {
        return ShapeKey::Units(units);
    }
    let cleaned: String = pres
        .chars()
        .filter(|&ch| {
            ('\u{180b}'..='\u{180e}').contains(&ch)
                || ('\u{1820}'..='\u{18aa}').contains(&ch)
                || ch == NNBSP
        })
        .collect();
    if let Ok(units) = shaper.shape(&cleaned) {
        ShapeKey::Units(units)
    } else {
        ShapeKey::Raw(pres)
    }
}

#[inline]
pub fn is_allowed_true_pair(a: char, b: char, allow_consonants: bool) -> bool {
    if a == b {
        return true;
    }
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    match (x, y) {
        ('ᠣ', 'ᠤ')
        | ('ᠥ', 'ᠦ')
        | ('ᠠ', 'ᠡ')
        | ('ᠣ', 'ᠥ')
        | ('ᠣ', 'ᠦ')
        | ('ᠤ', 'ᠥ')
        | ('ᠤ', 'ᠦ')
        | ('ᠢ', 'ᠶ') => true,
        ('ᠲ', 'ᠳ') | ('ᠬ', 'ᠭ') => allow_consonants,
        _ => false,
    }
}

/// 校验两个等长蒙古文串是否同时满足字体同形字母对约束与 UTN #57 书写单元序列一致性。
pub fn same_shape_true(shaper: &Shaper, a: &str, b: &str, allow_consonants: bool) -> bool {
    if a.chars().count() != b.chars().count() {
        return false;
    }
    let (pa, _) = lookup_form(a);
    let (pb, _) = lookup_form(b);
    let ca: Vec<char> = pa.chars().collect();
    let cb: Vec<char> = pb.chars().collect();
    if ca.len() != cb.len() {
        return false;
    }
    for (&x, &y) in ca.iter().zip(cb.iter()) {
        if !is_allowed_true_pair(x, y, allow_consonants) {
            return false;
        }
    }
    shape_key(shaper, a) == shape_key(shaper, b)
}

/// 判定单字符替换所属的标准同形异码类别（`ou`, `oeue`, `harmony`, `td`, `iy`, `gq`, `other`）。
pub fn pair_kind(a: char, b: char) -> &'static str {
    let (x, y) = if a <= b { (a, b) } else { (b, a) };
    match (x, y) {
        ('ᠣ', 'ᠤ') => "ou",
        ('ᠥ', 'ᠦ') => "oeue",
        ('ᠠ', 'ᠡ') | ('ᠣ', 'ᠥ') | ('ᠣ', 'ᠦ') | ('ᠤ', 'ᠥ') | ('ᠤ', 'ᠦ') => {
            "harmony"
        }
        ('ᠲ', 'ᠳ') => "td",
        ('ᠢ', 'ᠶ') => "iy",
        ('ᠬ', 'ᠭ') => "gq",
        _ => "other",
    }
}

/// 返回两个等长字符串全部差异位所属的有序去重同形类别列表。
pub fn edit_kinds(raw: &str, norm: &str) -> Vec<&'static str> {
    let mut kinds: Vec<&'static str> = raw
        .chars()
        .zip(norm.chars())
        .filter(|(a, b)| a != b)
        .map(|(a, b)| pair_kind(a, b))
        .collect();
    kinds.sort_unstable();
    kinds.dedup();
    kinds
}

pub fn default_shaper() -> Shaper {
    Shaper::new(Locale::Mng)
}
