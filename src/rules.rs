//! Phonological harmony laws, particle allomorphy (Poppe §§32–34, §§281–309),
//! productive morphological suffixes, and LightGBM phonotactic feature extraction.

use crate::shaping::{
    is_loan_letter, is_variation_selector, lookup_form, project_to_raw, to_back_vowel,
    to_front_vowel, MVS, NNBSP,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VowelClass {
    Back,
    Front,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinalSound {
    Vowel,
    N,
    SonorantD,
    ObstruentT,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SlotKind {
    OuInit = 0,
    OeueInit = 1,
    OuLater = 2,
    OeueLater = 3,
    TdInit = 4,
}

#[inline]
pub fn is_back_vowel(ch: char) -> bool {
    matches!(ch, 'ᠠ' | 'ᠣ' | 'ᠤ')
}

#[inline]
pub fn is_front_vowel(ch: char) -> bool {
    matches!(ch, 'ᠡ' | 'ᠥ' | 'ᠦ' | 'ᠧ')
}

#[inline]
pub fn is_vowel(ch: char) -> bool {
    matches!(ch, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ' | 'ᠧ')
}

#[inline]
pub fn is_native_vowel(ch: char) -> bool {
    matches!(ch, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ')
}

/// Poppe §32: suffix harmony is governed by the last non-neutral vowel of the stem.
pub fn definite_class(text: &str) -> Option<VowelClass> {
    for ch in text.chars().rev() {
        if is_back_vowel(ch) {
            return Some(VowelClass::Back);
        }
        if is_front_vowel(ch) {
            return Some(VowelClass::Front);
        }
    }
    None
}

pub fn vowel_class(stem: &str) -> VowelClass {
    definite_class(stem).unwrap_or(VowelClass::Front)
}

/// Sound class of the final Mongolian letter governing suffix `t/d` and genitive/accusative allomorphs.
pub fn final_kind(text: &str) -> Option<FinalSound> {
    for ch in text.chars().rev() {
        if ('\u{1820}'..='\u{18aa}').contains(&ch) {
            return match ch {
                'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ' | 'ᠧ' | 'ᠶ' | 'ᠸ' => {
                    Some(FinalSound::Vowel)
                }
                'ᠨ' => Some(FinalSound::N),
                'ᠩ' | 'ᠯ' | 'ᠮ' => Some(FinalSound::SonorantD),
                'ᠪ' | 'ᠭ' | 'ᠳ' | 'ᠷ' | 'ᠰ' | 'ᠲ' | 'ᢉ' => Some(FinalSound::ObstruentT),
                _ => None,
            };
        }
    }
    None
}

/// MVS-aware glide/vowel law (`i` vs `y`):
/// 1. After a vowel (`a, e, o, u, ö, ü, ē` or word-final `i`), `y` not followed by `[FVS/MVS]* + vowel` -> `i`.
/// 2. After any vowel (`a..ē`), `i` immediately followed by `MVS? + vowel` -> `y` (never across FVS like `nei²irag`).
/// 3. Word-final `y` after a consonant -> `i` (`eky -> eki`, `y¹y -> y¹i`).
pub fn standard_iy(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    if n < 2 {
        return text.to_string();
    }
    let mut out = chars.clone();

    // Pass 1: (?<=[ᠠᠡᠣ-ᠧ])ᠶ(?![᠋-᠏]*[ᠠ-ᠧ])
    for i in 1..n {
        if out[i] == 'ᠶ' {
            let prev = out[i - 1];
            if matches!(prev, 'ᠠ' | 'ᠡ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ' | 'ᠧ') {
                let mut k = i + 1;
                while k < n && ('\u{180b}'..='\u{180f}').contains(&out[k]) {
                    k += 1;
                }
                let before_vowel = k < n && ('\u{1820}'..='\u{1827}').contains(&out[k]);
                if !before_vowel {
                    out[i] = 'ᠢ';
                }
            }
        }
    }

    // Pass 2: (?<=[ᠠ-ᠧ])ᠢ(?=᠎?[ᠠ-ᠧ])
    for i in 1..n {
        if out[i] == 'ᠢ' && ('\u{1820}'..='\u{1827}').contains(&out[i - 1]) {
            let nxt_vowel = if i + 1 < n && ('\u{1820}'..='\u{1827}').contains(&out[i + 1]) {
                true
            } else {
                i + 2 < n && out[i + 1] == MVS && ('\u{1820}'..='\u{1827}').contains(&out[i + 2])
            };
            if nxt_vowel {
                out[i] = 'ᠶ';
            }
        }
    }

    // Pass 3: Post-consonantal word-final `ᠶ` -> `ᠢ`
    if out[n - 1] == 'ᠶ' {
        let mut k = n - 1;
        while k > 0 {
            k -= 1;
            if !is_variation_selector(out[k]) {
                if !is_vowel(out[k]) && out[k] != MVS {
                    out[n - 1] = 'ᠢ';
                }
                break;
            }
        }
    }

    out.into_iter().collect()
}

/// Split a token into `(leading_non_letters, core, trailing_non_letters)`, keeping a leading MVS/NNBSP
/// attached when the token begins with an explicit suffix separator.
pub fn split_token_punctuation(token: &str) -> (&str, &str, &str) {
    let mut first_byte: Option<usize> = None;
    let mut prev_sep_byte: Option<usize> = None;
    let mut last_end_byte: usize = 0;

    let mut prev_was_sep = false;
    let mut prev_idx = 0usize;
    for (byte_idx, ch) in token.char_indices() {
        let is_let = ('\u{1820}'..='\u{18aa}').contains(&ch) || is_variation_selector(ch);
        if is_let {
            if first_byte.is_none() {
                first_byte = Some(byte_idx);
                if prev_was_sep {
                    prev_sep_byte = Some(prev_idx);
                }
            }
            last_end_byte = byte_idx + ch.len_utf8();
        }
        prev_was_sep = ch == MVS || ch == NNBSP;
        prev_idx = byte_idx;
    }

    match first_byte {
        None => (token, "", ""),
        Some(fb) => {
            let start = prev_sep_byte.unwrap_or(fb);
            (&token[..start], &token[start..last_end_byte], &token[last_end_byte..])
        }
    }
}

/// Split MVS-normalized word into `(stem, suffixes)`; a separated single final `a/e` stays in `stem`.
pub fn split_word(word_mvs: &str) -> (String, Vec<String>) {
    let normalized = word_mvs.replace(NNBSP, "\u{180e}");
    let mut iter = normalized.split(MVS);
    let mut stem = iter.next().unwrap_or("").to_string();
    let mut rest: Vec<String> = iter.map(|s| s.to_string()).collect();
    if !rest.is_empty() && (rest[0] == "ᠠ" || rest[0] == "ᠡ") {
        stem.push(MVS);
        stem.push_str(&rest[0]);
        rest.remove(0);
    }
    (stem, rest)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParticleCase {
    Genitive,
    Accusative,
    Dative,
    DativeDur,
    Attributive,
    DativeReflexive,
    DativePossessive,
    Instrumental,
    Reflexive,
    Ablative,
    AblativeRefl,
    Comitative,
    ComitativeRefl,
    PluralUd,
    PluralNugud,
    PluralNar,
    Interrogative,
}

impl ParticleCase {
    pub const ALL: &'static [ParticleCase] = &[
        Self::Genitive,
        Self::Accusative,
        Self::Dative,
        Self::DativeDur,
        Self::Attributive,
        Self::DativeReflexive,
        Self::DativePossessive,
        Self::Instrumental,
        Self::Reflexive,
        Self::Ablative,
        Self::AblativeRefl,
        Self::Comitative,
        Self::ComitativeRefl,
        Self::PluralUd,
        Self::PluralNugud,
        Self::PluralNar,
        Self::Interrogative,
    ];

    pub fn back_allomorph(self, sound: FinalSound) -> &'static str {
        match self {
            Self::Genitive => match sound {
                FinalSound::Vowel => "ᠶᠢᠨ",
                FinalSound::N => "ᠤ",
                FinalSound::SonorantD | FinalSound::ObstruentT => "ᠤᠨ",
            },
            Self::Accusative => match sound {
                FinalSound::Vowel => "ᠶᠢ",
                _ => "ᠢ",
            },
            Self::Dative => match sound {
                FinalSound::ObstruentT => "ᠲᠤ",
                _ => "ᠳᠤ",
            },
            Self::DativeDur => match sound {
                FinalSound::ObstruentT => "ᠲᠤᠷ",
                _ => "ᠳᠤᠷ",
            },
            Self::Attributive => match sound {
                FinalSound::ObstruentT => "ᠲᠠᠬᠢ",
                _ => "ᠳᠠᠬᠢ",
            },
            Self::DativeReflexive => match sound {
                FinalSound::ObstruentT => "ᠲᠠᠭᠠᠨ",
                _ => "ᠳᠠᠭᠠᠨ",
            },
            Self::DativePossessive => match sound {
                FinalSound::ObstruentT => "ᠲᠤᠨᠢ",
                _ => "ᠳᠤᠨᠢ",
            },
            Self::Instrumental => match sound {
                FinalSound::Vowel => "ᠪᠠᠷ",
                _ => "ᠢᠶᠠᠷ",
            },
            Self::Reflexive => match sound {
                FinalSound::Vowel => "ᠪᠠᠨ",
                _ => "ᠢᠶᠠᠨ",
            },
            Self::Ablative => "ᠠᠴᠠ",
            Self::AblativeRefl => "ᠠᠴᠠᠭᠠᠨ",
            Self::Comitative => "ᠲᠠᠢ",
            Self::ComitativeRefl => "ᠲᠠᠢᠭᠠᠨ",
            Self::PluralUd => "ᠤᠳ",
            Self::PluralNugud => "ᠨᠤᠭᠤᠳ",
            Self::PluralNar => "ᠨᠠᠷ",
            Self::Interrogative => "ᠤᠤ",
        }
    }
}

pub fn to_front_str(s: &str) -> String {
    if s == "ᠯᠤᠭ᠎ᠠ" {
        return "ᠯᠦᠭᠡ".to_string();
    }
    s.chars().map(to_front_vowel).collect()
}

pub fn to_back_str(s: &str) -> String {
    s.chars().map(to_back_vowel).collect()
}

pub fn particle_case(suffix: &str) -> Option<ParticleCase> {
    let (plain_raw, _) = lookup_form(suffix);
    let plain = standard_iy(&plain_raw);
    let u_norm: String = plain
        .chars()
        .map(|c| match c {
            'ᠣ' => 'ᠤ',
            'ᠥ' => 'ᠦ',
            other => other,
        })
        .collect();
    let back_norm = to_back_str(&u_norm);

    match back_norm.as_str() {
        "ᠶᠢᠨ" | "ᠤ" | "ᠤᠨ" => Some(ParticleCase::Genitive),
        "ᠶᠢ" | "ᠢ" => Some(ParticleCase::Accusative),
        "ᠳᠤ" | "ᠲᠤ" => Some(ParticleCase::Dative),
        "ᠳᠤᠷ" | "ᠲᠤᠷ" => Some(ParticleCase::DativeDur),
        "ᠳᠠᠬᠢ" | "ᠲᠠᠬᠢ" => Some(ParticleCase::Attributive),
        "ᠳᠠᠭᠠᠨ" | "ᠲᠠᠭᠠᠨ" => Some(ParticleCase::DativeReflexive),
        "ᠳᠤᠨᠢ" | "ᠲᠤᠨᠢ" => Some(ParticleCase::DativePossessive),
        "ᠪᠠᠷ" | "ᠢᠶᠠᠷ" => Some(ParticleCase::Instrumental),
        "ᠪᠠᠨ" | "ᠢᠶᠠᠨ" => Some(ParticleCase::Reflexive),
        "ᠠᠴᠠ" => Some(ParticleCase::Ablative),
        "ᠠᠴᠠᠭᠠᠨ" => Some(ParticleCase::AblativeRefl),
        "ᠲᠠᠢ" => Some(ParticleCase::Comitative),
        "ᠲᠠᠢᠭᠠᠨ" => Some(ParticleCase::ComitativeRefl),
        "ᠤᠳ" => Some(ParticleCase::PluralUd),
        "ᠨᠤᠭᠤᠳ" => Some(ParticleCase::PluralNugud),
        "ᠨᠠᠷ" => Some(ParticleCase::PluralNar),
        "ᠤᠤ" => Some(ParticleCase::Interrogative),
        _ => None,
    }
}

pub fn particle_form_raw(
    suffix: &str,
    base: &str,
    stem_class: VowelClass,
    by_sound: bool,
    preserve_length: bool,
) -> String {
    let Some(case) = particle_case(suffix) else {
        return suffix.to_string();
    };
    let (plain_raw, _) = lookup_form(suffix);
    let plain = standard_iy(&plain_raw);
    let plain_u: String = plain
        .chars()
        .map(|c| match c {
            'ᠣ' => 'ᠤ',
            'ᠥ' => 'ᠦ',
            other => other,
        })
        .collect();
    let plain_u_len = plain_u.chars().count();

    let back: String = if by_sound {
        if let Some(kind) = final_kind(base) {
            let cand = case.back_allomorph(kind);
            if !preserve_length || cand.chars().count() == plain_u_len {
                cand.to_string()
            } else {
                to_back_str(&plain_u)
            }
        } else {
            to_back_str(&plain_u)
        }
    } else {
        to_back_str(&plain_u)
    };

    let target_plain = match stem_class {
        VowelClass::Back => back,
        VowelClass::Front => to_front_str(&back),
    };
    project_to_raw(suffix, &target_plain).unwrap_or(target_plain)
}

/// Productive attached inflectional and derivational suffixes `(back, front)` for root lookup.
pub const PRODUCTIVE_SUFFIXES: &[(&str, &str)] = &[
    ("ᠭᠰᠠᠨ", "ᠭᠰᠡᠨ"),
    ("ᠭᠠᠳ", "ᠭᠡᠳ"),
    ("ᠪᠠᠴᠤ", "ᠪᠡᠴᠦ"),
    ("ᠮᠠᠭᠴᠠ", "ᠮᠡᠭᠴᠡ"),
    ("ᠭᠠᠷᠠᠢ", "ᠭᠡᠷᠡᠢ"),
    ("ᠰᠤᠭᠠᠢ", "ᠰᠦᠭᠡᠢ"),
    ("ᠲᠤᠭᠠᠢ", "ᠲᠦᠭᠡᠢ"),
    ("ᠪᠤᠷᠢ", "ᠪᠦᠷᠢ"),
    ("ᠪᠤᠷ", "ᠪᠦᠷ"),
    ("ᠯᠭᠠ", "ᠯᠭᠡ"),
    ("ᠯᠲᠠ", "ᠯᠲᠡ"),
    ("ᠭᠤᠯ", "ᠭᠦᠯ"),
    ("ᠭᠳᠠ", "ᠭᠳᠡ"),
    ("ᠯᠴᠠ", "ᠯᠴᠡ"),
    ("ᠯᠳᠤ", "ᠯᠳᠦ"),
    ("ᠵᠠᠢ", "ᠵᠡᠢ"),
    ("ᠴᠠᠢ", "ᠴᠡᠢ"),
    ("ᠪᠠᠢ", "ᠪᠡᠢ"),
    ("ᠮᠤᠢ", "ᠮᠦᠢ"),
    ("ᠬᠤᠢ", "ᠬᠦᠢ"),
    ("ᠬᠤ", "ᠬᠦ"),
    ("ᠪᠠ", "ᠪᠡ"),
    ("ᠵᠤ", "ᠵᠦ"),
    ("ᠴᠤ", "ᠴᠦ"),
    ("ᠪᠠᠯ", "ᠪᠡᠯ"),
    ("ᠲᠠᠢ", "ᠲᠡᠢ"),
    ("ᠲᠤ", "ᠲᠦ"),
    ("ᠳᠠᠭ", "ᠳᠡᠭ"),
    ("ᠲᠠᠭ", "ᠲᠡᠭ"),
    ("ᠭᠴᠢ", "ᠭᠴᠢ"),
    ("ᠯᠠ", "ᠯᠡ"),
    ("ᠨᠠ", "ᠨᠡ"),
];

#[inline]
fn fold_all_char(ch: char) -> char {
    match ch {
        'ᠣ' | 'ᠥ' | 'ᠦ' => 'ᠤ',
        'ᠶ' => 'ᠢ',
        'ᠲ' => 'ᠳ',
        'ᠡ' => 'ᠠ',
        'ᠬ' | 'ᢈ' | 'ᢉ' => 'ᠭ',
        other => other,
    }
}

#[inline]
fn char_code(ch: Option<char>) -> u32 {
    match ch {
        None => 0,
        Some(c) if ('\u{1800}'..='\u{18aa}').contains(&c) => (c as u32) - 0x1800,
        Some(_) => 1,
    }
}

#[inline]
fn folded_char_code(ch: Option<char>) -> u32 {
    char_code(ch.map(fold_all_char))
}

#[inline]
fn consonant_class(ch: Option<char>) -> u32 {
    match ch {
        Some('ᠪ' | 'ᠫ' | 'ᠮ' | 'ᠹ' | 'ᠸ') => 1,
        Some('ᠲ' | 'ᠳ' | 'ᠨ' | 'ᠰ' | 'ᠯ' | 'ᠷ') => 2,
        Some('ᠴ' | 'ᠵ' | 'ᠱ' | 'ᠶ') => 3,
        Some('ᠬ' | 'ᠭ' | 'ᠩ' | 'ᠺ' | 'ᠻ') => 4,
        _ => 0,
    }
}

#[inline]
fn f32_round(v: f64) -> f64 {
    (v as f32) as f64
}

/// Extract the exact 28-dimensional phonotactic feature vector for the `lgbm_oov` ensemble.
pub fn extract_oov_slot_features(plain_chars: &[char], pos: usize, slot_kind: SlotKind) -> [f64; 28] {
    let n = plain_chars.len();
    let vowels: Vec<usize> = plain_chars
        .iter()
        .enumerate()
        .filter_map(|(i, &c)| if is_vowel(c) { Some(i) } else { None })
        .collect();
    let v_ord: i32 = vowels
        .iter()
        .position(|&idx| idx == pos)
        .map(|k| k as i32)
        .unwrap_or(-1);
    let first_v_folded = vowels.first().map(|&idx| match plain_chars[idx] {
        'ᠣ' => 'ᠤ',
        'ᠥ' => 'ᠦ',
        other => other,
    });

    let get_ch = |idx: isize| -> Option<char> {
        if idx >= 0 && (idx as usize) < n {
            Some(plain_chars[idx as usize])
        } else {
            None
        }
    };

    let p_isize = pos as isize;
    let ctx = [
        folded_char_code(get_ch(p_isize - 3)) as f64,
        folded_char_code(get_ch(p_isize - 2)) as f64,
        folded_char_code(get_ch(p_isize - 1)) as f64,
        folded_char_code(get_ch(p_isize + 1)) as f64,
        folded_char_code(get_ch(p_isize + 2)) as f64,
        folded_char_code(get_ch(p_isize + 3)) as f64,
    ];

    let consonants: Vec<char> = plain_chars
        .iter()
        .copied()
        .filter(|&c| !is_vowel(c) && c != MVS)
        .map(fold_all_char)
        .collect();
    let c0 = char_code(consonants.first().copied()) as f64;
    let c1 = char_code(consonants.get(1).copied()) as f64;
    let c2 = char_code(consonants.get(2).copied()) as f64;
    let c_last = char_code(consonants.last().copied()) as f64;

    let prev_ch = get_ch(p_isize - 1);
    let next_ch = get_ch(p_isize + 1);
    let next2_ch = get_ch(p_isize + 2);

    let is_causative_gul =
        if matches!(prev_ch, Some('ᠬ' | 'ᠭ')) && next_ch == Some('ᠯ') {
            1.0
        } else {
            0.0
        };
    let ends_with_qu = if n >= 2
        && plain_chars[n - 2] == 'ᠬ'
        && matches!(plain_chars[n - 1], 'ᠤ' | 'ᠦ' | 'ᠣ' | 'ᠥ')
    {
        1.0
    } else {
        0.0
    };
    let ends_with_n = if plain_chars.last() == Some(&'ᠨ') { 1.0 } else { 0.0 };
    let ends_with_l = if plain_chars.last() == Some(&'ᠯ') { 1.0 } else { 0.0 };
    let ends_with_r = if plain_chars.last() == Some(&'ᠷ') { 1.0 } else { 0.0 };

    let mut is_harmony_front = 0.0;
    for &ch in plain_chars.iter().rev() {
        if is_back_vowel(ch) {
            is_harmony_front = 0.0;
            break;
        }
        if is_front_vowel(ch) {
            is_harmony_front = 1.0;
            break;
        }
    }

    let bg_left = (((folded_char_code(get_ch(p_isize - 2)) * 131) + folded_char_code(prev_ch))
        & 1023) as f64;
    let bg_right =
        (((folded_char_code(next_ch) * 131) + folded_char_code(next2_ch)) & 1023) as f64;
    let bg_mid = (((folded_char_code(prev_ch) * 131) + folded_char_code(next_ch)) & 1023) as f64;

    let raw = [
        (slot_kind as i32) as f64,
        n as f64,
        pos as f64,
        (n - 1 - pos) as f64,
        vowels.len() as f64,
        v_ord as f64,
        char_code(first_v_folded) as f64,
        is_harmony_front,
        ctx[0],
        ctx[1],
        ctx[2],
        ctx[3],
        ctx[4],
        ctx[5],
        consonant_class(prev_ch) as f64,
        consonant_class(next_ch) as f64,
        c0,
        c1,
        c2,
        c_last,
        is_causative_gul,
        ends_with_qu,
        ends_with_n,
        ends_with_l,
        ends_with_r,
        bg_left,
        bg_right,
        bg_mid,
    ];
    raw.map(f32_round)
}

pub fn has_loan_letter(text: &str) -> bool {
    text.chars().any(is_loan_letter)
}
