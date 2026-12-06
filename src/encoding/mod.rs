//! 传统蒙古文编码检测、蒙科立（Menksoft）PUA 双向转换与 Unicode 清理（并入自 mn-encoding）。
//!
//! 支持的编码形态：
//! - 蒙科立 PUA 显现字形编码（`U+E234..=U+E34F`）；
//! - 标准蒙古文 Unicode（`U+1800..=U+18AF`，含 `FVS1..FVS4` 与 `MVS U+180E`）；
//! - MW 惯例 Unicode 文本流（`NNBSP` 附加成分间隔与零宽格式控制符）；
//! - 名义蒙古文 Unicode（基础字符序列，保留 `MVS`）。
//!
//! 本模块输出沿用蒙科立惯例，以 `MVS` 表示附加成分连接；
//! [`crate::robust`] 在其后按 GB/T 25914—2023 将附加成分前的分隔符恢复为 `NNBSP`。

mod fixed;
mod menksoft;
mod mongol;
mod unicode;

/// 文本编码形态。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Encoding {
    /// 标准蒙古文 Unicode（其他文字文本同样归入此类）。
    Unicode,
    /// 蒙科立 PUA 字形编码。
    Menksoft,
    /// Unicode 与蒙科立 PUA 混合。
    Mixed,
}

/// 检测文本属于标准蒙古文 Unicode、蒙科立 PUA 或二者混合。
pub fn detect_encoding(input: &str) -> Encoding {
    let has_menksoft = input.chars().any(|c| menksoft::is_menksoft(c as u32));
    let has_unicode = input.chars().any(|c| mongol::is_mongolian(c as u32));

    match (has_unicode, has_menksoft) {
        (true, true) => Encoding::Mixed,
        (false, true) => Encoding::Menksoft,
        _ => Encoding::Unicode,
    }
}

/// 自动识别编码并转换为蒙古文 Unicode。
///
/// 蒙科立 PUA 序列映射为蒙古文 Unicode；Unicode 输入清理零宽格式控制符并将附加成分
/// 分隔符统一为 `MVS`。蒙古文范围以外的字符原样保留。
pub fn normalize_to_unicode(input: &str) -> String {
    if input
        .chars()
        .any(|c| menksoft::is_menksoft_or_space(c as u32))
    {
        convert_menksoft_to_unicode(input)
    } else {
        normalize_unicode(input)
    }
}

/// 清理蒙古文 Unicode 中的零宽格式控制符并将附加成分分隔符统一为 `MVS`，保留 `FVS`。
pub fn normalize_unicode(input: &str) -> String {
    unicode::clean_mw_unicode(input)
}

/// 将 MW 惯例 Unicode 文本流转换为统一 Unicode。
///
/// 清理传输与格式控制符（`ZWSP`、`ZWNJ`、`ZWJ`、`BOM`、软连字符），
/// 将 `NNBSP U+202F` 附加成分间隔统一为 `MVS`，保留 `FVS`。
pub fn convert_mw_to_unicode(input: &str) -> String {
    unicode::clean_mw_unicode(input)
}

/// 归一化为名义蒙古文 Unicode（GB/T 25914—2023 基础字符）。
///
/// 将蒙科立 PUA 与显现变体 Unicode 序列映射为唯一的基础字符流，保留 `MVS` 附加成分边界。
pub fn normalize_to_nominal_unicode(input: &str) -> String {
    unicode::to_nominal_unicode(&normalize_to_unicode(input))
}

/// 将蒙科立 PUA 字形码转换为蒙古文 Unicode。
pub fn convert_menksoft_to_unicode(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }

    let mut output = Vec::new();
    let mut word = Vec::new();

    for codepoint in input.chars().map(|c| c as u32) {
        if menksoft::is_menksoft(codepoint) && !menksoft::is_space(codepoint) {
            word.push(codepoint);
            continue;
        }

        if !word.is_empty() {
            append_menksoft_word(&mut output, &word);
            word.clear();
        }

        if menksoft::is_space(codepoint) {
            word.push(codepoint);
        } else if !mongol::is_zero_width_noise(codepoint) {
            // Mirror `clean_mw_unicode`: drop transport/control zero-width
            // noise (U+200B/200C/200D/2060/FEFF) so mixed Menksoft+Unicode
            // input is cleaned the same way pure-Unicode input is. FVS is
            // preserved (it carries glyph-shaping meaning).
            output.push(normalize_non_menksoft_codepoint(codepoint));
        }
    }

    if !word.is_empty() {
        append_menksoft_word(&mut output, &word);
    }

    from_codepoints(&output)
}

/// 按位置、元音和谐与附加成分规则将蒙古文 Unicode 转换为蒙科立 PUA 字形码。
pub fn convert_unicode_to_menksoft(input: &str) -> String {
    unicode::to_menksoft(input)
}

fn append_menksoft_word(output: &mut Vec<u32>, word: &[u32]) {
    if let Some(mapped) = fixed::lookup_menksoft_word(word) {
        output.extend_from_slice(mapped);
        return;
    }

    for (index, &cp) in word.iter().enumerate() {
        if menksoft::is_space(cp) {
            let next_is_letter = word
                .get(index + 1)
                .copied()
                .map(menksoft::is_letter)
                .unwrap_or(false);
            output.push(if cp == menksoft::NONBREAKING_SPACE && next_is_letter {
                mongol::MVS
            } else {
                mongol::SPACE
            });
            continue;
        }

        if append_menksoft_variant(output, word, index, cp) {
            continue;
        }

        let Some(mapped) = menksoft::to_unicode_nominal(cp) else {
            output.push(cp);
            continue;
        };

        output.extend_from_slice(mapped);
    }
}

fn append_menksoft_variant(output: &mut Vec<u32>, word: &[u32], index: usize, cp: u32) -> bool {
    let above = previous_codepoint(word, index);
    let below = word.get(index + 1).copied().unwrap_or(0);
    let word_len = word.iter().filter(|&&c| !menksoft::is_space(c)).count();

    match cp {
        // Contextual MVS + A/E presentation glyphs.
        0xE26A if menksoft::is_letter(above) => push_all(output, &[mongol::MVS, mongol::A]),
        0xE274 if menksoft::is_letter(above) => push_all(output, &[mongol::MVS, mongol::E]),

        // Straight medial YA is dropped in vowel + YI diphthongs; otherwise it
        // carries FVS1.
        0xE321 if menksoft::is_vowel(above) && menksoft::is_long_tooth_i(below) => true,
        0xE321 => push_all(output, &[mongol::YA, mongol::FVS1]),
        0xE27E | 0xE27F if menksoft::is_i(above) => true,
        0xE27E | 0xE27F if menksoft::is_a(above) && menksoft::is_m(below) => {
            push_all(output, &[mongol::I, mongol::FVS3])
        }

        // Common final or medial variation selectors from GB/T presentation
        // glyphs.
        0xE286 | 0xE288 => push_all(output, &[mongol::O, mongol::FVS1]),
        0xE285 if word_len == 2 => push_all(output, &[mongol::O, mongol::FVS2]),
        0xE28D if word_len == 2 => push_all(output, &[mongol::U, mongol::FVS2]),
        0xE296 if word_len == 2 => push_all(output, &[mongol::OE, mongol::FVS3]),
        0xE2A3 if word_len == 2 => push_all(output, &[mongol::UE, mongol::FVS3]),
        0xE2A8 => push_all(output, &[mongol::UE, mongol::FVS2]),

        // Dotted D/G/N variants that the nominal table intentionally flattens.
        0xE310 if matches!(below, 0xE2A8 | 0xE2A9) => push_all(output, &[mongol::DA, mongol::FVS1]),
        0xE312 => push_all(output, &[mongol::DA, mongol::FVS1]),
        0xE313 if menksoft::is_consonant(below) => push_all(output, &[mongol::DA, mongol::FVS1]),
        0xE30C | 0xE30D => push_all(output, &[mongol::TA, mongol::FVS1]),
        0xE2B8 | 0xE2BA | 0xE2C0 if menksoft::is_vowel(above) && menksoft::is_vowel(below) => {
            push_all(output, &[mongol::NA, mongol::FVS2])
        }
        0xE2B7 | 0xE2B9 | 0xE2BF if menksoft::is_consonant(below) => {
            push_all(output, &[mongol::NA, mongol::FVS1])
        }
        0xE2E7 => push_all(output, &[mongol::GA, mongol::FVS1]),
        0xE2E8 if index + 1 == word.len() && last_non_i_vowel_is_masculine(word, index) => {
            push_all(output, &[mongol::GA, mongol::FVS2])
        }
        0xE2EB | 0xE2ED | 0xE2EF | 0xE2F0
            if menksoft::word_contains_masculine_vowel(word)
                && !menksoft::is_feminine_vowel_or_i(below)
                && (menksoft::is_vowel(above) || menksoft::is_vowel(below)) =>
        {
            push_all(output, &[mongol::GA, mongol::FVS2])
        }
        0xE2A9 | 0xE2AA if output.len() > 2 => push_all(output, &[mongol::UE, mongol::FVS1]),

        _ => false,
    }
}

fn last_non_i_vowel_is_masculine(word: &[u32], index: usize) -> bool {
    word[..index]
        .iter()
        .rev()
        .copied()
        .find(|&cp| menksoft::is_vowel(cp) && !menksoft::is_i(cp))
        .map(menksoft::is_masculine_vowel)
        .unwrap_or(false)
}

fn previous_codepoint(word: &[u32], index: usize) -> u32 {
    if index == 0 {
        return 0;
    }

    word[..index]
        .iter()
        .rev()
        .copied()
        .find(|&cp| !menksoft::is_space(cp))
        .unwrap_or(0)
}

fn push_all(output: &mut Vec<u32>, codepoints: &[u32]) -> bool {
    output.extend_from_slice(codepoints);
    true
}

fn normalize_non_menksoft_codepoint(codepoint: u32) -> u32 {
    match codepoint {
        mongol::NNBS => mongol::MVS,
        cp => cp,
    }
}

fn from_codepoints(codepoints: &[u32]) -> String {
    codepoints
        .iter()
        .filter_map(|&cp| char::from_u32(cp))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_menksoft_text() {
        assert_eq!(detect_encoding("\u{E2C1}\u{E27F}"), Encoding::Menksoft);
        assert_eq!(detect_encoding("\u{182A}\u{1822}"), Encoding::Unicode);
    }

    #[test]
    fn normalizes_menksoft_word_to_unicode() {
        assert_eq!(
            normalize_to_unicode("\u{E2C1}\u{E27F}\u{E317}\u{E27E}\u{E2E8}"),
            "\u{182A}\u{1822}\u{1834}\u{1822}\u{182D}"
        );
    }

    #[test]
    fn normalizes_menksoft_suffix_space_to_mvs() {
        assert_eq!(
            normalize_to_unicode("\u{E2C1}\u{E275}\u{E263}\u{E282}"),
            "\u{182A}\u{1821}\u{180E}\u{1822}"
        );
    }

    #[test]
    fn normalizes_historical_nnbs_to_mvs() {
        assert_eq!(
            normalize_to_unicode("\u{182A}\u{202F}\u{1822}"),
            "\u{182A}\u{180E}\u{1822}"
        );
    }

    #[test]
    fn cleans_zero_width_noise_in_unicode_pipeline() {
        assert_eq!(
            convert_mw_to_unicode(
                "\u{FEFF}\u{182A}\u{200B}\u{1820}\u{200C}\u{182D}\u{200D}\u{1830}\u{2060}\u{1822}"
            ),
            "\u{182A}\u{1820}\u{182D}\u{1830}\u{1822}"
        );
    }

    #[test]
    fn cleans_zero_width_noise_in_menksoft_pipeline() {
        // Regression: the Menksoft/mixed conversion path must strip the same
        // transport zero-width noise (U+FEFF/200B/200C/200D/2060) that the
        // pure-Unicode path drops, instead of leaking it into the output.
        assert_eq!(
            normalize_to_unicode("\u{FEFF}\u{E2C1}\u{E27F}\u{E317}\u{E27E}\u{E2E8}\u{2060}"),
            "\u{182A}\u{1822}\u{1834}\u{1822}\u{182D}"
        );
    }

    #[test]
    fn normalizes_mw_variants_to_nominal_unicode() {
        assert_eq!(
            normalize_to_nominal_unicode("\u{182A}\u{1820}\u{182D}\u{180D}\u{1830}\u{1822}"),
            "\u{182A}\u{1820}\u{182D}\u{1830}\u{1822}"
        );
    }

    #[test]
    fn converts_unicode_word_to_menksoft() {
        assert_eq!(
            convert_unicode_to_menksoft("\u{182A}\u{1822}\u{1834}\u{1822}\u{182D}"),
            "\u{E2C1}\u{E27F}\u{E317}\u{E27E}\u{E2E8}"
        );
    }

    #[test]
    fn converts_mw_variant_word_to_menksoft() {
        assert_eq!(
            convert_unicode_to_menksoft("\u{182A}\u{1820}\u{182D}\u{180D}\u{1830}\u{1822}"),
            "\u{E2C1}\u{E26D}\u{E2EE}\u{E301}\u{E27B}"
        );
    }

    #[test]
    fn converts_nirugu_to_menksoft() {
        assert_eq!(convert_unicode_to_menksoft("\u{180A}"), "\u{E23E}");
        assert_eq!(
            convert_unicode_to_menksoft("\u{1820}\u{180A}\u{1820}"),
            "\u{E266}\u{E23E}\u{E268}"
        );
    }
}
