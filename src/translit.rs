//! Bijective Latin transliteration for Traditional Mongolian code points.

/// Transliterate Traditional Mongolian code points (`U+1820..=U+1842`), MVS (`-`), NNBSP (`_`),
/// and FVS1..4 (`¹²³⁴`) into distinguishable Latin symbols; ASCII characters are preserved and
/// other non-ASCII characters map to `·`.
pub fn tr(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        match ch {
            '\u{1820}' => out.push('a'),
            '\u{1821}' => out.push('e'),
            '\u{1822}' => out.push('i'),
            '\u{1823}' => out.push('o'),
            '\u{1824}' => out.push('u'),
            '\u{1825}' => out.push('ö'),
            '\u{1826}' => out.push('ü'),
            '\u{1827}' => out.push('ē'),
            '\u{1828}' => out.push('n'),
            '\u{1829}' => out.push('ŋ'),
            '\u{182a}' => out.push('b'),
            '\u{182b}' => out.push('p'),
            '\u{182c}' => out.push('q'),
            '\u{182d}' => out.push('g'),
            '\u{182e}' => out.push('m'),
            '\u{182f}' => out.push('l'),
            '\u{1830}' => out.push('s'),
            '\u{1831}' => out.push('š'),
            '\u{1832}' => out.push('t'),
            '\u{1833}' => out.push('d'),
            '\u{1834}' => out.push('č'),
            '\u{1835}' => out.push('j'),
            '\u{1836}' => out.push('y'),
            '\u{1837}' => out.push('r'),
            '\u{1838}' => out.push('w'),
            '\u{1839}' => out.push('f'),
            '\u{183a}' => out.push('k'),
            '\u{183b}' => out.push('K'),
            '\u{183c}' => out.push('c'),
            '\u{183d}' => out.push('z'),
            '\u{183e}' => out.push('h'),
            '\u{183f}' => out.push('Z'),
            '\u{1840}' => out.push('L'),
            '\u{1841}' => out.push('Ž'),
            '\u{1842}' => out.push('Č'),
            '\u{180e}' => out.push('-'),
            '\u{202f}' => out.push('_'),
            '\u{180b}' => out.push('¹'),
            '\u{180c}' => out.push('²'),
            '\u{180d}' => out.push('³'),
            '\u{180f}' => out.push('⁴'),
            c if c.is_ascii() => out.push(c),
            _ => out.push('·'),
        }
    }
    out
}

/// Inverse helper converting Latin transliteration symbols back to Traditional Mongolian code points.
pub fn from_latin(latin: &str) -> String {
    let mut out = String::with_capacity(latin.len() * 3);
    for ch in latin.chars() {
        let mapped = match ch {
            'a' => '\u{1820}',
            'e' => '\u{1821}',
            'i' => '\u{1822}',
            'o' => '\u{1823}',
            'u' => '\u{1824}',
            'ö' => '\u{1825}',
            'ü' => '\u{1826}',
            'ē' => '\u{1827}',
            'n' => '\u{1828}',
            'ŋ' => '\u{1829}',
            'b' => '\u{182a}',
            'p' => '\u{182b}',
            'q' => '\u{182c}',
            'g' => '\u{182d}',
            'm' => '\u{182e}',
            'l' => '\u{182f}',
            's' => '\u{1830}',
            'š' => '\u{1831}',
            't' => '\u{1832}',
            'd' => '\u{1833}',
            'č' => '\u{1834}',
            'j' => '\u{1835}',
            'y' => '\u{1836}',
            'r' => '\u{1837}',
            'w' => '\u{1838}',
            'f' => '\u{1839}',
            'k' => '\u{183a}',
            'K' => '\u{183b}',
            'c' => '\u{183c}',
            'z' => '\u{183d}',
            'h' => '\u{183e}',
            'Z' => '\u{183f}',
            'L' => '\u{1840}',
            'Ž' => '\u{1841}',
            'Č' => '\u{1842}',
            '-' => '\u{180e}',
            '_' => '\u{202f}',
            '¹' => '\u{180b}',
            '²' => '\u{180c}',
            '³' => '\u{180d}',
            '⁴' => '\u{180f}',
            other => other,
        };
        out.push(mapped);
    }
    out
}
