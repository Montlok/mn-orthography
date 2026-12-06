//! 传统蒙古文形态分析：词缀语法后缀自动机、词干词典、写法归一表与字形编辑候选。

use std::collections::{BTreeMap, HashMap};
use std::fmt;

use crate::rules::{definite_class, VowelClass};

/// 内置词缀表。
pub const SUFFIX_TABLE: &str = include_str!("../data/morph/suffixes.tsv");

const MAX_CHAIN: usize = 4;
const MIN_STEM_LEN: usize = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Category {
    Case,
    ReflexivePossessive,
    PersonalPossessive,
    Plural,
    VerbVoice,
    VerbAspect,
    VerbFiniteTense,
    VerbMood,
    Participle,
    Converb,
    DerivNounFromVerb,
    DerivNounFromNoun,
    DerivVerbFromNoun,
    DerivVerbFromVerb,
    Numeral,
    Particle,
}

impl Category {
    pub const ALL: [Category; 16] = [
        Category::Case,
        Category::ReflexivePossessive,
        Category::PersonalPossessive,
        Category::Plural,
        Category::VerbVoice,
        Category::VerbAspect,
        Category::VerbFiniteTense,
        Category::VerbMood,
        Category::Participle,
        Category::Converb,
        Category::DerivNounFromVerb,
        Category::DerivNounFromNoun,
        Category::DerivVerbFromNoun,
        Category::DerivVerbFromVerb,
        Category::Numeral,
        Category::Particle,
    ];

    fn parse(s: &str) -> Option<Self> {
        Some(match s {
            "case" => Category::Case,
            "reflexive_possessive" => Category::ReflexivePossessive,
            "personal_possessive" => Category::PersonalPossessive,
            "plural" => Category::Plural,
            "verb_voice" => Category::VerbVoice,
            "verb_aspect" => Category::VerbAspect,
            "verb_finite_tense" => Category::VerbFiniteTense,
            "verb_mood" => Category::VerbMood,
            "participle" => Category::Participle,
            "converb" => Category::Converb,
            "deriv_noun_from_verb" => Category::DerivNounFromVerb,
            "deriv_noun_from_noun" => Category::DerivNounFromNoun,
            "deriv_verb_from_noun" => Category::DerivVerbFromNoun,
            "deriv_verb_from_verb" => Category::DerivVerbFromVerb,
            "numeral" => Category::Numeral,
            "particle" => Category::Particle,
            _ => return None,
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Category::Case => "case",
            Category::ReflexivePossessive => "reflexive_possessive",
            Category::PersonalPossessive => "personal_possessive",
            Category::Plural => "plural",
            Category::VerbVoice => "verb_voice",
            Category::VerbAspect => "verb_aspect",
            Category::VerbFiniteTense => "verb_finite_tense",
            Category::VerbMood => "verb_mood",
            Category::Participle => "participle",
            Category::Converb => "converb",
            Category::DerivNounFromVerb => "deriv_noun_from_verb",
            Category::DerivNounFromNoun => "deriv_noun_from_noun",
            Category::DerivVerbFromNoun => "deriv_verb_from_noun",
            Category::DerivVerbFromVerb => "deriv_verb_from_verb",
            Category::Numeral => "numeral",
            Category::Particle => "particle",
        }
    }

    fn bit(self) -> u32 {
        1 << (self as u32)
    }

    /// 前接词干所需的语法性质。
    pub fn stem_kind(self) -> StemKind {
        match self {
            Category::VerbVoice
            | Category::VerbAspect
            | Category::VerbFiniteTense
            | Category::VerbMood
            | Category::Participle
            | Category::Converb
            | Category::DerivNounFromVerb
            | Category::DerivVerbFromVerb => StemKind::Verb,
            Category::Case
            | Category::ReflexivePossessive
            | Category::PersonalPossessive
            | Category::Plural
            | Category::DerivNounFromNoun
            | Category::DerivVerbFromNoun
            | Category::Numeral => StemKind::Nominal,
            Category::Particle => StemKind::Any,
        }
    }

    /// 加缀后得到的词干性质。
    pub fn result_kind(self) -> StemKind {
        match self {
            Category::VerbVoice
            | Category::VerbAspect
            | Category::DerivVerbFromNoun
            | Category::DerivVerbFromVerb => StemKind::Verb,
            Category::Participle
            | Category::DerivNounFromVerb
            | Category::DerivNounFromNoun
            | Category::Plural
            | Category::Numeral
            | Category::Case
            | Category::ReflexivePossessive
            | Category::PersonalPossessive => StemKind::Nominal,
            Category::VerbFiniteTense | Category::VerbMood | Category::Converb => StemKind::Closed,
            Category::Particle => StemKind::Closed,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum StemKind {
    Verb,
    Nominal,
    Any,
    /// 句终封闭词形。
    Closed,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    Detached,
    Final,
    Medial,
    MedialOrFinal,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Connect {
    No,
    Yes,
    Optional,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gender {
    Back,
    Front,
    Neutral,
}

fn gender_of(form: &str) -> Gender {
    match definite_class(form) {
        Some(VowelClass::Back) => Gender::Back,
        Some(VowelClass::Front) => Gender::Front,
        None => Gender::Neutral,
    }
}

#[derive(Clone, Debug)]
pub struct SuffixRule {
    pub id: String,
    pub category: Category,
    pub position: Position,
    pub connect: Connect,
    pub followed_by: u32,
    pub explicit: bool,
    /// 接在 `ᠨ` 收尾词干上时词干末 `ᠨ` 脱落（如 `ᠮᠣᠷᠢᠨ → ᠮᠣᠷᠢᠲᠠᠢ`）。
    pub stem_n_drop: bool,
    /// 后续词缀统一取阴性形式（如 `-ᠰᠬᠢ`）。
    pub harmony_front_after: bool,
    /// 使用频度等级：0 常用，1 书面语，2 罕用，3 古体。
    pub rarity: u8,
    /// `connect` 为 `optional` 时允许插入连接元音的前接词干末字母集合。
    pub connect_after: Vec<char>,
}

#[derive(Clone, Debug)]
struct Form {
    letters: Vec<char>,
    gender: Gender,
    rule: usize,
    /// 允许的前接字母集合。
    prev_allowed: Option<Vec<char>>,
}

const CONSONANTS: &str = "ᠨᠩᠪᠫᠬᠭᠮᠯᠰᠱᠲᠳᠴᠵᠶᠷᠸᠹᠺᠻᠼᠽᠾᠿᡀᡁᡂ";
const VOWEL_LETTERS: &str = "ᠠᠡᠢᠣᠤᠥᠦᠧ";

/// 解析词缀表中的前接音条件，返回允许的前接字母集合。
fn parse_prev_condition(text: &str) -> Option<Vec<char>> {
    let idx = text.find("after ")?;
    let rest = &text[idx + 6..];
    let rest = rest.split(|c| c == ';' || c == ')').next().unwrap_or("");
    let (main, excluded) = match rest.find("other than") {
        Some(i) => (&rest[..i], &rest[i + 10..]),
        None => (rest, ""),
    };
    let mut set: Vec<char> = Vec::new();
    let mut recognized = false;
    for tok in main.split(|c: char| c == ',' || c == '/' || c.is_whitespace()) {
        let tok = tok.trim_matches(|c: char| !c.is_alphanumeric() && c != '-');
        match tok {
            "" | "or" | "and" | "stem" | "stems" | "the" | "retained" | "dropped" | "final"
            | "stem-final" => {}
            "vowel" | "vowels" | "diphthong" | "diphthongs" | "long" => {
                set.extend(VOWEL_LETTERS.chars());
                recognized = true;
            }
            "consonant" | "consonants" => {
                set.extend(CONSONANTS.chars());
                recognized = true;
            }
            "n" => {
                set.push('ᠨ');
                recognized = true;
            }
            "ng" => {
                set.push('ᠩ');
                recognized = true;
            }
            "l" => {
                set.push('ᠯ');
                recognized = true;
            }
            "m" => {
                set.push('ᠮ');
                recognized = true;
            }
            "b" => {
                set.push('ᠪ');
                recognized = true;
            }
            "g" | "γ" => {
                set.push('ᠭ');
                recognized = true;
            }
            "d" => {
                set.push('ᠳ');
                recognized = true;
            }
            "r" | "r-stems" => {
                set.push('ᠷ');
                recognized = true;
            }
            "s" => {
                set.push('ᠰ');
                recognized = true;
            }
            "t" => {
                set.push('ᠲ');
                recognized = true;
            }
            "i" | "i-stems" => {
                set.push('ᠢ');
                recognized = true;
            }
            "q" | "k" => {
                set.push('ᠬ');
                recognized = true;
            }
            _ => return None,
        }
    }
    if !recognized {
        return None;
    }
    for tok in excluded.split(|c: char| c == ',' || c.is_whitespace()) {
        if tok.trim() == "n" {
            set.retain(|&c| c != 'ᠨ');
        }
    }
    set.sort_unstable();
    set.dedup();
    Some(set)
}

/// 词缀语法自动机。
pub struct Grammar {
    rules: Vec<SuffixRule>,
    by_last: HashMap<char, Vec<Form>>,
    max_form_len: usize,
    front_reset_forms: Vec<Vec<char>>,
}

fn strip_to_letters(s: &str) -> Vec<char> {
    s.chars()
        .filter(|c| ('\u{1820}'..='\u{1878}').contains(c))
        .collect()
}

impl Grammar {
    pub fn embedded() -> Self {
        Self::from_tsv(SUFFIX_TABLE).expect("内置词缀表格式正确")
    }

    pub fn from_tsv(text: &str) -> Result<Self, String> {
        let mut lines = text.lines();
        let header: Vec<&str> = lines.next().ok_or("空表")?.split('\t').collect();
        let col = |name: &str| header.iter().position(|h| *h == name);
        let (ci_id, ci_cat, ci_pos, ci_m, ci_f, ci_allo, ci_conn, ci_fb) = (
            col("id").ok_or("缺 id 列")?,
            col("category").ok_or("缺 category 列")?,
            col("position").ok_or("缺 position 列")?,
            col("masculine").ok_or("缺 masculine 列")?,
            col("feminine").ok_or("缺 feminine 列")?,
            col("allomorphs").ok_or("缺 allomorphs 列")?,
            col("connect").ok_or("缺 connect 列")?,
            col("followed_by").ok_or("缺 followed_by 列")?,
        );
        let ci_status = col("status");
        let ci_ndrop = col("stem_n_drop");
        let ci_harm = col("harmony_after");
        let ci_notes = col("notes");
        let ci_gloss = col("gloss");
        let ci_cafter = col("connect_after");

        let mut rules = Vec::new();
        let mut by_last: HashMap<char, Vec<Form>> = HashMap::new();
        let mut max_form_len = 0;
        let mut front_reset_forms = Vec::new();
        for (lineno, line) in lines.enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let f: Vec<&str> = line.split('\t').collect();
            let get = |i: usize| f.get(i).copied().unwrap_or("");
            let category = Category::parse(get(ci_cat))
                .ok_or_else(|| format!("第 {} 行：未知类别 {}", lineno + 2, get(ci_cat)))?;
            let position = match get(ci_pos) {
                "detached" => Position::Detached,
                "final" => Position::Final,
                "medial" => Position::Medial,
                "medial_or_final" => Position::MedialOrFinal,
                other => return Err(format!("第 {} 行：未知位置 {}", lineno + 2, other)),
            };
            let connect = match get(ci_conn) {
                "yes" => Connect::Yes,
                "optional" => Connect::Optional,
                _ => Connect::No,
            };
            let mut followed_by = 0u32;
            for c in get(ci_fb).split(',') {
                if let Some(cat) = Category::parse(c.trim()) {
                    followed_by |= cat.bit();
                }
            }
            let explicit = ci_status.map(|i| get(i) != "corpus").unwrap_or(true);
            let stem_n_drop = ci_ndrop.map(|i| get(i) == "yes").unwrap_or(false);
            let harmony_front_after = ci_harm.map(|i| get(i) == "front").unwrap_or(false);
            let notes = ci_notes.map(|i| get(i)).unwrap_or("");
            let rarity = if notes.starts_with("archaic") {
                3
            } else if notes.starts_with("rare") {
                2
            } else if notes.starts_with("literary") {
                1
            } else {
                0
            };
            let connect_after: Vec<char> = ci_cafter
                .map(|i| strip_to_letters(get(i)))
                .unwrap_or_default();
            let rule_idx = rules.len();
            rules.push(SuffixRule {
                id: get(ci_id).to_string(),
                category,
                position,
                connect,
                followed_by,
                explicit,
                stem_n_drop,
                harmony_front_after,
                rarity,
                connect_after,
            });

            // 解析基本形与各异体的前接字母条件。
            let base_cond = ci_gloss.and_then(|i| parse_prev_condition(get(i)));
            let mut forms: Vec<(Vec<char>, Gender, Option<Vec<char>>)> = Vec::new();
            let m = strip_to_letters(get(ci_m));
            let fe = strip_to_letters(get(ci_f));
            if !m.is_empty() {
                let g = if m == fe {
                    Gender::Neutral
                } else {
                    Gender::Back
                };
                forms.push((m.clone(), g, base_cond.clone()));
            }
            if !fe.is_empty() && fe != m {
                forms.push((fe, Gender::Front, base_cond.clone()));
            }
            for alt in get(ci_allo).split(',') {
                let raw = alt.split('(').next().unwrap_or("");
                let letters = strip_to_letters(raw);
                if !letters.is_empty() && !forms.iter().any(|(l, _, _)| *l == letters) {
                    let g = gender_of(&letters.iter().collect::<String>());
                    forms.push((letters, g, parse_prev_condition(alt)));
                }
            }
            for (letters, gender, prev_allowed) in forms {
                if harmony_front_after {
                    front_reset_forms.push(letters.clone());
                }
                max_form_len = max_form_len.max(letters.len());
                let last = *letters.last().unwrap();
                by_last.entry(last).or_default().push(Form {
                    letters,
                    gender,
                    rule: rule_idx,
                    prev_allowed,
                });
            }
        }
        Ok(Grammar {
            rules,
            by_last,
            max_form_len,
            front_reset_forms,
        })
    }

    pub fn rules(&self) -> &[SuffixRule] {
        &self.rules
    }

    /// 判断字符串是否为分写词缀形式。
    pub fn is_detached_form(&self, word: &str) -> bool {
        let letters: Vec<char> = word.chars().collect();
        let Some(last) = letters.last() else {
            return false;
        };
        self.by_last
            .get(last)
            .map(|forms| {
                forms.iter().any(|f| {
                    f.letters == letters && self.rules[f.rule].position == Position::Detached
                })
            })
            .unwrap_or(false)
    }

    pub fn rule(&self, idx: usize) -> &SuffixRule {
        &self.rules[idx]
    }

    /// 枚举连写词形的全部合法词干与词缀链切分。
    pub fn analyze(&self, word: &str) -> Vec<Analysis> {
        self.analyze_with(word, false)
    }

    /// 枚举词形的合法切分；`allow_glued` 为真时纳入词尾连写的分写词缀。
    pub fn analyze_with(&self, word: &str, allow_glued: bool) -> Vec<Analysis> {
        let letters: Vec<char> = word
            .chars()
            .filter(|c| ('\u{1820}'..='\u{1878}').contains(c))
            .collect();
        let mut out = Vec::new();
        if letters.is_empty() {
            return out;
        }
        out.push(Analysis {
            stem: word.to_string(),
            chain: Vec::new(),
        });
        let mut chain: Vec<Segment> = Vec::new();
        self.walk(
            &letters,
            letters.len(),
            None,
            allow_glued,
            &mut chain,
            &mut out,
        );
        out
    }

    fn walk(
        &self,
        letters: &[char],
        end: usize,
        next: Option<usize>,
        allow_glued: bool,
        chain: &mut Vec<Segment>,
        out: &mut Vec<Analysis>,
    ) {
        if chain.len() >= MAX_CHAIN || end <= MIN_STEM_LEN {
            return;
        }
        let Some(forms) = self.by_last.get(&letters[end - 1]) else {
            return;
        };
        // 前接部分以 `-ᠰᠬᠢ` 结尾时重置为阴性，其余取末个定类元音。
        let stem_class = |upto: usize| {
            let prefix = &letters[..upto];
            if self
                .front_reset_forms
                .iter()
                .any(|f| prefix.len() >= f.len() && prefix[prefix.len() - f.len()..] == f[..])
            {
                return Some(VowelClass::Front);
            }
            definite_class(&prefix.iter().collect::<String>())
        };
        for form in forms {
            let n = form.letters.len();
            if n > end - MIN_STEM_LEN || n > self.max_form_len {
                continue;
            }
            if letters[end - n..end] != form.letters[..] {
                continue;
            }
            let rule = &self.rules[form.rule];
            if let Some(allowed) = &form.prev_allowed {
                let prev = letters[end - n - 1];
                if !allowed.contains(&prev)
                    && !(rule.connect != Connect::No && matches!(prev, 'ᠠ' | 'ᠡ' | 'ᠤ' | 'ᠦ'))
                {
                    continue;
                }
            }
            let glued = rule.position == Position::Detached;
            if glued && !(allow_glued && next.is_none()) {
                continue;
            }
            match next {
                Some(nxt) => {
                    let nxt_cat = self.rules[nxt].category;
                    if rule.followed_by & nxt_cat.bit() == 0 {
                        continue;
                    }
                    let need = nxt_cat.stem_kind();
                    let got = rule.category.result_kind();
                    if !kind_compatible(got, need) {
                        continue;
                    }
                }
                None => {
                    if rule.position == Position::Medial {
                        continue;
                    }
                }
            }
            let boundaries: &[(usize, bool)] = if rule.connect == Connect::No {
                &[(end - n, false)]
            } else {
                &[(end - n, false), (end - n, true)]
            };
            for &(b, with_connect) in boundaries {
                let mut stem_end = b;
                if with_connect {
                    if stem_end <= MIN_STEM_LEN {
                        continue;
                    }
                    let v = letters[stem_end - 1];
                    if !matches!(v, 'ᠠ' | 'ᠡ' | 'ᠤ' | 'ᠦ') {
                        continue;
                    }
                    // 连接元音仅出现在辅音收尾词干之后。
                    if stem_end < 2
                        || matches!(
                            letters[stem_end - 2],
                            'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ' | 'ᠧ'
                        )
                    {
                        continue;
                    }
                    if !rule.connect_after.is_empty()
                        && (stem_end < 2 || !rule.connect_after.contains(&letters[stem_end - 2]))
                    {
                        continue;
                    }
                    stem_end -= 1;
                }
                if stem_end < MIN_STEM_LEN {
                    continue;
                }
                if let Some(cls) = stem_class(stem_end) {
                    let ok = match (form.gender, cls) {
                        (Gender::Neutral, _) => true,
                        (Gender::Back, VowelClass::Back) => true,
                        (Gender::Front, VowelClass::Front) => true,
                        _ => false,
                    };
                    if !ok {
                        continue;
                    }
                }
                chain.push(Segment {
                    rule: form.rule,
                    connect_vowel: with_connect,
                    start: stem_end,
                    glued,
                    n_restored: false,
                });
                let mut segs = chain.clone();
                segs.reverse();
                out.push(Analysis {
                    stem: letters[..stem_end].iter().collect(),
                    chain: segs,
                });
                self.walk(letters, stem_end, Some(form.rule), allow_glued, chain, out);
                chain.pop();
                // 还原链首词缀前脱落的词干末 `ᠨ`。
                if rule.stem_n_drop
                    && chain.is_empty()
                    && letters[stem_end - 1] != 'ᠨ'
                    && !with_connect
                {
                    let mut stem: String = letters[..stem_end].iter().collect();
                    stem.push('ᠨ');
                    out.push(Analysis {
                        stem,
                        chain: vec![Segment {
                            rule: form.rule,
                            connect_vowel: false,
                            start: stem_end,
                            glued,
                            n_restored: true,
                        }],
                    });
                }
            }
        }
    }
}

fn kind_compatible(got: StemKind, need: StemKind) -> bool {
    match (got, need) {
        (StemKind::Closed, _) => false,
        (_, StemKind::Any) => true,
        (StemKind::Any, _) => true,
        (a, b) => a == b,
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub rule: usize,
    pub connect_vowel: bool,
    pub start: usize,
    /// 分写词缀连写标记。
    pub glued: bool,
    /// 词干末 `ᠨ` 还原标记。
    pub n_restored: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Analysis {
    pub stem: String,
    pub chain: Vec<Segment>,
}

impl Analysis {
    /// 词干直接所接词缀要求的词干性质。
    pub fn stem_kind(&self, g: &Grammar) -> StemKind {
        match self.chain.first() {
            Some(seg) => g.rule(seg.rule).category.stem_kind(),
            None => StemKind::Any,
        }
    }

    pub fn describe(&self, g: &Grammar) -> String {
        let mut s = self.stem.clone();
        for seg in &self.chain {
            s.push('+');
            if seg.n_restored {
                s.push_str("(-n)+");
            }
            if seg.connect_vowel {
                s.push_str("V+");
            }
            s.push_str(&g.rule(seg.rule).id);
            if seg.glued {
                s.push_str("(glued)");
            }
        }
        s
    }
}

impl fmt::Display for Category {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

// ---------------------------------------------------------------------------
// 运行时词干词典与排序分析
// ---------------------------------------------------------------------------

/// 内置词干词典。
pub const STEM_LEXICON_GZ: &[u8] = include_bytes!("../data/morph/stems.tsv.gz");
/// 内置写法归一表（`m` 误拼、`l` 同形异码）。
pub const NORMALIZATION_GZ: &[u8] = include_bytes!("../data/morph/normalization.tsv.gz");

/// 异写与正字映射表。
pub struct Normalization {
    map: HashMap<String, (String, char)>,
}

impl Normalization {
    pub fn embedded() -> Self {
        use std::io::Read;
        let mut dec = flate2::read::GzDecoder::new(NORMALIZATION_GZ);
        let mut text = String::new();
        dec.read_to_string(&mut text).expect("内置归一表可解压");
        let mut map = HashMap::new();
        for line in text.lines() {
            let mut it = line.split('\t');
            if let (Some(a), Some(b), Some(k)) = (it.next(), it.next(), it.next()) {
                map.insert(
                    a.to_string(),
                    (b.to_string(), k.chars().next().unwrap_or('m')),
                );
            }
        }
        Normalization { map }
    }

    /// 该写法的正字及类别（`m` 误拼、`l` 同形异码）。
    pub fn lookup(&self, form: &str) -> Option<(&str, char)> {
        self.map.get(form).map(|(t, k)| (t.as_str(), *k))
    }

    pub fn is_noncanonical(&self, form: &str) -> bool {
        self.map.contains_key(form)
    }

    pub fn len(&self) -> usize {
        self.map.len()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StemInfo {
    pub kind: StemKind,
    /// 范式规模（以该词干分析的词形数）。
    pub types: u16,
    /// 辅音收尾词干在 connect 词缀前使用连接元音的比例（0–100）。
    pub connect_rate: u8,
}

/// 运行时词干词典。
pub struct Lexicon {
    stems: HashMap<String, StemInfo>,
}

impl Lexicon {
    pub fn embedded() -> Self {
        use std::io::Read;
        let mut dec = flate2::read::GzDecoder::new(STEM_LEXICON_GZ);
        let mut text = String::new();
        dec.read_to_string(&mut text).expect("内置词干词典可解压");
        let mut lex = Self::from_tsv(&text);
        let norm = Normalization::embedded();
        lex.stems.retain(|k, _| !norm.is_noncanonical(k));
        lex
    }

    pub fn from_tsv(text: &str) -> Self {
        let mut stems = HashMap::new();
        for line in text.lines() {
            let mut it = line.split('\t');
            let (Some(stem), Some(kind), Some(types), Some(connect)) =
                (it.next(), it.next(), it.next(), it.next())
            else {
                continue;
            };
            let kind = match kind {
                "V" => StemKind::Verb,
                "N" => StemKind::Nominal,
                _ => StemKind::Any,
            };
            stems.insert(
                stem.to_string(),
                StemInfo {
                    kind,
                    types: types.parse().unwrap_or(1),
                    connect_rate: connect.parse().unwrap_or(0),
                },
            );
        }
        Lexicon { stems }
    }

    pub fn get(&self, stem: &str) -> Option<&StemInfo> {
        self.stems.get(stem)
    }

    /// 判断词形是否含有长度 ≥2 的词典词干前缀（含词干末 `ᠨ` 还原）。
    pub fn has_stem_prefix(&self, word: &str) -> bool {
        let letters: Vec<char> = word.chars().collect();
        let mut buf = String::with_capacity(word.len() + 3);
        for (i, ch) in letters.iter().enumerate() {
            buf.push(*ch);
            if i >= 1 {
                if self.stems.contains_key(&buf) {
                    return true;
                }
                buf.push('ᠨ');
                let hit = self.stems.contains_key(&buf);
                buf.pop();
                if hit {
                    return true;
                }
            }
        }
        false
    }

    pub fn len(&self) -> usize {
        self.stems.len()
    }

    pub fn is_empty(&self) -> bool {
        self.stems.is_empty()
    }
}

/// 带得分的分析结果。
#[derive(Clone, Debug)]
pub struct RankedAnalysis {
    pub analysis: Analysis,
    pub score: f64,
    /// 词干在词典中且类别与所接词缀相容。
    pub stem_known: bool,
}

impl Grammar {
    /// 结合词干词典为各切分打分并按得分降序排列。
    pub fn analyze_ranked(&self, word: &str, lexicon: &Lexicon) -> Vec<RankedAnalysis> {
        let mut out: Vec<RankedAnalysis> = self
            .analyze_with(word, true)
            .into_iter()
            .map(|a| {
                let info = lexicon.get(&a.stem);
                let need = a.stem_kind(self);
                let mut score = 0.0;
                let mut stem_known = false;
                let stem_len = a.stem.chars().count();
                match info {
                    Some(i) => {
                        score += (1.0 + i.types as f64).ln();
                        let compatible = kind_compatible(i.kind, need) || need == StemKind::Any;
                        // 按词干长度分级校验范式规模门槛。
                        let enough = a.chain.is_empty()
                            || match stem_len {
                                0 | 1 => false,
                                2 => i.types >= 10 && i.kind != StemKind::Any,
                                3 => i.types >= 3,
                                _ => i.types >= 2,
                            };
                        if compatible && enough {
                            stem_known = true;
                        } else if !compatible {
                            score -= 3.0;
                        } else {
                            score -= 2.0;
                        }
                        if a.chain.is_empty() && i.kind == StemKind::Verb {
                            score -= 1.5;
                        }
                        if let Some(first) = a.chain.first() {
                            let r = self.rule(first.rule);
                            let consonant_final = a
                                .stem
                                .chars()
                                .last()
                                .map(|c| {
                                    !matches!(c, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ' | 'ᠧ')
                                })
                                .unwrap_or(false);
                            if consonant_final && r.connect != Connect::No {
                                let p = (i.connect_rate as f64 / 100.0).clamp(0.05, 0.95);
                                score += if first.connect_vowel {
                                    p.ln()
                                } else {
                                    (1.0 - p).ln()
                                };
                            }
                        }
                    }
                    None => {
                        score -= STEM_LEN_COST * a.stem.chars().count() as f64 * 0.5;
                    }
                }
                for seg in &a.chain {
                    let r = self.rule(seg.rule);
                    score -= RARITY_COST * r.rarity as f64;
                    if !r.explicit {
                        score -= 1.0;
                    }
                    if seg.glued {
                        score -= GLUED_COST;
                    }
                    if seg.n_restored {
                        score -= 0.5;
                    }
                    if matches!(
                        r.category,
                        Category::DerivNounFromVerb
                            | Category::DerivNounFromNoun
                            | Category::DerivVerbFromNoun
                            | Category::DerivVerbFromVerb
                    ) {
                        score -= 1.0;
                    }
                }
                if stem_len <= 2 && a.chain.len() >= 2 {
                    score -= 3.0;
                } else if stem_len <= 2 && !a.chain.is_empty() {
                    score -= 1.0;
                }
                RankedAnalysis {
                    analysis: a,
                    score,
                    stem_known,
                }
            })
            .collect();
        out.sort_by(|x, y| {
            y.score
                .partial_cmp(&x.score)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        out
    }

    /// 判断词形是否可分解为词典词干与连写词缀链。
    pub fn accepts(&self, word: &str, lexicon: &Lexicon) -> bool {
        self.analyze_ranked(word, lexicon)
            .iter()
            .any(|r| r.stem_known && !r.analysis.chain.iter().any(|s| s.glued))
    }
}

// ---------------------------------------------------------------------------
// 加权字形编辑候选
// ---------------------------------------------------------------------------

/// 单字符替换的字形距离代价。
fn substitution_cost(a: char, b: char) -> f64 {
    if a == b {
        return 0.0;
    }
    let pair = |x: char, y: char| (a == x && b == y) || (a == y && b == x);
    if pair('ᠠ', 'ᠡ') || pair('ᠤ', 'ᠦ') || pair('ᠣ', 'ᠥ') {
        0.4
    } else if pair('ᠤ', 'ᠣ') || pair('ᠦ', 'ᠥ') || pair('ᠶ', 'ᠢ') {
        0.6
    } else if pair('ᠬ', 'ᠭ') || pair('ᠲ', 'ᠳ') {
        0.7
    } else if matches!(a, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠨ') && matches!(b, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠨ')
    {
        0.8
    } else if pair('ᠴ', 'ᠵ')
        || pair('ᠰ', 'ᠱ')
        || pair('ᠪ', 'ᠫ')
        || pair('ᠭ', 'ᠺ')
        || pair('ᠬ', 'ᠺ')
        || pair('ᠸ', 'ᠹ')
        || pair('ᠵ', 'ᠽ')
        || pair('ᠴ', 'ᠼ')
        || pair('ᠲ', 'ᠲ')
    {
        1.0
    } else if pair('ᠠ', 'ᠤ') || pair('ᠡ', 'ᠦ') || pair('ᠷ', 'ᠯ') || pair('ᠤ', 'ᠸ') || pair('ᠦ', 'ᠸ')
    {
        1.2
    } else {
        2.0
    }
}

fn indel_cost(c: char) -> f64 {
    match c {
        'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠨ' => 0.8,
        'ᠤ' | 'ᠦ' | 'ᠣ' | 'ᠥ' => 1.0,
        'ᠶ' | 'ᠭ' => 1.2,
        _ => 2.0,
    }
}

const TRANSPOSE_COST: f64 = 1.5;
const HARMONY_FLIP_COST: f64 = 0.8;
const EDIT_ALPHABET: &str = "ᠠᠡᠢᠣᠤᠥᠦᠨᠩᠪᠫᠬᠭᠮᠯᠰᠱᠲᠳᠴᠵᠶᠷᠸᠺᠹᠽᠼ";

/// 错误模型生成的纠错候选。
#[derive(Clone, Debug)]
pub struct MorphCandidate {
    pub word: String,
    /// 加权字形编辑代价。
    pub cost: f64,
    /// 最优形态分析及其得分。
    pub analysis: RankedAnalysis,
}

impl Grammar {
    /// 枚举代价在 `max_cost` 以内的字形编辑邻域。
    pub fn edit_neighborhood(word: &str, max_cost: f64) -> HashMap<String, f64> {
        Self::edit_neighborhood_depth(word, max_cost, 2)
    }

    /// 按最大步数 `max_depth` 枚举字形编辑邻域（第二步仅展开代价 `<= 1.0` 的编辑）。
    pub fn edit_neighborhood_depth(
        word: &str,
        max_cost: f64,
        max_depth: usize,
    ) -> HashMap<String, f64> {
        let letters: Vec<char> = word.chars().collect();
        let mut seen: HashMap<String, f64> = HashMap::new();
        if letters.len() < 2 {
            return seen;
        }
        let mut frontier: Vec<(Vec<char>, f64)> = vec![(letters.clone(), 0.0)];
        for depth in 0..max_depth.min(2) {
            let mut next = Vec::new();
            for (cur, cost) in &frontier {
                for (cand, c) in Self::single_edits(cur) {
                    let total = cost + c;
                    if total > max_cost || (depth > 0 && c > 1.0) {
                        continue;
                    }
                    let key: String = cand.iter().collect();
                    if key == word {
                        continue;
                    }
                    match seen.get(&key) {
                        Some(&prev) if prev <= total => continue,
                        _ => {}
                    }
                    seen.insert(key, total);
                    next.push((cand, total));
                }
            }
            frontier = next;
        }
        seen
    }

    /// 枚举编辑邻域并只保留形态上可接受的词形。
    pub fn candidates(
        &self,
        word: &str,
        lexicon: &Lexicon,
        max_cost: f64,
        max_out: usize,
    ) -> Vec<MorphCandidate> {
        let seen = Self::edit_neighborhood(word, max_cost);
        let letters: Vec<char> = word.chars().collect();
        if letters.len() < 2 {
            return Vec::new();
        }
        let mut out: Vec<MorphCandidate> = seen
            .into_iter()
            .filter_map(|(w, cost)| {
                if !lexicon.has_stem_prefix(&w) {
                    return None;
                }
                let ranked = self.analyze_ranked(&w, lexicon);
                let best = ranked
                    .into_iter()
                    .find(|r| r.stem_known && !r.analysis.chain.iter().any(|s| s.glued))?;
                Some(MorphCandidate {
                    word: w,
                    cost,
                    analysis: best,
                })
            })
            .collect();
        out.sort_by(|a, b| {
            let sa = a.analysis.score - 3.0 * a.cost;
            let sb = b.analysis.score - 3.0 * b.cost;
            sb.partial_cmp(&sa)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.word.cmp(&b.word))
        });
        out.truncate(max_out);
        out
    }

    fn single_edits(cur: &[char]) -> Vec<(Vec<char>, f64)> {
        let n = cur.len();
        let mut out = Vec::new();
        for i in 0..n {
            // 词尾 `ᠠ/ᠡ↔ᠨ` 与 `ᠬ↔ᠭ` 取较低代价。
            let last = i + 1 == n;
            for b in EDIT_ALPHABET.chars() {
                if b == cur[i] {
                    continue;
                }
                let mut c = substitution_cost(cur[i], b);
                if last {
                    let pair =
                        |x: char, y: char| (cur[i] == x && b == y) || (cur[i] == y && b == x);
                    if pair('ᠠ', 'ᠨ') || pair('ᠡ', 'ᠨ') {
                        c = 0.5;
                    } else if pair('ᠬ', 'ᠭ') {
                        c = 0.4;
                    }
                }
                if c <= 2.0 {
                    let mut v = cur.to_vec();
                    v[i] = b;
                    out.push((v, c));
                }
            }
            if n > 2 {
                let mut v = cur.to_vec();
                v.remove(i);
                out.push((v, indel_cost(cur[i])));
            }
            if i + 1 < n && cur[i] != cur[i + 1] {
                let mut v = cur.to_vec();
                v.swap(i, i + 1);
                out.push((v, TRANSPOSE_COST));
            }
        }
        // 整词元音阴阳翻转。
        let flipped: Vec<char> = cur
            .iter()
            .map(|&c| match c {
                'ᠠ' => 'ᠡ',
                'ᠡ' => 'ᠠ',
                'ᠣ' => 'ᠥ',
                'ᠥ' => 'ᠣ',
                'ᠤ' => 'ᠦ',
                'ᠦ' => 'ᠤ',
                other => other,
            })
            .collect();
        if flipped != cur {
            out.push((flipped, HARMONY_FLIP_COST));
        }
        for i in 0..=n {
            for b in "ᠠᠡᠢᠨᠤᠦᠣᠥᠶᠭ".chars() {
                let mut v = cur.to_vec();
                v.insert(i, b);
                out.push((v, indel_cost(b)));
            }
        }
        out
    }
}

// ---------------------------------------------------------------------------
// 词干归纳
// ---------------------------------------------------------------------------

/// 归纳得到的词干条目。
#[derive(Clone, Debug, Default)]
pub struct StemEntry {
    pub stem: String,
    /// 期望词次（按后验分摊）。
    pub weight: f64,
    /// 以该词干分析的不同词形数（范式规模）。
    pub types: f64,
    pub verb_weight: f64,
    pub nominal_weight: f64,
    pub bare_weight: f64,
    /// 辅音结尾词干前接 connect 词缀时，使用连接元音的比例分子/分母。
    pub connect_used: f64,
    pub connect_slots: f64,
}

impl StemEntry {
    pub fn kind(&self) -> StemKind {
        let v = self.verb_weight;
        let n = self.nominal_weight;
        if v == 0.0 && n == 0.0 {
            StemKind::Any
        } else if v >= 3.0 * n {
            StemKind::Verb
        } else if n >= 3.0 * v {
            StemKind::Nominal
        } else {
            StemKind::Any
        }
    }
}

/// 词干词典的期望最大化归纳器。
pub struct Inducer<'g> {
    grammar: &'g Grammar,
    words: Vec<(String, f64, Vec<Analysis>)>,
    /// 上一轮每个词形各分析的后验，用于留一法扣除自身贡献。
    posts: Vec<Vec<f64>>,
    /// 词干先验（如西里尔核实的动词干、已知名词），提升对应分析的权重。
    priors: HashMap<String, StemKind>,
    /// 词身后接分写词缀的证据：不同分写词缀数（范式格）与词次。
    cells: HashMap<String, (f64, f64)>,
    word_index: HashMap<String, usize>,
    pub stems: BTreeMap<String, StemEntry>,
    /// 按词干类别条件化的词缀链单元频率（含连接元音标记），作为链先验。
    chain_unit: HashMap<(StemKind, usize, bool), f64>,
    chain_total: HashMap<StemKind, f64>,
    stop_total: HashMap<StemKind, f64>,
    total_types: f64,
}

/// 连写的分写词缀每个的罚分。
const GLUED_COST: f64 = 3.0;
/// 书面语/罕用/古体词缀每级的先验罚分。
const RARITY_COST: f64 = 1.5;

const PARADIGM_ALPHA: f64 = 1.5;
/// 低频词形范式证据的饱和词次。
const EVIDENCE_SATURATION: f64 = 20.0;
const STEM_LEN_COST: f64 = 2.0;
const PRIOR_BONUS: f64 = 2.0;

impl<'g> Inducer<'g> {
    pub fn new(grammar: &'g Grammar) -> Self {
        Inducer {
            grammar,
            words: Vec::new(),
            posts: Vec::new(),
            priors: HashMap::new(),
            cells: HashMap::new(),
            word_index: HashMap::new(),
            stems: BTreeMap::new(),
            chain_unit: HashMap::new(),
            chain_total: HashMap::new(),
            stop_total: HashMap::new(),
            total_types: 0.0,
        }
    }

    pub fn add_prior(&mut self, stem: &str, kind: StemKind) {
        self.priors.insert(stem.to_string(), kind);
    }

    /// 登记词身后接分写词缀的证据：`n_cells` 个不同分写词缀，共 `weight` 词次。
    pub fn add_cells(&mut self, word: &str, n_cells: f64, weight: f64) {
        if n_cells > 0.0 {
            self.cells.insert(word.to_string(), (n_cells, weight));
        }
    }

    pub fn add_word(&mut self, word: &str, count: f64) {
        let analyses = self.grammar.analyze_with(word, true);
        let n = analyses.len().max(1) as f64;
        self.posts.push(vec![1.0 / n; analyses.len()]);
        self.word_index.insert(word.to_string(), self.words.len());
        self.words.push((word.to_string(), count, analyses));
    }

    /// 返回词形接过分写格/领属/复数词缀的种类数（要求 ≥2 种且占比 ≥5%）。
    pub fn cells_of(&self, word: &str) -> f64 {
        let Some(&(n_cells, weight)) = self.cells.get(word) else {
            return 0.0;
        };
        let count = self
            .word_index
            .get(word)
            .map(|&i| self.words[i].1)
            .unwrap_or(0.0);
        if n_cells >= 2.0 && weight >= 0.05 * count {
            n_cells
        } else {
            0.0
        }
    }

    fn stem_kind_of(&self, stem: &str) -> StemKind {
        self.stems
            .get(stem)
            .map(|e| e.kind())
            .unwrap_or(StemKind::Any)
    }

    /// 计算切分对数得分：`log P(词干) + Σ log P(词缀单元 | 词干类别) + log P(终止 | 词干类别)`。
    fn score(&self, a: &Analysis, count: f64, cells: f64, self_post: f64, uniform: bool) -> f64 {
        let g = self.grammar;
        if cells >= 2.0 {
            if let Some(last) = a.chain.last() {
                if g.rule(last.rule).category.result_kind() == StemKind::Closed && !last.glued {
                    return -40.0;
                }
            }
        }
        let stem_len = a.stem.chars().count() as f64;
        let new_stem = (-STEM_LEN_COST * stem_len).exp();
        let mut s = 0.0;
        if !uniform {
            // 留一法：扣除当前词形自身对范式规模的贡献。
            let types = (self.stems.get(&a.stem).map(|e| e.types).unwrap_or(0.0)
                - self_post * (count / EVIDENCE_SATURATION).min(1.0))
            .max(0.0);
            s += PARADIGM_ALPHA * (types + new_stem).ln() - (self.total_types + 1.0).ln();
            let kind = self.stem_kind_of(&a.stem);
            let k = self.chain_unit.len() as f64 / 3.0 + 1.0;
            let denom = self.chain_total.get(&kind).copied().unwrap_or(0.0)
                + self.stop_total.get(&kind).copied().unwrap_or(0.0)
                + 0.5 * k;
            for seg in &a.chain {
                let c = self
                    .chain_unit
                    .get(&(kind, seg.rule, seg.connect_vowel))
                    .copied()
                    .unwrap_or(0.0);
                s += ((c + 0.5) / denom).ln();
            }
            s += ((self.stop_total.get(&kind).copied().unwrap_or(0.0) + 0.5) / denom).ln();
            let need = a.stem_kind(g);
            match (kind, need) {
                (StemKind::Verb, StemKind::Nominal) | (StemKind::Nominal, StemKind::Verb) => {
                    s -= 2.0
                }
                _ => {}
            }
        }
        if let Some(kind) = self.priors.get(&a.stem) {
            let need = a.stem_kind(g);
            if kind_compatible(*kind, need) || need == StemKind::Any {
                s += PRIOR_BONUS;
            }
        }
        for seg in &a.chain {
            let r = g.rule(seg.rule);
            if !r.explicit {
                s -= 1.0;
            }
            s -= RARITY_COST * r.rarity as f64;
            if seg.glued {
                s -= GLUED_COST;
            }
            if seg.n_restored {
                s -= 0.5;
            }
        }
        s
    }

    /// 一轮 E 步 + M 步。
    pub fn iterate(&mut self, uniform: bool) {
        let mut stems: BTreeMap<String, StemEntry> = BTreeMap::new();
        let mut chain_unit: HashMap<(StemKind, usize, bool), f64> = HashMap::new();
        let mut chain_total: HashMap<StemKind, f64> = HashMap::new();
        let mut stop_total: HashMap<StemKind, f64> = HashMap::new();
        let g = self.grammar;
        let mut new_posts = Vec::with_capacity(self.words.len());
        for ((word, count, analyses), prev) in self.words.iter().zip(&self.posts) {
            if analyses.is_empty() {
                new_posts.push(Vec::new());
                continue;
            }
            let scores: Vec<f64> = analyses
                .iter()
                .zip(prev)
                .map(|(a, sp)| self.score(a, *count, self.cells_of(word), *sp, uniform))
                .collect();
            let max = scores.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
            let z: f64 = weights.iter().sum();
            let posts: Vec<f64> = weights.iter().map(|w| w / z).collect();
            new_posts.push(posts.clone());
            for (a, p) in analyses.iter().zip(posts) {
                if p < 1e-4 {
                    continue;
                }
                let kind = self.stem_kind_of(&a.stem);
                let e = stems.entry(a.stem.clone()).or_insert_with(|| StemEntry {
                    stem: a.stem.clone(),
                    ..Default::default()
                });
                e.weight += p * count;
                e.types += p * (count / EVIDENCE_SATURATION).min(1.0);
                match a.stem_kind(g) {
                    StemKind::Verb => e.verb_weight += p * count,
                    StemKind::Nominal => e.nominal_weight += p * count,
                    _ => e.bare_weight += p * count,
                }
                if let Some(first) = a.chain.first() {
                    if g.rule(first.rule).connect != Connect::No {
                        let stem_last = a.stem.chars().last();
                        let consonant_final = stem_last
                            .map(|c| !matches!(c, 'ᠠ' | 'ᠡ' | 'ᠢ' | 'ᠣ' | 'ᠤ' | 'ᠥ' | 'ᠦ'))
                            .unwrap_or(false);
                        if consonant_final {
                            e.connect_slots += p * count;
                            if first.connect_vowel {
                                e.connect_used += p * count;
                            }
                        }
                    }
                }
                // 单元统计按词形计，与词干范式规模同量纲。
                for seg in &a.chain {
                    *chain_unit
                        .entry((kind, seg.rule, seg.connect_vowel))
                        .or_default() += p;
                    *chain_total.entry(kind).or_default() += p;
                }
                *stop_total.entry(kind).or_default() += p;
            }
            let _ = word;
        }
        self.total_types = stems.values().map(|e| e.types).sum();
        self.posts = new_posts;
        self.stems = stems;
        self.chain_unit = chain_unit;
        self.chain_total = chain_total;
        self.stop_total = stop_total;
    }

    pub fn run(&mut self, iterations: usize) {
        self.iterate(true);
        for _ in 1..iterations.max(1) {
            self.iterate(false);
        }
    }

    /// 对每个词形给出最优分析。
    pub fn best(&self) -> Vec<(&str, f64, Option<&Analysis>)> {
        self.words
            .iter()
            .zip(&self.posts)
            .map(|((w, c, analyses), posts)| {
                let best = analyses
                    .iter()
                    .zip(posts)
                    .map(|(a, sp)| (self.score(a, *c, self.cells_of(w), *sp, false), a))
                    .max_by(|x, y| x.0.partial_cmp(&y.0).unwrap_or(std::cmp::Ordering::Equal))
                    .map(|(_, a)| a);
                (w.as_str(), *c, best)
            })
            .collect()
    }

    pub fn grammar(&self) -> &Grammar {
        self.grammar
    }

    /// 导出运行时词干词典：被 ≥2 个词形复用的词干，以及有分写范式证据的名词。
    ///
    /// 行格式：词干 \t 类别(V/N/A) \t 范式规模 \t 连接元音使用率(0–100)。
    pub fn export_lexicon(&self) -> Vec<u8> {
        let mut out = String::new();
        let mut seen: HashMap<&str, ()> = HashMap::new();
        for e in self.stems.values() {
            if e.types < 1.5 {
                continue;
            }
            let kind = match e.kind() {
                StemKind::Verb => 'V',
                StemKind::Nominal => 'N',
                _ => 'A',
            };
            let connect = if e.connect_slots > 0.0 {
                (100.0 * e.connect_used / e.connect_slots).round() as u32
            } else {
                0
            };
            out.push_str(&format!(
                "{}\t{}\t{:.0}\t{}\n",
                e.stem, kind, e.types, connect
            ));
            seen.insert(e.stem.as_str(), ());
        }
        for (w, _, _) in &self.words {
            if seen.contains_key(w.as_str()) {
                continue;
            }
            if self.cells_of(w) >= 2.0 {
                out.push_str(&format!("{}\tN\t1\t0\n", w));
            }
        }
        out.into_bytes()
    }

    /// 调试：返回某词形各分析的描述、当前得分与后验。
    pub fn explain(&self, word: &str) -> Vec<(String, f64, f64)> {
        let Some(&i) = self.word_index.get(word) else {
            return Vec::new();
        };
        let (_, count, analyses) = &self.words[i];
        analyses
            .iter()
            .zip(&self.posts[i])
            .map(|(a, p)| {
                (
                    a.describe(self.grammar),
                    self.score(a, *count, self.cells_of(word), *p, false),
                    *p,
                )
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn g() -> Grammar {
        Grammar::embedded()
    }

    fn has(g: &Grammar, word: &str, desc: &str) -> bool {
        g.analyze(word).iter().any(|a| a.describe(g) == desc)
    }

    #[test]
    fn loads_embedded_table() {
        let g = g();
        assert!(g.rules().len() > 200);
    }

    #[test]
    fn perfect_participle_with_connecting_vowel() {
        let g = g();
        // ᠪᠣᠯᠤᠭᠰᠠᠨ = ᠪᠣᠯ + ᠤ + ᠭᠰᠠᠨ
        assert!(has(&g, "ᠪᠣᠯᠤᠭᠰᠠᠨ", "ᠪᠣᠯ+V+ptcp_gsan"));
        // ᠶᠠᠪᠤᠭᠰᠠᠨ = ᠶᠠᠪᠤ + ᠭᠰᠠᠨ
        assert!(has(&g, "ᠶᠠᠪᠤᠭᠰᠠᠨ", "ᠶᠠᠪᠤ+ptcp_gsan"));
    }

    #[test]
    fn causative_then_converb_chain() {
        let g = g();
        // ᠶᠠᠪᠤᠭᠤᠯᠵᠤ = ᠶᠠᠪᠤ + ᠭᠤᠯ + ᠵᠤ
        assert!(has(&g, "ᠶᠠᠪᠤᠭᠤᠯᠵᠤ", "ᠶᠠᠪᠤ+caus_gul+cvb_ju"));
    }

    #[test]
    fn harmony_blocks_wrong_gender() {
        let g = g();
        assert!(!has(&g, "ᠶᠠᠪᠤᠭᠰᠡᠨ", "ᠶᠠᠪᠤ+ptcp_gsen"));
        assert!(!g
            .analyze("ᠶᠠᠪᠤᠭᠰᠡᠨ")
            .iter()
            .any(|a| a.chain.iter().any(|s| g.rule(s.rule).id == "ptcp_gsan")));
    }

    #[test]
    fn continuation_blocks_finite_before_case() {
        let g = g();
        let descs: Vec<String> = g
            .analyze("ᠶᠠᠪᠤᠪᠠᠯ")
            .iter()
            .map(|a| a.describe(&g))
            .collect();
        assert!(descs.iter().any(|d| d == "ᠶᠠᠪᠤ+cvb_bal"), "{descs:?}");
        assert!(!descs.iter().any(|d| d.contains("fin_ba+")), "{descs:?}");
    }

    #[test]
    fn ski_resets_harmony_to_front() {
        let g = g();
        assert!(has(&g, "ᠵᠠᠶᠢᠯᠠᠰᠬᠢᠵᠦ", "ᠵᠠᠶᠢᠯᠠ+asp_ski+cvb_ju"));
        assert!(!has(&g, "ᠵᠠᠶᠢᠯᠠᠰᠬᠢᠵᠤ", "ᠵᠠᠶᠢᠯᠠ+asp_ski+cvb_ju"));
    }

    #[test]
    fn dropped_n_variant() {
        let g = g();
        assert!(has(&g, "ᠬᠥᠮᠦᠰ", "ᠬᠥᠮᠦᠨ+(-n)+pl_s"));
        assert!(has(&g, "ᠮᠣᠷᠢᠲᠠᠢ", "ᠮᠣᠷᠢᠨ+(-n)+dnn_tai"));
    }

    #[test]
    fn allomorph_conditions_enforced() {
        let g = g();
        assert!(!has(&g, "ᠪᠣᠯᠤᠨᠠ", "ᠪᠣᠯᠤ+dnv_la"));
        assert!(has(&g, "ᠪᠣᠯᠤᠨᠠ", "ᠪᠣᠯ+V+fin_na"));
        assert!(!has(&g, "ᠶᠠᠪᠤᠴᠤ", "ᠶᠠᠪᠤ+cvb_cu"));
        assert!(has(&g, "ᠠᠪᠴᠤ", "ᠠᠪ+cvb_cu"));
    }

    #[test]
    fn connect_vowel_restricted_by_stem_final() {
        let g = g();
        assert!(has(&g, "ᠠᠪᠤᠪᠠ", "ᠠᠪ+V+fin_ba"));
        assert!(!has(&g, "ᠭᠠᠷᠤᠪᠠ", "ᠭᠠᠷ+V+fin_ba"));
        assert!(!has(&g, "ᠪᠣᠯᠤᠳᠠᠭ", "ᠪᠣᠯ+V+ptcp_dag"));
        assert!(has(&g, "ᠪᠣᠯᠳᠠᠭ", "ᠪᠣᠯ+ptcp_dag"));
    }

    #[test]
    fn ranked_analysis_picks_known_stem() {
        let g = g();
        let lex = Lexicon::embedded();
        assert!(lex.len() > 10000);
        let best = |w: &str| g.analyze_ranked(w, &lex)[0].analysis.describe(&g);
        assert_eq!(best("ᠪᠣᠯᠤᠭᠰᠠᠨ"), "ᠪᠣᠯ+V+ptcp_gsan");
        assert_eq!(best("ᠪᠠᠶᠢᠨᠠ"), "ᠪᠠᠶᠢ+fin_na");
        assert_eq!(best("ᠠᠵᠢᠯᠯᠠᠬᠤ"), "ᠠᠵᠢᠯᠯᠠ+ptcp_qu");
        assert_eq!(best("ᠬᠥᠮᠦᠰ"), "ᠬᠥᠮᠦᠨ+(-n)+pl_s");
        assert!(g.accepts("ᠶᠠᠪᠤᠭᠰᠠᠨ", &lex));
        assert!(!g.accepts("ᠶᠠᠪᠤᠭᠰᠡᠨ", &lex));
        assert!(!g.accepts("ᠤᠯᠡᠠ", &lex));
    }

    #[test]
    fn denominal_verb_chain() {
        let g = g();
        // ᠠᠵᠢᠯᠯᠠᠬᠤ = ᠠᠵᠢᠯ + ᠯᠠ + ᠬᠤ
        assert!(has(&g, "ᠠᠵᠢᠯᠯᠠᠬᠤ", "ᠠᠵᠢᠯ+dnv_la+ptcp_qu"));
    }

    #[test]
    fn inducer_prefers_reused_stem() {
        let g = g();
        let mut ind = Inducer::new(&g);
        for (w, c) in [
            ("ᠶᠠᠪᠤᠬᠤ", 50.0),
            ("ᠶᠠᠪᠤᠵᠤ", 40.0),
            ("ᠶᠠᠪᠤᠭᠰᠠᠨ", 30.0),
            ("ᠶᠠᠪᠤᠨᠠ", 20.0),
            ("ᠶᠠᠪᠤᠭᠠᠳ", 10.0),
        ] {
            ind.add_word(w, c);
        }
        ind.run(4);
        let best = ind.best();
        for (w, _, a) in best {
            let a = a.expect("有分析");
            assert_eq!(a.stem, "ᠶᠠᠪᠤ", "{w}: {}", a.describe(&g));
        }
        let e = ind.stems.get("ᠶᠠᠪᠤ").unwrap();
        assert_eq!(e.kind(), StemKind::Verb);
    }
}
