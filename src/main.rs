#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use mn_orthography::encoding;
use mn_orthography::metrics::{
    finalize_ocr_rates, predictions_from_texts, read_gold_jsonl, read_predictions,
    score_lexnorm_by_slice, score_ocr_page, to_multilexnorm_tsv, OcrCounts,
};
use mn_orthography::model::{Engine, EngineMode};
use mn_orthography::morph::{Grammar, Inducer, StemKind};
use mn_orthography::robust::{FixOptions, SeparatorPolicy, SpellMode};
use mn_orthography::rules::standard_iy;
use mn_orthography::table::{
    build_classes_from_files, fold_u_to_o, is_ou_group, score_std_rate, standardize_files,
    StandardTableFile,
};
use mn_orthography::translit::tr;

#[derive(Parser, Debug)]
#[command(
    name = "mn-orthography",
    version,
    about = "传统蒙古文文本修复、正字法规范化、形态分析、词法核验与输入预测工具"
)]
struct Cli {
    /// 指定自定义 MNOR 压缩模型路径（默认使用内置模型）。
    #[arg(long, global = true)]
    model: Option<PathBuf>,

    /// 指定自定义拼写候选重排模型路径（`MNSR` 格式，默认使用内置模型）。
    #[arg(long, global = true)]
    spell_ranker: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// 对文本、标准输入或 JSONL 文件执行保持字形一致的正字法恢复。
    Correct {
        /// 直接传入蒙古文字符串（留空时从标准输入读取）。
        #[arg(short, long)]
        text: Option<String>,

        /// 待处理的 JSONL 文件路径（读写 `--field` 指定字段）。
        #[arg(short, long)]
        input: Option<PathBuf>,

        /// 输出文件路径（留空时写至标准输出）。
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// 处理 JSONL 文件时读写的目标字段名。
        #[arg(long, default_value = "text")]
        field: String,

        /// 选择正字法推理模式。
        #[arg(long, value_enum, default_value_t = EngineMode::Hybrid)]
        mode: EngineMode,

        /// 同步规范可见的格附加成分音变形式（如 `ᠭᠠᠵᠠᠷ ᠳᠤ -> ᠭᠠᠵᠠᠷ ᠲᠤ`、`ᠦᠨᠳᠦᠰᠦᠨ ᠤᠨ -> ᠦᠨᠳᠦᠰᠦᠨ ᠦ`）。
        #[arg(long)]
        grammar: bool,

        /// 输出逐词修改位置、同形类别与判定来源的 JSON 明细。
        #[arg(long)]
        detailed: bool,
    },

    /// 文本修复：编码转换、控制符清理、附加成分分隔符统一、同形码位恢复与拼写纠错。
    Fix {
        /// 直接传入文本（留空时按行从标准输入读取）。
        #[arg(short, long)]
        text: Option<String>,

        /// 待处理的 JSONL 文件路径（读写 `--field` 指定字段）。
        #[arg(short, long)]
        input: Option<PathBuf>,

        /// 输出文件路径（留空时写至标准输出）。
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// 处理 JSONL 文件时读写的目标字段名。
        #[arg(long, default_value = "text")]
        field: String,

        /// 选择正字法推理模式。
        #[arg(long, value_enum, default_value_t = EngineMode::Hybrid)]
        mode: EngineMode,

        /// 附加成分分隔符策略：`standard` 按 GB/T 25914-2023 统一为 NNBSP/MVS，`keep` 保留原码位。
        #[arg(long, value_enum, default_value_t = SeparatorArg::Standard)]
        separators: SeparatorArg,

        /// 拼写纠错模式：`auto` 自动替换高置信候选，`suggest` 保留原词并列出建议，`off` 关闭。
        #[arg(long, value_enum, default_value_t = SpellArg::Auto)]
        spelling: SpellArg,

        /// 拼写自动替换的后验概率阈值（0–1）。
        #[arg(long, default_value_t = 0.80)]
        min_confidence: f64,

        /// 启发式打分中原词保留项的对数先验权重，数值越大越倾向保留原词。
        #[arg(long, default_value_t = mn_orthography::robust::DEFAULT_KEEP_PRIOR)]
        keep_prior: f64,

        /// 同步规范可见的格附加成分音变形式。
        #[arg(long)]
        grammar: bool,

        /// 启用辅音同形归并（`t/d`、`q/g`）字形编码模式。
        #[arg(long)]
        glyph: bool,

        /// 保留输入原有的蒙科立 PUA 编码。
        #[arg(long)]
        keep_encoding: bool,

        /// 保留输入原有的传输与字形控制符。
        #[arg(long)]
        keep_invisible: bool,

        /// 保留输入原有的同形码位。
        #[arg(long)]
        keep_lookalike: bool,

        /// 输出包含逐级修改记录与拼写候选概率的 JSON 报告。
        #[arg(long)]
        detailed: bool,
    },

    /// 编码检测与转换：蒙科立 PUA、MW 惯例 Unicode、名义 Unicode 互转。
    Encode {
        /// 待转换的文本（留空时按行从标准输入读取）。
        #[arg(short, long)]
        text: Option<String>,

        /// 目标编码形态。
        #[arg(long, value_enum, default_value_t = EncodeTarget::Unicode)]
        to: EncodeTarget,

        /// 仅输出检测到的编码名称（`unicode` / `menksoft` / `mixed`）。
        #[arg(long)]
        detect: bool,
    },

    /// 枚举词形的合法词干与词缀链切分并按得分排序。
    Morph {
        /// 待分析的词形。
        words: Vec<String>,

        /// 输出 JSON 格式。
        #[arg(long)]
        json: bool,
    },

    /// 生成字形编辑与形态过滤纠错候选。
    #[command(hide = true)]
    MorphCandidates {
        words: Vec<String>,
        #[arg(long, default_value_t = 2.0)]
        max_cost: f64,
        #[arg(long, default_value_t = 10)]
        top: usize,
    },

    /// 在词形频表上用期望最大化推断词干词典。
    #[command(hide = true)]
    MorphInduce {
        /// 词形频表路径。
        #[arg(short, long)]
        counts: PathBuf,

        /// 输出目录。
        #[arg(short, long)]
        out: PathBuf,

        /// 迭代轮数。
        #[arg(long, default_value_t = 6)]
        iters: usize,

        /// 参与归纳的最低词次。
        #[arg(long, default_value_t = 3)]
        min_count: u32,

        /// 关闭西里尔核实词干先验。
        #[arg(long)]
        no_prior: bool,

        /// 输出指定词形的切分得分与后验。
        #[arg(long)]
        explain: Vec<String>,

        /// 导出压缩 TSV 词干词典的路径。
        #[arg(long)]
        lexicon_out: Option<PathBuf>,
    },

    /// 导出拼写候选重排训练特征（输入 JSONL 每行含 `prev`、`word`、`next`、`gold`）。
    #[command(hide = true)]
    SpellFeatures {
        /// 输入 JSONL 路径。
        #[arg(short, long)]
        input: PathBuf,

        /// 输出 TSV 路径（列：组号、标签、原词标记、特征）。
        #[arg(short, long)]
        out: PathBuf,
    },

    /// 对文本执行词干/后缀切分、阴阳和谐检查与同形词诊断。
    Check {
        /// 待核验的蒙古文字符串（留空时从标准输入读取）。
        #[arg(short, long)]
        text: Option<String>,

        /// 仅输出存在正字法差异或词干待登录的词条。
        #[arg(long)]
        issues_only: bool,
    },

    /// 形式约束语法检查与铁律修复：格变体、重复格堆叠、否定接续与动词配价代数。
    Grammar {
        /// 待检查的蒙古文字符串（留空时从标准输入读取）。
        #[arg(short, long)]
        text: Option<String>,

        /// 待处理的 JSONL 文件路径（读取 `--field` 指定字段）。
        #[arg(short, long)]
        input: Option<PathBuf>,

        /// 输出文件路径（留空时写至标准输出）。
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// 处理 JSONL 文件时的目标字段名。
        #[arg(long, default_value = "text")]
        field: String,

        /// 直接输出应用语法铁律修复后的纯文本。
        #[arg(long)]
        fix: bool,

        /// 仅输出检出语法问题的条目。
        #[arg(long)]
        issues_only: bool,
    },

    /// 生成同形容错词干补全、和谐格词缀补全与语境下词预测。
    Predict {
        /// 当前输入的蒙古文前缀（可带尾随 MVS/NNBSP，配合 `--context` 时可为空串）。
        #[arg(short, long, default_value = "")]
        prefix: String,

        /// 前文蒙古文语境字符串。
        #[arg(short, long)]
        context: Option<String>,

        /// 返回的候选数量上限。
        #[arg(short = 'k', long, default_value_t = 10)]
        top_k: usize,
    },

    /// 将传统蒙古文码位转换为可区分同形字母的可见拉丁转写。
    Translit {
        /// 待转写的文本字符串（留空时从标准输入读取）。
        #[arg(short, long)]
        text: Option<String>,
    },

    /// 从 JSONL 语料统计构建 o/u 与 ö/ü 等价类标准写法表。
    Classes {
        #[arg(long, required = true, num_args = 1..)]
        text: Vec<PathBuf>,

        #[arg(long)]
        out: PathBuf,

        #[arg(long, default_value_t = 20)]
        min_count: u64,

        #[arg(long, default_value_t = 0.95)]
        share: f64,
    },

    /// 按标准写法表批量正则化 JSONL 文档，同时生成 SHA256SUMS 与 report.json。
    Standardize {
        #[arg(long)]
        standard: PathBuf,

        #[arg(long, required = true, num_args = 1..)]
        src: Vec<String>,

        #[arg(long)]
        out_dir: PathBuf,
    },

    /// 基于标准写法表统计 JSONL 文本的同形异码率。
    StdRate {
        #[arg(long)]
        standard: PathBuf,

        /// 输入规格，格式为 `名称=路径:字段名`。
        #[arg(long, required = true, num_args = 1..)]
        text: Vec<String>,
    },

    /// 基于参考文本对齐统计整页 OCR 输出的同形异码率。
    OcrRate {
        #[arg(long)]
        pages: PathBuf,

        /// 预测文件规格，格式为 `名称=路径`。
        #[arg(long, required = true, num_args = 1..)]
        pred: Vec<String>,
    },

    /// MultiLexNorm 格式基准集导出、预测与评分。
    Lexnorm {
        #[command(subcommand)]
        sub: LexnormSub,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum LexnormMethod {
    Raw,
    Table,
    Laws,
    Lgbm,
    Hybrid,
}

#[derive(Subcommand, Debug)]
enum LexnormSub {
    /// 将基准 JSONL 导出为 MultiLexNorm `raw<TAB>norm` TSV 格式。
    Tsv {
        #[arg(long)]
        gold: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// 在基准 JSONL 上生成逐单元预测文件 `{id, pred}`。
    Predict {
        #[arg(long)]
        gold: PathBuf,
        #[arg(long, value_enum, default_value_t = LexnormMethod::Hybrid)]
        method: LexnormMethod,
        #[arg(long)]
        standard: Option<PathBuf>,
        #[arg(long)]
        out: PathBuf,
    },
    /// 评估一个或多个预测文件（`名称=路径`）在基准 JSONL 上的各项指标。
    Score {
        #[arg(long)]
        gold: PathBuf,
        #[arg(long, required = true, num_args = 1..)]
        pred: Vec<String>,
    },
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum SeparatorArg {
    Standard,
    Keep,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum SpellArg {
    Off,
    Suggest,
    Auto,
}

#[derive(Clone, Copy, Debug, ValueEnum)]
enum EncodeTarget {
    /// 蒙古文 Unicode（附加成分连接沿用 MVS）。
    Unicode,
    /// 名义 Unicode（去除显现层 FVS）。
    Nominal,
    /// 蒙科立 PUA 字形编码。
    Menksoft,
}

fn load_engine(custom_path: Option<&Path>, mode: EngineMode) -> io::Result<Engine> {
    match custom_path {
        Some(p) => {
            let bytes = fs::read(p)?;
            Engine::from_gzip_bytes(&bytes, mode)
        }
        None => Engine::embedded_with_mode(mode),
    }
}

fn json_string<T: serde::Serialize>(v: &T) -> io::Result<String> {
    serde_json::to_string(v).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn json_value<T: serde::Serialize>(v: &T) -> io::Result<serde_json::Value> {
    serde_json::to_value(v).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
}

fn read_input_or_stdin(opt: Option<String>) -> io::Result<String> {
    match opt {
        Some(s) => Ok(s),
        None => {
            let mut buf = String::new();
            io::stdin().read_to_string(&mut buf)?;
            Ok(buf)
        }
    }
}

fn run(cli: Cli) -> io::Result<()> {
    let model_path = cli.model.as_deref();
    let ranker_path = cli.spell_ranker.clone();
    let load_engine = |path: Option<&Path>, mode: EngineMode| -> io::Result<Engine> {
        let mut engine = load_engine(path, mode)?;
        if let Some(rp) = &ranker_path {
            engine.load_spell_ranker(&fs::read(rp)?)?;
        }
        Ok(engine)
    };

    match cli.command {
        Commands::Correct {
            text,
            input,
            out,
            field,
            mode,
            grammar,
            detailed,
        } => {
            let engine = load_engine(model_path, mode)?;
            let same_rendering = !grammar;
            let mut writer: Box<dyn Write> = match out {
                Some(p) => Box::new(BufWriter::new(File::create(p)?)),
                None => Box::new(BufWriter::new(io::stdout())),
            };

            if let Some(in_path) = input {
                let reader = BufReader::new(File::open(in_path)?);
                for line in reader.lines() {
                    let line = line?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let mut row: serde_json::Value = serde_json::from_str(&line)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    if let Some(src_txt) =
                        row.get(&field).and_then(|v| v.as_str()).map(str::to_string)
                    {
                        let (fixed, edits) =
                            engine.correct_text_with_options(&src_txt, false, same_rendering);
                        row[&field] = serde_json::Value::String(fixed);
                        if detailed {
                            row["edits"] = serde_json::to_value(edits)
                                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                        }
                    }
                    writeln!(
                        writer,
                        "{}",
                        serde_json::to_string(&row)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    )?;
                }
            } else {
                let raw = read_input_or_stdin(text)?;
                let (fixed, edits) = engine.correct_text_with_options(&raw, false, same_rendering);
                if detailed {
                    let payload = serde_json::json!({
                        "text": fixed,
                        "edits": edits,
                    });
                    writeln!(
                        writer,
                        "{}",
                        serde_json::to_string(&payload)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    )?;
                } else {
                    write!(writer, "{fixed}")?;
                    if !fixed.ends_with('\n') {
                        writeln!(writer)?;
                    }
                }
            }
            writer.flush()?;
        }

        Commands::Fix {
            text,
            input,
            out,
            field,
            mode,
            separators,
            spelling,
            min_confidence,
            keep_prior,
            grammar,
            glyph,
            keep_encoding,
            keep_invisible,
            keep_lookalike,
            detailed,
        } => {
            let engine = load_engine(model_path, mode)?;
            let opts = FixOptions {
                encoding: !keep_encoding,
                invisible: !keep_invisible,
                separators: match separators {
                    SeparatorArg::Standard => SeparatorPolicy::Standard,
                    SeparatorArg::Keep => SeparatorPolicy::Keep,
                },
                lookalike: !keep_lookalike,
                grammar,
                glyph_mode: glyph,
                spelling: match spelling {
                    SpellArg::Off => SpellMode::Off,
                    SpellArg::Suggest => SpellMode::Suggest,
                    SpellArg::Auto => SpellMode::Auto,
                },
                min_confidence,
                keep_prior,
            };
            let mut writer: Box<dyn Write> = match out {
                Some(p) => Box::new(BufWriter::new(File::create(p)?)),
                None => Box::new(BufWriter::new(io::stdout())),
            };
            if let Some(in_path) = input {
                let reader = BufReader::new(File::open(in_path)?);
                for line in reader.lines() {
                    let line = line?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let mut row: serde_json::Value = serde_json::from_str(&line)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    if let Some(src_txt) =
                        row.get(&field).and_then(|v| v.as_str()).map(str::to_string)
                    {
                        let report = engine.fix_text(&src_txt, &opts);
                        row[&field] = serde_json::Value::String(report.text.clone());
                        if detailed {
                            row["fix"] = json_value(&report)?;
                        }
                    }
                    writeln!(writer, "{}", json_string(&row)?)?;
                }
            } else {
                let lines: Vec<String> = match text {
                    Some(t) => vec![t],
                    None => io::stdin().lock().lines().collect::<io::Result<_>>()?,
                };
                for line in lines {
                    let report = engine.fix_text(&line, &opts);
                    if detailed {
                        writeln!(writer, "{}", json_string(&report)?)?;
                    } else {
                        writeln!(writer, "{}", report.text)?;
                    }
                }
            }
            writer.flush()?;
        }

        Commands::Encode { text, to, detect } => {
            let lines: Vec<String> = match text {
                Some(t) => vec![t],
                None => io::stdin().lock().lines().collect::<io::Result<_>>()?,
            };
            let mut stdout = BufWriter::new(io::stdout().lock());
            for line in lines {
                if detect {
                    let name = match encoding::detect_encoding(&line) {
                        encoding::Encoding::Unicode => "unicode",
                        encoding::Encoding::Menksoft => "menksoft",
                        encoding::Encoding::Mixed => "mixed",
                    };
                    writeln!(stdout, "{name}")?;
                    continue;
                }
                let converted = match to {
                    EncodeTarget::Unicode => encoding::normalize_to_unicode(&line),
                    EncodeTarget::Nominal => encoding::normalize_to_nominal_unicode(&line),
                    EncodeTarget::Menksoft => encoding::convert_unicode_to_menksoft(
                        &encoding::normalize_to_unicode(&line),
                    ),
                };
                writeln!(stdout, "{converted}")?;
            }
            stdout.flush()?;
        }

        Commands::Morph { words, json } => {
            let engine = load_engine(model_path, EngineMode::Hybrid)?;
            let (g, lex) = engine.morph();
            let mut all = Vec::new();
            for w in &words {
                let ranked = g.analyze_ranked(w, lex);
                if json {
                    let items: Vec<serde_json::Value> = ranked
                        .iter()
                        .map(|r| {
                            serde_json::json!({
                                "stem": r.analysis.stem,
                                "score": r.score,
                                "stem_known": r.stem_known,
                                "chain": r.analysis.chain.iter().map(|s| {
                                    let rule = g.rule(s.rule);
                                    serde_json::json!({
                                        "id": rule.id,
                                        "category": rule.category.name(),
                                        "connect_vowel": s.connect_vowel,
                                        "glued": s.glued,
                                        "n_restored": s.n_restored,
                                        "start": s.start,
                                    })
                                }).collect::<Vec<_>>(),
                            })
                        })
                        .collect();
                    all.push(serde_json::json!({"word": w, "accepted": g.accepts(w, lex), "analyses": items}));
                } else {
                    println!(
                        "{w}\t{}",
                        if g.accepts(w, lex) {
                            "accepted"
                        } else {
                            "rejected"
                        }
                    );
                    for r in &ranked {
                        println!(
                            "  {:7.2} {} {}",
                            r.score,
                            if r.stem_known { "*" } else { " " },
                            r.analysis.describe(g)
                        );
                    }
                }
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&all)?);
            }
        }
        Commands::MorphCandidates {
            words,
            max_cost,
            top,
        } => {
            let engine = load_engine(model_path, EngineMode::Hybrid)?;
            let (g, lex) = engine.morph();
            for w in &words {
                let t0 = std::time::Instant::now();
                let cands = g.candidates(w, lex, max_cost, top);
                println!(
                    "{w}\t{}\t{:.1}ms",
                    if g.accepts(w, lex) {
                        "accepted"
                    } else {
                        "rejected"
                    },
                    t0.elapsed().as_secs_f64() * 1000.0
                );
                for c in cands {
                    println!(
                        "  {}\tcost={:.1}\tscore={:.2}\t{}",
                        c.word,
                        c.cost,
                        c.analysis.score,
                        c.analysis.analysis.describe(g)
                    );
                }
            }
        }
        Commands::MorphInduce {
            counts,
            out,
            iters,
            min_count,
            no_prior,
            explain,
            lexicon_out,
        } => {
            let g = Grammar::embedded();
            let mut ind = Inducer::new(&g);
            if !no_prior {
                let engine = load_engine(model_path, EngineMode::Hybrid)?;
                let (mut nv, mut nn) = (0usize, 0usize);
                for r in engine.verified_verb_roots() {
                    ind.add_prior(r, StemKind::Verb);
                    nv += 1;
                }
                for w in engine.verified_words() {
                    if !(w.ends_with("ᠬᠤ") || w.ends_with("ᠬᠦ")) {
                        ind.add_prior(w, StemKind::Nominal);
                        nn += 1;
                    }
                }
                eprintln!("先验：动词干 {nv}，名词 {nn}");
            }
            let reader = BufReader::new(File::open(&counts)?);
            let mut n_words = 0usize;
            for line in reader.lines() {
                let line = line?;
                let mut it = line.split('\t');
                let (Some(w), Some(c)) = (it.next(), it.next()) else {
                    continue;
                };
                let c: u32 = c.trim().parse().unwrap_or(0);
                let n_cells: f64 = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(0.0);
                let cell_weight: f64 = it.next().and_then(|x| x.trim().parse().ok()).unwrap_or(0.0);
                if c < min_count || w.is_empty() {
                    continue;
                }
                // 统一词尾 `ᠶ/ᠢ` 写法并跳过独立成词元的分写词缀。
                let w = standard_iy(w);
                if g.is_detached_form(&w) {
                    continue;
                }
                ind.add_word(&w, c as f64);
                ind.add_cells(&w, n_cells, cell_weight);
                n_words += 1;
            }
            eprintln!("词形 {n_words}，迭代 {iters} 轮");
            let t0 = std::time::Instant::now();
            ind.run(iters);
            eprintln!(
                "归纳完成，用时 {:.1}s，词干 {}",
                t0.elapsed().as_secs_f64(),
                ind.stems.len()
            );
            for w in &explain {
                eprintln!("{w}");
                for (d, s, p) in ind.explain(w) {
                    let stem = d.split('+').next().unwrap_or("");
                    let types = ind.stems.get(stem).map(|e| e.types).unwrap_or(0.0);
                    eprintln!("  {d:40} score={s:8.2} post={p:.3} stem_types={types:.2}");
                }
            }
            fs::create_dir_all(&out)?;
            if let Some(path) = &lexicon_out {
                let bytes = ind.export_lexicon();
                let mut enc =
                    flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::best());
                enc.write_all(&bytes)?;
                let gz = enc.finish()?;
                fs::write(path, &gz)?;
                eprintln!(
                    "词干词典 {} 字节（压缩后 {}）→ {}",
                    bytes.len(),
                    gz.len(),
                    path.display()
                );
            }
            let mut ws = BufWriter::new(File::create(out.join("stems.tsv"))?);
            writeln!(
                ws,
                "stem\tkind\tweight\ttypes\tverb\tnominal\tbare\tconnect_used\tconnect_slots"
            )?;
            let mut entries: Vec<_> = ind.stems.values().collect();
            entries.sort_by(|a, b| {
                b.types
                    .partial_cmp(&a.types)
                    .unwrap_or(std::cmp::Ordering::Equal)
            });
            for e in entries {
                if e.types < 0.5 {
                    continue;
                }
                writeln!(
                    ws,
                    "{}\t{:?}\t{:.1}\t{:.2}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}",
                    e.stem,
                    e.kind(),
                    e.weight,
                    e.types,
                    e.verb_weight,
                    e.nominal_weight,
                    e.bare_weight,
                    e.connect_used,
                    e.connect_slots
                )?;
            }
            // 列：词形、词干、词次、分段（规则:起点:标记，标记 V=连接元音 G=连写 N=还原词干末n）、可读描述
            let mut wseg = BufWriter::new(File::create(out.join("segmentations.tsv"))?);
            let mut wun = BufWriter::new(File::create(out.join("unexplained.tsv"))?);
            let seg_str = |a: &mn_orthography::morph::Analysis| {
                a.chain
                    .iter()
                    .map(|sg| {
                        let mut flags = String::new();
                        if sg.connect_vowel {
                            flags.push('V');
                        }
                        if sg.glued {
                            flags.push('G');
                        }
                        if sg.n_restored {
                            flags.push('N');
                        }
                        format!("{}:{}:{}", g.rule(sg.rule).id, sg.start, flags)
                    })
                    .collect::<Vec<_>>()
                    .join(";")
            };
            let (
                mut tok_total,
                mut tok_chain,
                mut tok_known_bare,
                mut tok_nominal,
                mut tok_unexplained,
            ) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for (w, c, best) in ind.best() {
                tok_total += c;
                match best {
                    Some(a) if !a.chain.is_empty() => {
                        tok_chain += c;
                        writeln!(
                            wseg,
                            "{w}\t{}\t{c}\t{}\t{}",
                            a.stem,
                            seg_str(a),
                            a.describe(&g)
                        )?;
                    }
                    Some(a) => {
                        // 裸词：词干被其他词形复用（绑定范式）或接过 ≥2 种分写词缀（分写范式）视为已解释。
                        let reused = ind
                            .stems
                            .get(&a.stem)
                            .map(|e| e.types > 1.5)
                            .unwrap_or(false);
                        if reused {
                            tok_known_bare += c;
                        } else if ind.cells_of(w) >= 2.0 {
                            tok_nominal += c;
                        } else {
                            tok_unexplained += c;
                            writeln!(wun, "{w}\t{c}")?;
                        }
                        writeln!(wseg, "{w}\t{}\t{c}\t\t{}", a.stem, a.describe(&g))?;
                    }
                    None => {
                        tok_unexplained += c;
                        writeln!(wun, "{w}\t{c}")?;
                    }
                }
            }
            eprintln!(
                "覆盖：词干+词缀 {:.1}%，复用裸词干 {:.1}%，仅分写范式名词 {:.1}%，未解释 {:.1}%（按词次）",
                100.0 * tok_chain / tok_total,
                100.0 * tok_known_bare / tok_total,
                100.0 * tok_nominal / tok_total,
                100.0 * tok_unexplained / tok_total
            );
        }
        Commands::SpellFeatures { input, out } => {
            let engine = load_engine(model_path, EngineMode::Hybrid)?;
            let reader = BufReader::new(File::open(input)?);
            let mut w = BufWriter::new(File::create(out)?);
            let (mut groups, mut covered, mut tokens) = (0usize, 0usize, 0usize);
            for line in reader.lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let row: serde_json::Value = serde_json::from_str(&line)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                let get = |k: &str| {
                    row.get(k)
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string()
                };
                let (prev, word, next, gold) = (get("prev"), get("word"), get("next"), get("gold"));
                tokens += 1;
                if !engine.needs_spelling(&word) {
                    continue;
                }
                let hyps = engine.spell_hypotheses(
                    &word,
                    &prev,
                    &next,
                    mn_orthography::robust::DEFAULT_KEEP_PRIOR,
                );
                if hyps.len() < 2 {
                    continue;
                }
                if hyps.iter().any(|h| h.word == gold) {
                    covered += 1;
                }
                for h in &hyps {
                    let label = (h.word == gold) as u8;
                    let feats: Vec<String> = h.features.iter().map(|v| format!("{v:.6}")).collect();
                    writeln!(
                        w,
                        "{groups}\t{label}\t{}\t{}",
                        h.is_keep as u8,
                        feats.join("\t")
                    )?;
                }
                groups += 1;
            }
            w.flush()?;
            eprintln!("tokens={tokens} groups={groups} gold_covered={covered}");
        }

        Commands::Check { text, issues_only } => {
            let engine = load_engine(model_path, EngineMode::Hybrid)?;
            let raw = read_input_or_stdin(text)?;
            let checks = engine.check_text(&raw);
            let filtered: Vec<_> = if issues_only {
                checks
                    .into_iter()
                    .filter(|c| {
                        matches!(
                            c.status,
                            mn_orthography::CheckStatus::OrthographicMismatch
                                | mn_orthography::CheckStatus::UnlistedStem
                        )
                    })
                    .collect()
            } else {
                checks
            };
            writeln!(
                io::stdout(),
                "{}",
                serde_json::to_string_pretty(&filtered)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            )?;
        }

        Commands::Grammar {
            text,
            input,
            out,
            field,
            fix,
            issues_only,
        } => {
            let engine = load_engine(model_path, EngineMode::Hybrid)?;
            let mut stdout: Box<dyn Write> = match out {
                Some(p) => Box::new(BufWriter::new(File::create(p)?)),
                None => Box::new(BufWriter::new(io::stdout().lock())),
            };
            if let Some(in_path) = input {
                let reader = BufReader::new(File::open(in_path)?);
                for (li, line) in reader.lines().enumerate() {
                    let line = line?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let mut row: serde_json::Value = serde_json::from_str(&line)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    let raw = row
                        .get(&field)
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    let rep = engine.analyze_grammar(&raw);
                    if fix {
                        row[&field] = serde_json::Value::String(rep.fixed_text);
                        writeln!(stdout, "{}", json_string(&row)?)?;
                    } else if !issues_only || !rep.issues.is_empty() {
                        let out_obj = serde_json::json!({
                            "line": li,
                            "fixed_text": rep.fixed_text,
                            "issues": json_value(&rep.issues)?,
                        });
                        writeln!(stdout, "{}", json_string(&out_obj)?)?;
                    }
                }
            } else {
                let raw = read_input_or_stdin(text)?;
                let rep = engine.analyze_grammar(&raw);
                if fix {
                    write!(stdout, "{}", rep.fixed_text)?;
                    if !raw.ends_with('\n') {
                        writeln!(stdout)?;
                    }
                } else if issues_only {
                    writeln!(
                        stdout,
                        "{}",
                        serde_json::to_string_pretty(&rep.issues)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    )?;
                } else {
                    writeln!(
                        stdout,
                        "{}",
                        serde_json::to_string_pretty(&rep)
                            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
                    )?;
                }
            }
            stdout.flush()?;
        }

        Commands::Predict {
            prefix,
            context,
            top_k,
        } => {
            let engine = load_engine(model_path, EngineMode::Hybrid)?;
            let items = engine.predict(&prefix, context.as_deref(), top_k);
            writeln!(
                io::stdout(),
                "{}",
                serde_json::to_string_pretty(&items)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            )?;
        }

        Commands::Translit { text } => {
            let raw = read_input_or_stdin(text)?;
            let out = tr(&raw);
            let mut stdout = io::stdout().lock();
            write!(stdout, "{out}")?;
            if !out.ends_with('\n') {
                writeln!(stdout)?;
            }
        }

        Commands::Classes {
            text,
            out,
            min_count,
            share,
        } => {
            let (standard, _, stats) = build_classes_from_files(&text, min_count, share)?;
            let tbl = StandardTableFile {
                min_count,
                share,
                standard,
            };
            fs::write(
                &out,
                serde_json::to_string(&tbl)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?,
            )?;
            writeln!(
                io::stdout(),
                "{}",
                serde_json::to_string(&stats)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?
            )?;
        }

        Commands::Standardize {
            standard,
            src,
            out_dir,
        } => {
            standardize_files(&standard, &src, &out_dir)?;
        }

        Commands::StdRate { standard, text } => {
            let raw_tbl = fs::read_to_string(&standard)?;
            let parsed: StandardTableFile = serde_json::from_str(&raw_tbl)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            for spec in text {
                let (name, rest) = spec.split_once('=').ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "expected name=path:field")
                })?;
                let (path_str, field) = rest.rsplit_once(':').ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "expected name=path:field")
                })?;
                let reader = BufReader::new(File::open(path_str)?);
                let mut texts = Vec::new();
                for line in reader.lines() {
                    let line = line?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let row: serde_json::Value = serde_json::from_str(&line)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    let val = row
                        .get(field)
                        .and_then(|v| v.as_str())
                        .unwrap_or("")
                        .to_string();
                    texts.push(val);
                }
                let res = score_std_rate(&texts, &parsed.standard);
                let out_val = serde_json::json!({
                    "name": name,
                    "texts": texts.len(),
                    "letters": res.letters,
                    "rate_per_100_letters": res.rate_per_100_letters,
                    "ou_per_100_letters": res.ou_per_100_letters,
                    "oeue_per_100_letters": res.oeue_per_100_letters,
                    "misused": res.misused,
                    "decided_share": res.decided_share,
                    "direction": res.direction,
                });
                writeln!(
                    io::stdout(),
                    "{}",
                    serde_json::to_string(&out_val).unwrap_or_default()
                )?;
            }
        }

        Commands::OcrRate { pages, pred } => {
            let reader = BufReader::new(File::open(&pages)?);
            let mut refs: HashMap<String, String> = HashMap::new();
            for line in reader.lines() {
                let line = line?;
                if line.trim().is_empty() {
                    continue;
                }
                let row: serde_json::Value = serde_json::from_str(&line)
                    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                if let (Some(id), Some(txt)) = (
                    row.get("id").and_then(|v| v.as_str()),
                    row.get("text").and_then(|v| v.as_str()),
                ) {
                    if !txt.is_empty() {
                        refs.insert(id.to_string(), txt.to_string());
                    }
                }
            }
            for spec in pred {
                let (name, path_str) = spec.split_once('=').ok_or_else(|| {
                    io::Error::new(io::ErrorKind::InvalidInput, "expected name=path")
                })?;
                let p_reader = BufReader::new(File::open(path_str)?);
                let mut counts = OcrCounts::default();
                let mut page_cnt = 0usize;
                for line in p_reader.lines() {
                    let line = line?;
                    if line.trim().is_empty() {
                        continue;
                    }
                    let row: serde_json::Value = serde_json::from_str(&line)
                        .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                    if let Some(id) = row.get("id").and_then(|v| v.as_str()) {
                        if let Some(ref_txt) = refs.get(id) {
                            let hyp = row.get("hypothesis").and_then(|v| v.as_str()).unwrap_or("");
                            score_ocr_page(ref_txt, hyp, &mut counts);
                            page_cnt += 1;
                        }
                    }
                }
                let r = finalize_ocr_rates(&counts);
                let mut map = serde_json::Map::new();
                map.insert("name".into(), serde_json::json!(name));
                map.insert("pages".into(), serde_json::json!(page_cnt));
                if let serde_json::Value::Object(obj) = serde_json::to_value(r).unwrap_or_default()
                {
                    for (k, v) in obj {
                        map.insert(k, v);
                    }
                }
                writeln!(
                    io::stdout(),
                    "{}",
                    serde_json::to_string(&serde_json::Value::Object(map)).unwrap_or_default()
                )?;
            }
        }

        Commands::Lexnorm { sub } => match sub {
            LexnormSub::Tsv { gold, out } => {
                let sents = read_gold_jsonl(&gold)?;
                fs::write(out, to_multilexnorm_tsv(&sents))?;
            }
            LexnormSub::Predict {
                gold,
                method,
                standard,
                out,
            } => {
                let sents = read_gold_jsonl(&gold)?;
                let mut writer = BufWriter::new(File::create(&out)?);
                let (preds, mismatched): (HashMap<String, Vec<String>>, usize) = match method {
                    LexnormMethod::Raw => {
                        let m = sents
                            .iter()
                            .map(|s| {
                                (
                                    s.id.clone(),
                                    s.units.iter().map(|u| u.raw.clone()).collect(),
                                )
                            })
                            .collect();
                        (m, 0)
                    }
                    LexnormMethod::Table => {
                        let st_path = standard.ok_or_else(|| {
                            io::Error::new(
                                io::ErrorKind::InvalidInput,
                                "--standard is required for method=table",
                            )
                        })?;
                        let parsed: StandardTableFile =
                            serde_json::from_str(&fs::read_to_string(st_path)?)
                                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
                        let m = sents
                            .iter()
                            .map(|s| {
                                let p: Vec<String> = s
                                    .units
                                    .iter()
                                    .map(|u| {
                                        if u.raw.chars().any(is_ou_group) {
                                            parsed
                                                .standard
                                                .get(&fold_u_to_o(&u.raw))
                                                .cloned()
                                                .unwrap_or_else(|| u.raw.clone())
                                        } else {
                                            u.raw.clone()
                                        }
                                    })
                                    .collect();
                                (s.id.clone(), p)
                            })
                            .collect();
                        (m, 0)
                    }
                    LexnormMethod::Laws | LexnormMethod::Lgbm | LexnormMethod::Hybrid => {
                        let emode = match method {
                            LexnormMethod::Laws => EngineMode::Laws,
                            LexnormMethod::Lgbm => EngineMode::Lgbm,
                            _ => EngineMode::Hybrid,
                        };
                        let engine = load_engine(model_path, emode)?;
                        let mut by_doc: BTreeMap<
                            String,
                            Vec<&mn_orthography::metrics::GoldSentence>,
                        > = BTreeMap::new();
                        for s in &sents {
                            let key = if s.doc.is_empty() {
                                s.id.clone()
                            } else {
                                s.doc.clone()
                            };
                            by_doc.entry(key).or_default().push(s);
                        }
                        let mut texts: HashMap<String, String> =
                            HashMap::with_capacity(sents.len());
                        for group in by_doc.values() {
                            let raw_vec: Vec<&str> =
                                group.iter().map(|g| g.text.as_str()).collect();
                            let outs = engine.correct_batch(&raw_vec);
                            for (g, fx) in group.iter().zip(outs.into_iter()) {
                                texts.insert(g.id.clone(), fx);
                            }
                        }
                        predictions_from_texts(&sents, &texts)
                    }
                };

                for s in &sents {
                    let row = serde_json::json!({
                        "id": s.id,
                        "pred": preds.get(&s.id).cloned().unwrap_or_default(),
                    });
                    writeln!(
                        writer,
                        "{}",
                        serde_json::to_string(&row).unwrap_or_default()
                    )?;
                }
                writer.flush()?;
                if mismatched > 0 {
                    eprintln!(
                        "{mismatched} sentences changed their number of units and kept raw forms"
                    );
                }
            }
            LexnormSub::Score { gold, pred } => {
                let sents = read_gold_jsonl(&gold)?;
                for spec in pred {
                    let (name, p_str) = spec.split_once('=').ok_or_else(|| {
                        io::Error::new(io::ErrorKind::InvalidInput, "expected name=path")
                    })?;
                    let (preds, mismatched) = read_predictions(Path::new(p_str), &sents)?;
                    let by_slice = score_lexnorm_by_slice(&sents, &preds);
                    let mut out_obj = serde_json::Map::new();
                    out_obj.insert("name".into(), serde_json::json!(name));
                    for (k, v) in by_slice {
                        out_obj.insert(k, serde_json::to_value(v).unwrap_or_default());
                    }
                    if mismatched > 0 {
                        out_obj
                            .insert("mismatched_sentences".into(), serde_json::json!(mismatched));
                    }
                    writeln!(
                        io::stdout(),
                        "{}",
                        serde_json::to_string(&serde_json::Value::Object(out_obj))
                            .unwrap_or_default()
                    )?;
                }
            }
        },
    }
    Ok(())
}

fn main() -> ExitCode {
    let cli = Cli::parse();
    if let Err(err) = run(cli) {
        if err.kind() == io::ErrorKind::BrokenPipe {
            return ExitCode::SUCCESS;
        }
        eprintln!("error: {err}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
