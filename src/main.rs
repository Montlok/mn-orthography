#![forbid(unsafe_code)]

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use clap::{Parser, Subcommand, ValueEnum};

use mn_orthography::metrics::{
    finalize_ocr_rates, predictions_from_texts, read_gold_jsonl, read_predictions,
    score_lexnorm_by_slice, score_ocr_page, to_multilexnorm_tsv, OcrCounts,
};
use mn_orthography::model::{Engine, EngineMode};
use mn_orthography::table::{
    build_classes_from_files, fold_u_to_o, is_ou_group, score_std_rate, standardize_files,
    StandardTableFile,
};
use mn_orthography::translit::tr;

#[derive(Parser, Debug)]
#[command(
    name = "mn-orthography",
    version,
    about = "Traditional Mongolian (Hudum) orthography restoration, dictionary checking, input prediction, and evaluation"
)]
struct Cli {
    /// Optional path to a custom gzipped MNOR model file (defaults to embedded model).
    #[arg(long, global = true)]
    model: Option<PathBuf>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand, Debug)]
enum Commands {
    /// Restore standard orthography on plain text, stdin, or JSONL files.
    Correct {
        /// Direct text string to normalize (reads stdin if neither --text nor --input is provided).
        #[arg(short, long)]
        text: Option<String>,

        /// Input JSONL file (normalizes the specified `--field`).
        #[arg(short, long)]
        input: Option<PathBuf>,

        /// Output file path (writes to stdout if omitted).
        #[arg(short, long)]
        out: Option<PathBuf>,

        /// JSON field to read/write when `--input` is a JSONL file.
        #[arg(long, default_value = "text")]
        field: String,

        /// Inference architecture mode.
        #[arg(long, value_enum, default_value_t = EngineMode::Hybrid)]
        mode: EngineMode,

        /// Also normalize visible suffix allomorphs (e.g. `ᠭᠠᠵᠠᠷ ᠳᠤ -> ᠭᠠᠵᠠᠷ ᠲᠤ`, `ᠦᠨᠳᠦᠰᠦᠨ ᠤᠨ -> ᠦᠨᠳᠦᠰᠦᠨ ᠦ`).
        #[arg(long)]
        grammar: bool,

        /// Emit detailed JSON edits per line/input.
        #[arg(long)]
        detailed: bool,
    },

    /// Check words against the dictionary, morphological analyzer, and orthographic laws.
    Check {
        /// Text string to check (reads stdin if omitted).
        #[arg(short, long)]
        text: Option<String>,

        /// Only report words with orthographic mismatches or unlisted stems.
        #[arg(long)]
        issues_only: bool,
    },

    /// Predict word completions, harmonized case suffixes, and next words.
    Predict {
        /// Current prefix being typed (may be empty when `--context` is supplied, or end with MVS/NNBSP).
        #[arg(short, long, default_value = "")]
        prefix: String,

        /// Preceding Traditional Mongolian sentence context.
        #[arg(short, long)]
        context: Option<String>,

        /// Number of top candidates to return.
        #[arg(short = 'k', long, default_value_t = 10)]
        top_k: usize,
    },

    /// Transliterate Traditional Mongolian code points into distinguishable Latin characters.
    Translit {
        /// Text string to transliterate (reads stdin if omitted).
        #[arg(short, long)]
        text: Option<String>,
    },

    /// Build a corpus standard-spelling table for o/u and ö/ü equivalence classes.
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

    /// Standardize JSONL documents using a standard-spelling table, writing SHA256SUMS and report.json.
    Standardize {
        #[arg(long)]
        standard: PathBuf,

        #[arg(long, required = true, num_args = 1..)]
        src: Vec<String>,

        #[arg(long)]
        out_dir: PathBuf,
    },

    /// Compute reference-free look-alike misuse rate against a standard-spelling table.
    StdRate {
        #[arg(long)]
        standard: PathBuf,

        /// Specifications of the form `name=path:field`.
        #[arg(long, required = true, num_args = 1..)]
        text: Vec<String>,
    },

    /// Compute reference-aligned OCR look-alike misuse rate.
    OcrRate {
        #[arg(long)]
        pages: PathBuf,

        /// Specifications of the form `name=path`.
        #[arg(long, required = true, num_args = 1..)]
        pred: Vec<String>,
    },

    /// MultiLexNorm-compatible look-alike benchmark export, prediction, and scoring.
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
    /// Export gold JSONL to MultiLexNorm `raw<TAB>norm` TSV format.
    Tsv {
        #[arg(long)]
        gold: PathBuf,
        #[arg(long)]
        out: PathBuf,
    },
    /// Generate unit predictions `{id, pred}` on a gold JSONL file.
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
    /// Score one or more prediction files (`name=path`) against a gold JSONL file.
    Score {
        #[arg(long)]
        gold: PathBuf,
        #[arg(long, required = true, num_args = 1..)]
        pred: Vec<String>,
    },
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
                let (fixed, edits) =
                    engine.correct_text_with_options(&raw, false, same_rendering);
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
                writeln!(io::stdout(), "{}", serde_json::to_string(&out_val).unwrap_or_default())?;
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
                            let hyp = row
                                .get("hypothesis")
                                .and_then(|v| v.as_str())
                                .unwrap_or("");
                            score_ocr_page(ref_txt, hyp, &mut counts);
                            page_cnt += 1;
                        }
                    }
                }
                let r = finalize_ocr_rates(&counts);
                let mut map = serde_json::Map::new();
                map.insert("name".into(), serde_json::json!(name));
                map.insert("pages".into(), serde_json::json!(page_cnt));
                if let serde_json::Value::Object(obj) =
                    serde_json::to_value(r).unwrap_or_default()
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
                        let mut by_doc: BTreeMap<String, Vec<&mn_orthography::metrics::GoldSentence>> =
                            BTreeMap::new();
                        for s in &sents {
                            let key = if s.doc.is_empty() {
                                s.id.clone()
                            } else {
                                s.doc.clone()
                            };
                            by_doc.entry(key).or_default().push(s);
                        }
                        let mut texts: HashMap<String, String> = HashMap::with_capacity(sents.len());
                        for group in by_doc.values() {
                            let raw_vec: Vec<&str> = group.iter().map(|g| g.text.as_str()).collect();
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
                    writeln!(writer, "{}", serde_json::to_string(&row).unwrap_or_default())?;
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
                        out_obj.insert("mismatched_sentences".into(), serde_json::json!(mismatched));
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
