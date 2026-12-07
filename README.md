# mn-orthography

传统蒙古文文本修复、正字法规范化、形态分析、词法核验与输入预测工具。单文件二进制内嵌词表、词干词典、UTN #57 字形规则与决策树参数，编译后直接运行。

传统蒙古文词中与词尾存在多组同形字母（圆唇元音 `ᠣ/ᠤ`、`ᠥ/ᠦ`，齿龈塞音 `ᠲ/ᠳ`，小舌与软腭音 `ᠬ/ᠭ`，半元音与元音 `ᠶ/ᠢ`），历史电子文本还常带有蒙科立私有区字形码、混用的附加成分分隔符与传输控制符。本工具整合 `norm` 字形引擎、`encoding` 编码转换、形态后缀自动机、词表索引与决策树模型完成处理。

`mn-orthography fix` 按六步将蒙科立私有区文本、MW 文本、OCR 输出或键盘输入统一为 GB/T 25914-2023 蒙古文 Unicode：

1. **编码转换**：将蒙科立私有区字形码映射为蒙古文 Unicode。
2. **字符清理**：过滤蒙古文前后的 `ZWSP`、`BOM`、软连字符等传输控制符。
3. **分隔规范**：附加成分前归为 `NNBSP`，词尾分写元音前归为 `MVS`，切分粘连格后缀。
4. **控制精简**：经 UTN #57 字形比对删减多余的 `ZWJ`、`ZWNJ`、`MVS`。
5. **同形恢复**：恢复 `o/u`、`ö/ü`、`a/e`、`t/d`、`q/g`、`i/y` 的标准码位。
6. **拼写纠错**：结合写法归一表、折叠词表近邻与形态编辑候选，由 LightGBM 按语境重排。

## 编译与安装

需要 Rust `1.85+`：

```bash
cargo build --release
# 可执行文件位于 target/release/mn-orthography，也可安装至本地 PATH：
cargo install --path .
```

## 命令行用法

| 子命令 | 用途 |
|---|---|
| `fix` | 编码转换、控制符清理、分隔符统一、同形码位恢复与拼写纠错 |
| `encode` | 识别 Unicode / 蒙科立私有区编码，执行双向转换或输出名义 Unicode |
| `correct` | 保持字符长度与 UTN #57 字形一致的同形码位恢复（可选 `--grammar` 校对格变体） |
| `morph` | 枚举词形的合法词干与词缀链切分并按得分排序 |
| `grammar` | 形式约束语法检查与铁律修复（格变体、重复格堆叠、否定接续与配价代数） |
| `check` | 词干与附加成分切分、形态分析、阴阳和谐检查与同形词诊断 |
| `predict` | 同形容错词干前缀补全、格附加成分补全与语境下词预测 |
| `translit` | 蒙古文码位与拉丁转写互查（`MVS` 记 `-`，`NNBSP` 记 `_`，`FVS1..4` 记 `¹²³⁴`） |
| `classes` / `standardize` | 统计圆唇元音等价类标准写法表，批量正则化 JSONL 并生成 `SHA256SUMS` |
| `std-rate` / `ocr-rate` / `lexnorm` | 标准表同形异码率、整页 OCR 对齐评测、MultiLexNorm 序列评分 |

### 1. 文本修复（`fix`）

```bash
# 同时处理零宽字符、空格分写后缀、MVS 连写后缀、同形混码与漏字母
printf 'ᠮᠤᠩᠭᠤᠯ\u200b ᠤᠨ ᠪᠢᠴᠢᠭ\u180eᠢᠶᠡᠷ ᠮᠣᠩᠣᠯ\n' | mn-orthography fix
# 输出（ᠤᠨ 与 ᠢᠶᠡᠷ 前均为 NNBSP U+202F）：ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠪᠢᠴᠢᠭ ᠢᠶᠡᠷ ᠮᠣᠩᠭᠣᠯ

# 自动识别并转换蒙科立 PUA 输入
mn-orthography fix -t "$(mn-orthography encode --to menksoft -t 'ᠮᠣᠩᠭᠣᠯ ᠬᠡᠯᠡ')"
# 输出：ᠮᠣᠩᠭᠣᠯ ᠬᠡᠯᠡ

# 查看各步修改明细与拼写候选概率
mn-orthography fix --detailed -t 'ᠮᠣᠩᠣᠯ'

# 批处理 JSONL 指定字段（加 --detailed 时额外写入 fix 字段）
mn-orthography fix -i corpus.jsonl -o fixed.jsonl --field text
```

`--detailed` 输出结构示例：

```json
{
  "text": "ᠮᠣᠩᠭᠣᠯ",
  "input_encoding": "unicode",
  "edits": [
    {
      "stage": "spelling",
      "before": "ᠮᠣᠩᠣᠯ",
      "after": "ᠮᠣᠩᠭᠣᠯ",
      "detail": "spelling(cost=1.0)",
      "confidence": 0.98
    }
  ],
  "suggestions": [
    {
      "raw": "ᠮᠣᠩᠣᠯ",
      "latin_raw": "moŋol",
      "applied": true,
      "candidates": [
        { "word": "ᠮᠣᠩᠭᠣᠯ", "latin": "moŋgol", "cost": 1.0, "probability": 0.98 }
      ]
    }
  ]
}
```

常用参数：

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--separators` | `standard` | 可选 `standard`（按 GB/T 25914-2023 统一 `NNBSP` / `MVS`）或 `keep`（保留原码位） |
| `--spelling` | `auto` | 可选 `auto`（自动替换高置信候选）、`suggest`（保留原词并列出候选）或 `off`（仅运行前五步） |
| `--min-confidence` | `0.8` | 拼写自动替换的后验概率阈值 |
| `--keep-prior` | `3.0` | 启发式打分中原词保留项的对数先验权重 |
| `--keep-encoding` | — | 保留输入原有的蒙科立 PUA 编码 |
| `--keep-invisible` | — | 保留输入原有的传输与字形控制符 |
| `--keep-lookalike` | — | 保留输入原有的同形码位 |
| `--grammar` / `--glyph` / `--mode` | — | 同 `correct` 子命令 |

处理键盘输入、OCR 结果或网页抓取文本时可直接用默认参数；整理文献语料并希望保持原文用词时传 `--spelling off`。

### 2. 编码转换（`encode`）

```bash
mn-orthography encode --detect -t "$TEXT"          # 输出 unicode / menksoft / mixed
mn-orthography encode --to unicode  < pua.txt      # 蒙科立 PUA -> 蒙古文 Unicode
mn-orthography encode --to nominal  < in.txt       # 输出去除显现层 FVS 的名义 Unicode
mn-orthography encode --to menksoft < in.txt       # 蒙古文 Unicode -> 蒙科立 PUA
```

### 3. 同形正字法恢复（`correct`）

```bash
# 字形一致的码位恢复（bičiböri -> bičibüri，dorad -> durad）
mn-orthography correct --text "ᠮᠣᠩᠭᠤᠯ ᠦᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ ᠳᠣᠷᠠᠳ"
# 输出：ᠮᠣᠩᠭᠤᠯ ᠤᠨ ᠪᠢᠴᠢᠪᠦᠷᠢ ᠳᠤᠷᠠᠳ

# 输出修改位置、同形类别与判定来源
mn-orthography correct --text "ᠦᠯᠡᠳᠡᠭᠰᠡᠨ ᠪᠣᠢ᠃" --detailed

# 同步规范格附加成分变体（gajar_du -> gajar_tu，ündüsün_un -> ündüsün_ü）
mn-orthography correct --text "ᠭᠠᠵᠠᠷ ᠳᠤ ᠦᠨᠳᠦᠰᠦᠨ ᠤᠨ" --grammar

# 批处理 JSONL 文件（--mode 可选 hybrid / laws / lgbm）
mn-orthography correct --input corpus.jsonl --field text --out normalized.jsonl
```

### 4. 词法核验、形态切分与约束语法（`check` / `morph` / `grammar`）

```bash
mn-orthography check --text "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ" --issues-only
mn-orthography morph ᠪᠣᠯᠤᠭᠰᠠᠨ ᠠᠵᠢᠯᠯᠠᠭᠰᠠᠳ
mn-orthography grammar --text "ᠭᠠᠵᠠᠷ ᠳᠤ ᠨᠣᠮ ᠤᠨ ᠤ ᠰᠠᠩ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ᠃"
mn-orthography grammar --fix --text "ᠭᠠᠵᠠᠷ ᠳᠤ ᠨᠣᠮ ᠤᠨ ᠤ ᠰᠠᠩ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ᠃"
# 输出：ᠭᠠᠵᠠᠷ ᠲᠤ ᠨᠣᠮ ᠤᠨ ᠰᠠᠩ ᠢᠷᠡᠭᠰᠡᠨ ᠦᠭᠡᠢ᠃
mn-orthography grammar -i corpus.jsonl -o report.jsonl --issues-only
```

`grammar` 接受普通空格、`MVS`、`NNBSP` 分写与蒙科立编码输入，分析前统一为标准分隔。检出项分两级：`hard` 为跨文体恒成立的铁律，词干经词表、词典或形态分析确认后直接改写（格附加成分变体、同格重复堆叠、后置 `ᠦᠭᠡᠢ` 误接终结词尾）；`soft` 为诊断项，附带建议但保留原文（否定词接续、被动态与不及物动词支配宾格、词干待确认的格变体）。未登录词、外来词与带 `FVS` 的附加成分一律只给建议。

`check` 输出 JSON 数组，包含 `status`（`valid_formal`、`valid_dictionary`、`valid_stem_and_suffix`、`valid_inflected_root`、`valid_morphology`、`valid_loan_or_proper`、`orthographic_mismatch`、`unlisted_stem`）、词干与后缀切分、`analysis` 形态链、阴阳属性及同形词列表：

```json
[
  {
    "raw": "ᠪᠢᠴᠢᠪᠥᠷᠢ",
    "latin_raw": "bičiböri",
    "suggested": "ᠪᠢᠴᠢᠪᠦᠷᠢ",
    "latin_suggested": "bičibüri",
    "status": "orthographic_mismatch",
    "stem": "ᠪᠢᠴᠢᠪᠥᠷᠢ",
    "suffixes": [],
    "harmony": "front",
    "edit_kinds": ["oeue"],
    "source": "harmony_law",
    "formal_count": 0,
    "in_dictionary": false,
    "homographs": [],
    "analysis": "ᠪᠢᠴᠢ+dvn_buri"
  }
]
```

### 5. 输入预测（`predict`）

```bash
# 兼容 o/u、ö/ü 混输的词干前缀补全（输入 mung 召回 moŋgol 系列词条）
mn-orthography predict --prefix "ᠮᠤᠩᠭ" --top-k 3

# 根据词干末音与元音和谐补全格附加成分
mn-orthography predict --prefix "ᠦᠨᠳᠦᠰᠦᠨ " --top-k 5

# 根据前文预测下一词
mn-orthography predict --context "ᠮᠣᠩᠭᠣᠯ" --top-k 5
```

### 6. 拉丁转写与语料评测

```bash
mn-orthography translit --text "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠦᠶ᠎ᠡ"
# 输出：moŋgol_un üy-e

# 构建圆唇元音标准写法表并批量正则化 JSONL
mn-orthography classes --text corpus/*.jsonl --out standard.json --min-count 20 --share 0.95
mn-orthography standardize --standard standard.json --src a.jsonl b.jsonl --out-dir standardized

# 统计标准表同形异码率与整页 OCR 同形异码率
mn-orthography std-rate --standard standard.json --text eval=eval.jsonl:text
mn-orthography ocr-rate --pages refs.jsonl --pred ocr=pred.jsonl

# MultiLexNorm 序列预测与评分
mn-orthography lexnorm predict --gold test.jsonl --method hybrid --out pred.hybrid.jsonl
mn-orthography lexnorm score --gold test.jsonl --pred hybrid=pred.hybrid.jsonl
```

## Rust 库接口

```rust
use mn_orthography::{encoding, norm, CheckStatus, Engine};
use mn_orthography::robust::{FixOptions, SpellMode};

let engine = Engine::embedded().unwrap();

// 同形正字法恢复、语法铁律修复与形式约束句法诊断
assert_eq!(engine.correct_text("ᠪᠢᠴᠢᠪᠥᠷᠢ ᠳᠣᠷᠠᠳ"), "ᠪᠢᠴᠢᠪᠦᠷᠢ ᠳᠤᠷᠠᠳ");
assert_eq!(engine.correct_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ ᠢᠷᠡᠪᠡ ᠦᠭᠡᠢ"), "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ ᠢᠷᠡᠭᠰᠡᠨ ᠦᠭᠡᠢ");
let grep = engine.analyze_grammar("ᠨᠣᠮ\u{202f}ᠢ ᠤᠩᠰᠢᠭᠳᠠᠪᠠ᠃");
assert_eq!(grep.issues.len(), 1);

// 词法核验与输入预测
let checks = engine.check_text("ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ");
assert_eq!(checks[0].status, CheckStatus::ValidStemAndSuffix);
assert_eq!(checks[1].status, CheckStatus::OrthographicMismatch);

let candidates = engine.predict("ᠮᠤᠩᠭ", None, 5);
assert!(candidates.iter().any(|c| c.candidate.starts_with("ᠮᠣᠩᠭᠣᠯ")));

// 综合修复：清理零宽字符、统一分隔符、恢复同形码位
assert_eq!(engine.fix("ᠮᠤᠩᠭᠤᠯ\u{200b} ᠤᠨ"), "ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ");

// 拼写候选查询
let opts = FixOptions { spelling: SpellMode::Suggest, ..FixOptions::default() };
let report = engine.fix_text("ᠮᠣᠩᠣᠯ", &opts);
assert_eq!(report.suggestions[0].candidates[0].word, "ᠮᠣᠩᠭᠣᠯ");

// 蒙科立 PUA 转换与 UTN #57 字形比对
let pua = encoding::convert_unicode_to_menksoft("ᠮᠣᠩᠭᠣᠯ");
assert_eq!(engine.fix(&pua), "ᠮᠣᠩᠭᠣᠯ");
let shaper = norm::Shaper::new(norm::Locale::Mng);
assert!(shaper.same_shape("ᠮᠣᠩᠭᠣᠯ", "ᠮᠤᠩᠭᠤᠯ").unwrap());
```

## 模块结构

- `encoding`：蒙科立私有区（`U+E234..=U+E34F`）与蒙古文 Unicode 双向映射、MW 文本流清理与名义 Unicode 转换。
- `norm` + `shaping`：UTN #57 / GB/T 25914-2023 书写单元计算、字形等价判定与原位投影，保留自由变体选择符 `FVS1..4` 与文献前舌喉音 `ᢈ`/`ᢉ`。
- `rules`：音系与构词规则，涵盖 17 类附加成分的词干末音变体推导、`ᠶ`/`ᠢ` 位置分布与词干圆唇和谐。
- `morph`：词缀语法后缀自动机、期望最大化词干归纳器、词干词典、写法归一表与加权字形编辑候选生成。
- `grammar`：形式约束语法引擎，结合位掩码形态歧义集、小句块切分、否定词接续规则与态词缀配价代数执行铁律修复与句法诊断。
- `model`：前缀压缩词表（`178,576` 词条）、西里尔词头核实整词（`37,079` 条）与动词词根（`15,908` 条）。
- `lgbm`：决策树推理器，承载 `lgbm_oov`（`350` 棵树，`28` 维音位与词缀特征）、`lgbm_ctx`（`220` 棵树，`14` 维双侧词干共现与标点特征）以及 `spell_ranker`（`2,000` 棵树，`20` 维编辑代价、频次与双侧语境特征）。
- `robust`：`fix` 六步修复，后四步循环执行至输出收敛，满足 `fix(fix(x)) == fix(x)`。

## 评测结果

测试环境为 Apple Silicon 单线程（`--release`）。基础测试集随 `cargo test --release` 直接运行；外部语料评测通过环境变量 `MN_EAC_WORDS_JSON` 与 `MN_LOOKALIKE_BENCH_DIR` 指定路径触发。

### 1. 字形一致性与幂等性

在 GB/T 25914-2023 标准验证词表（`972` 词）与留出评测集（`1,973` 句）上检验 `correct` 的三项性质：

| 数据集 | 规模 | 字符等长率 | UTN #57 字形一致率 | 幂等率 `f(f(x)) == f(x)` |
|---|---:|---:|---:|---:|
| GB/T 25914-2023 标准验证词表 | 972 词 | 100.00% | 100.00% | 100.00% |
| `dev` | 595 句 | 100.00% | 100.00% | 100.00% |
| `test` | 1,378 句 | 100.00% | 100.00% | 100.00% |

### 2. MultiLexNorm 同形异码恢复

按 MultiLexNorm 指标评测：`ERR = (TP - FP) / (TP + FN)`，精确率加权 `F0.5`（`beta = 0.5`），同字异码率按每百个蒙古文字母统计。`test` 全集 `1,378` 句（`23,101` 词元）耗时 `0.62 s`：

| 划分 | 模式 | Syn ERR | Syn P | Syn R | Syn F0.5 | Syn 异码率 | OCR F0.5 | 全集 R |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` | `raw` | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.1550 | 0.0000 | 0.0000 |
| `dev` | `table` | 0.4845 | 1.0000 | 0.4845 | 0.8246 | 0.0693 | 0.5932 | 0.4549 |
| `dev` | `lgbm` | 0.6701 | 0.8039 | 0.8454 | 0.8119 | 0.7164 | 0.3957 | 0.7882 |
| `dev` | `laws` | 0.9639 | 0.9895 | 0.9691 | 0.9853 | 0.0116 | 0.9459 | 0.9569 |
| `dev` | **`hybrid`** | **0.9639** | **0.9895** | **0.9691** | **0.9853** | **0.0116** | **0.9459** | **0.9569** |
| `test` | `raw` | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.2310 | 0.0000 | 0.0000 |
| `test` | `table` | 0.4703 | 1.0000 | 0.4703 | 0.8162 | 0.1004 | 0.4762 | 0.4587 |
| `test` | `lgbm` | 0.6791 | 0.8307 | 0.8198 | 0.8285 | 0.5813 | 0.2619 | 0.7663 |
| `test` | `laws` | **0.9275** | **0.9907** | 0.9319 | **0.9783** | **0.0581** | 0.7447 | 0.9069 |
| `test` | **`hybrid`** | 0.9253 | 0.9838 | **0.9341** | 0.9734 | 0.0687 | **0.7843** | **0.9121** |

### 3. 输入预测（留出测试集 `352` 句）

| 指标 | 结果 |
|---|---:|
| 词干前缀按键节省率 `KSR@1` / `KSR@3` / `KSR@5` | 27.47% / 40.53% / 45.36% |
| 3 字符圆唇同形混输 `Recall@5`（`n = 1,856`） | 67.40% |
| 词干后格附加成分命中率 `Hit@1` / `Hit@3`（`n = 1,125`） | 54.40% / 75.02% |
| 单次预测延迟 `p50` / `p99` | 39 µs / 1.39 ms |

### 4. 多类噪声文本修复（`mn_noisy_v1`）

取 `mn_lookalike_v1` 中全句标注齐全的样本（`dev` 229 句、`test` 570 句，附加成分前统一为 `NNBSP`），为每句生成 7 种测试变体：`clean` 标准参考句、`lookalike` 语料原始同形码位、`invisible` 词内插入传输控制符、`separator` 替换或粘连附加成分分隔符、`encoding` 整句转为蒙科立 PUA、`typo` 注入 1–2 处字形相近的拼写扰动、`mixed` 组合噪声。`test` 共 `3,990` 句单核总耗时 `1.9 s`。

整句一致率（`test`，570 句 × 7 类）：

| 系统 | clean | lookalike | invisible | separator | encoding | typo | mixed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 原始输入 | 100.0% | 84.0% | 0.0% | 15.3% | 0.0% | 0.0% | 0.0% |
| `correct` | 99.5% | 96.7% | 0.0% | 15.3% | 0.0% | 1.6% | 0.0% |
| `fix --spelling off` | 95.3% | 92.6% | 92.6% | 74.9% | 29.8% | 1.6% | 1.4% |
| **`fix`（默认）** | 88.2% | 85.8% | 86.0% | 69.7% | 27.0% | 25.6% | 21.4% |

字符编辑距离消减率 `1 - edit_dist(pred, gold) / edit_dist(input, gold)`（`test`）：

| 系统 | lookalike | invisible | separator | encoding | typo | mixed |
|---|---:|---:|---:|---:|---:|---:|
| `correct` | +88.2% | -0.2% | -2.3% | +0.0% | -0.9% | +2.6% |
| `fix --spelling off` | +65.0% | +94.2% | +82.5% | +97.1% | -7.5% | +64.1% |
| **`fix`（默认）** | +24.6% | +87.0% | +76.4% | +96.9% | +23.2% | +72.7% |

补充说明：

- `encoding` 列的字符级恢复率达 `97.1%`；整句一致率较低源于蒙科立字形码自身合并了部分名义序列（例如双齿字形同时对应 `ᠶᠢ` 与 `ᠢ`，且省去了附加成分上的显式 `FVS`）。
- `spell_ranker` 在留出验证集上的候选首项命中率为 `92.6%`（启发式基线为 `83.0%`），候选生成目前覆盖单次字符编辑。
- `clean` 列的参考句保留了源出版物中的少量原发拼写瑕疵；人工核查 `dev` 集全部 23 处差异中，16 处属于修正了源文本既有笔误（如 `mongul -> moŋgol`、`dabuun -> tabun`、`qenjiqür -> qemjigür`）。

## 模型重训与测试

重新训练正字法模型与拼写重排模型（需 `pip install lightgbm mongol-norm numpy`）：

```bash
# 导出正字法词表与树模型
python scripts/train_models.py \
  --corpus corpus.jsonl \
  --lexicon-json lexicon_entries.json \
  --cyrillic-tsv cyrillic_hudum.tsv \
  --holdout-jsonl dev.jsonl test.jsonl \
  --out data/orthography.bin.gz

# 训练拼写候选重排模型
python scripts/train_spell_ranker.py \
  --corpus corpus.jsonl \
  --holdout-jsonl dev.jsonl test.jsonl \
  --max-docs 12000 \
  --out spell_ranker.bin
gzip -9 -c spell_ranker.bin > data/spell_ranker.bin.gz

# 构造与评测多类噪声基准
python scripts/noisy_bench.py build --bench-dir mn_lookalike_v1 --out-dir mn_noisy_v1
python scripts/noisy_bench.py score --out-dir mn_noisy_v1 --split dev
```

运行全部单元测试、136 组格变体矩阵、270 项 `mongol-norm` 回归测试、编码转换测试与文档示例测试：

```bash
cargo test --release
```

## 许可证与鸣谢

### 许可证

仓库主体采用 [Apache-2.0](LICENSE) 许可证；`src/norm/` 沿用上游 [MIT](src/norm/LICENSE-MIT) 许可证（第三方声明见 [`src/norm/NOTICE`](src/norm/NOTICE)）。

### 开源项目与数据资源

- [Satsrag/mongol-norm](https://github.com/Satsrag/mongol-norm)（Satsrag Borzood，MIT 许可证）：`src/norm/` 并入其 v0.5.0 书写单元字形引擎，规则表与回归用例位于 `data/norm/`、`tests/norm/` 与 `docs/written-units.md`，镜像仓库为 [Montlok/mongol-norm](https://github.com/Montlok/mongol-norm)。
- [Kushim-Jiang/mongfontbuilder](https://github.com/Kushim-Jiang/mongfontbuilder)（Kushim-Jiang，MIT 许可证）：`mongol-norm` 上游字形规则来源。
- [Montlok/mn-encoding](https://github.com/Montlok/mn-encoding)：`src/encoding/` 并入其蒙科立私有区与蒙古文 Unicode 转换实现。
- [microsoft/LightGBM](https://github.com/microsoft/LightGBM)：离线训练音位分类、同形消歧与拼写重排决策树模型。
- [CMLI-NLP/Mongolian-pretrain-dataset](https://huggingface.co/datasets/CMLI-NLP/Mongolian-pretrain-dataset) 等公开传统蒙古文语料资源。

### 标准与参考文献

- 中华人民共和国国家标准：GB/T 25914-2023《信息技术 传统蒙古文名义字符、变形显现字符和控制字符使用规则》、GB/T 32912-2016《信息技术 蒙古文单词词形规范 基本集》。
- Unicode Technical Note #57: *Encoding and Shaping of the Mongolian Script*.
- 斯·劳格劳．基于不确定有限自动机的蒙古文校对算法［J］．中文信息学报，2009，23(6)：110-115．
- 斯·劳格劳，白斯勤，白庆格勒图．一种传统蒙古文拼写检查系统的实现［J］．中央民族大学学报（哲学社会科学版），2021，48(1)：158-168．
- 那顺乌日图．《蒙古语语法信息词典》及蒙古文词干、词根、词缀自动切分相关研究．
- 蒙古文正字法词典编委会．蒙古文正字法词典［M］．呼和浩特：内蒙古人民出版社，1999．
- Nicholas Poppe. *Grammar of Written Mongolian* [M]. Wiesbaden: Otto Harrassowitz, 1954.
- Rob van der Goot, Alan Ramponi, et al. *MultiLexNorm: A Shared Task on Multilingual Lexical Normalization* [C]. W-NUT 2021.

---

衷心感谢党和政府对少数民族语言文学的规范化、标准化建设和数字化保护工作的高度重视和鼎力支持。
