# mn-orthography

纯 Rust 实现的传统蒙古文（回鹘式蒙古文 / Hudum）正字法恢复、词典与构词核验、输入法词干与格词缀预测及标准基准评测工具库与命令行程序。

在传统蒙古文信息处理流水线中，`mn-orthography` 与编码归一化库 [`mn-encoding`](https://github.com/Montlok/mn-encoding) 上下游衔接：

```text
原始文本 / OCR 识别流 ──▶ mn-encoding（编码统一为标准 Unicode） ──▶ mn-orthography（正字法恢复 · 构词核验 · 输入预测）
```

输入端同时支持元音分隔符 `MVS`（`U+180E`）与窄连写空格 `NNBSP`（`U+202F`）两种附加成分连写惯例，输出端按原位逐字符保留输入所用的分隔符码位。

传统蒙古文在词中与词尾位置存在视觉字形一致而底层码位有别的同形字母对（如圆唇元音 `ᠣ o / ᠤ u`、`ᠥ ö / ᠦ ü`，齿龈塞音 `ᠲ t / ᠳ d`，小舌与软腭音 `ᠬ q / ᠭ g`，以及双元音尾与半元音 `ᠢ i / ᠶ y`）。`mn-orthography` 融合字形标准、音系构词法、交叉核实词表与梯度提升决策树，采用全安全 Rust 实现并在单文件内置压缩模型（`2.5 MB`）中提供微秒至毫秒级的确定性推理。

---

## 核心能力

| 模块 | 子命令 / 接口 | 功能说明 |
|---|---|---|
| **正字法恢复** | `correct` / `Engine::correct_text` | 在保持 UTN #57 书写单元序列与字符长度一致的前提下恢复规范码位；启用 `--grammar` 时同步校对可见的格附加成分音变形式 |
| **词典与构词核验** | `check` / `Engine::check_text` | 逐词输出词干与附加成分切分、元音和谐类别、词表频次、词典收录状态、视觉同形词簇及规范拼法建议 |
| **输入法预测** | `predict` / `Engine::predict` | 支持 `o/u`、`ö/ü` 同形兼容前缀补全、按词干末音与和谐律生成的格词缀补全，以及基于二元共现的下词预测（中位延迟 `39 µs`） |
| **语料建表与评测** | `classes` · `standardize` · `std-rate` · `ocr-rate` · `lexnorm` · `translit` | 等价类标准写法建表、带 `SHA-256` 校验的批量正则化、同形异码率度量、MultiLexNorm（W-NUT 2021）逐词评分与可视化拉丁转写 |

---

## 四层混合架构

1. **UTN #57 / GB/T 25914-2023 字形等价与槽位投影（`shaping`）**  
   基于纯 Rust 字形引擎 [`mongol-norm`](https://github.com/Satsrag/mongol-norm) 计算整词书写单元序列（计算字形时将词干分写尾元音 `ᠠ/ᠡ` 前统一表示为 `MVS U+180E`，附加成分前表示为 `NNBSP U+202F`）。替换结果经原位槽位投影写回，完整保留全部自由变体选择符（`FVS1..FVS4`）位置、原始分隔符码位及文献前舌喉音（`U+1888 ᢈ`、`U+1889 ᢉ`）编码。
2. **传统蒙古文音系与形态学规律（`rules`，Poppe §§32–34, §§224, §§281–309）**  
   - **格附加成分音变链**：属格（`ᠶᠢᠨ / ᠤ / ᠤᠨ`）、宾格（`ᠶᠢ / ᠢ`）、与位格（`ᠳᠤ / ᠲᠤ / ᠳᠤᠷ / ᠲᠤᠷ`）、造格（`ᠪᠠᠷ / ᠢᠶᠠᠷ`）、反身领属（`ᠪᠠᠨ / ᠢᠶᠠᠨ`）、从格（`ᠠᠴᠠ / ᠡᠴᠡ`）、共同格（`ᠲᠠᠢ / ᠲᠡᠢ`）等 17 类附加成分按前接词干末音分组（元音尾、鼻音 `n`、`d`-类响音组 `ng/l/m`、`t`-类清化选择组 `b/g/d/r/s/t`）及末元音阴阳属性链式推导；
   - **半元音与双元音分布律**：规范元音间半元音 `ᠶ`、双元音尾 `ᠢ` 及辅音后词尾 `ᠢ` 的位置分布，兼容 `MVS` 分写词尾元音；
   - **词干内部圆唇和谐律**：落实首音节 `ᠠ/ᠤ`、`ᠡ/ᠦ` 及中性元音 `ᠢ` 之后的后续音节圆唇元音和谐、复合长元音槽位统一及前舌喉音阴阳锁定。
3. **前缀压缩词表与形态词根回查（`model`）**  
   内置 `178,576` 条前缀压缩蒙古文词条、`37,079` 条西里尔词头交叉核实整词及 `15,908` 条动词词根（源自 `-ᠬᠤ/-ᠬᠦ` 引证形）；针对屈折与派生复合词执行后缀剥离、词根核验与重新和谐。
4. **原生纯 Rust LightGBM 决策树集成（`lgbm`）**  
   - `lgbm_oov`（`350` 棵树，`28` 维音位配列与词缀特征）：估计首音节及后续音节圆唇元音的拼写类别概率，用于联合核验词典候选与长词槽位推断；
   - `lgbm_ctx`（`220` 棵树，`14` 维双侧词干互信息、前接词缀转移与句末标点特征）：结合句子语境消解视觉同形词簇（如句末系词 `ᠪᠤᠢ` 等）。

---

## 构建与安装

环境要求：Rust `1.85+`。单文件可执行程序内置词表与树集成参数，编译后直接运行：

```bash
cargo build --release
```

编译产物位于 `target/release/mn-orthography`，也可通过 `cargo install --path .` 安装至本地环境。

---

## 命令行示例与数据格式

可通过 `translit` 子命令对 `U+1820–U+1842` 字母表及 `MVS`/`NNBSP`/`FVS1..4` 控制符生成一一对应的可视化拉丁转写表示：

### 1. 正字法恢复（`correct`）

```bash
# 视觉等价正字法恢复（bičiböri -> bičibüri，dorad -> durad）
mn-orthography correct --text "ᠮᠣᠩᠭᠤᠯ ᠦᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ ᠳᠣᠷᠠᠳ"
# 输出：ᠮᠣᠩᠭᠤᠯ ᠤᠨ ᠪᠢᠴᠢᠪᠦᠷᠢ ᠳᠤᠷᠠᠳ

# 输出修改位置、同形类别与规则来源的 JSON 明细
mn-orthography correct --text "ᠦᠯᠡᠳᠡᠭᠰᠡᠨ ᠪᠣᠢ᠃" --detailed
# 输出示例：{"text":"ᠦᠯᠡᠳᠡᠭᠰᠡᠨ ᠪᠤᠢ᠃","edits":[{"token_index":1,"before":"ᠪᠣᠢ᠃","after":"ᠪᠤᠢ᠃","kinds":["ou"],"source":"lexicon"}]}

# 启用完整语法格变体校对（gajar_du -> gajar_tu，ündüsün_un -> ündüsün_ü）
mn-orthography correct --text "ᠭᠠᠵᠠᠷ ᠳᠤ ᠦᠨᠳᠦᠰᠦᠨ ᠤᠨ" --grammar

# 批量处理 JSONL 语料中的指定字段（可选 --mode hybrid|laws|lgbm）
mn-orthography correct --input corpus.jsonl --field text --out normalized.jsonl
```

### 2. 词典与构词核验（`check`）

```bash
mn-orthography check --text "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ" --issues-only
```

返回 JSON 数组，每项包含 `status`（`valid_formal`、`valid_dictionary`、`valid_stem_and_suffix`、`valid_inflected_root`、`valid_loan_or_proper`、`orthographic_mismatch`、`unlisted_stem`）、`stem`、`suffixes`、`harmony`（`back`/`front`）、`edit_kinds` 与 `homographs`：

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
    "homographs": []
  }
]
```

### 3. 输入预测与形态补全（`predict`）

```bash
# 同形兼容前缀补全（输入 mung 自动召回 moŋgol 系列词条）
mn-orthography predict --prefix "ᠮᠤᠩᠭ" --top-k 3

# 按词干末音（n）与阴性和谐自动补全格附加成分（_ü, _dü, _i, _iyar ...）
mn-orthography predict --prefix "ᠦᠨᠳᠦᠰᠦᠨ " --top-k 5

# 基于前文语境预测下一词干与格词缀（如 moŋgol 之后优先推荐 ulus 等）
mn-orthography predict --context "ᠮᠣᠩᠭᠣᠯ" --top-k 5
```

每条候选包含 `candidate`、`latin`、`kind`（`word_completion`、`attached_suffix`、`next_word`）、`score` 与 `formal_count`。

### 4. 拉丁转写与语料评测工具链

```bash
# 可视化拉丁转写（MVS 记为 -，NNBSP 记为 _，FVS1..4 记为 ¹²³⁴）
mn-orthography translit --text "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠦᠶ᠎ᠡ"
# 输出：moŋgol_un üy-e

# 构建圆唇元音等价类标准写法表并批量正则化 JSONL（生成 SHA256SUMS 与 report.json）
mn-orthography classes --text corpus/*.jsonl --out standard.json --min-count 20 --share 0.95
mn-orthography standardize --standard standard.json --src a.jsonl b.jsonl --out-dir standardized

# 标准表比对同形异码率（JSONL 含指定文本字段）与整页 OCR 对齐同形异码率
# refs.jsonl 行格式：{"id":"p1","text":"..."}；pred.jsonl 行格式：{"id":"p1","hypothesis":"..."}
mn-orthography std-rate --standard standard.json --text eval=eval.jsonl:text
mn-orthography ocr-rate --pages refs.jsonl --pred ocr=pred.jsonl

# MultiLexNorm（W-NUT 2021）逐词规范化预测与评分
# gold JSONL 行格式：{"id":"s1","slice":"synthetic","doc":"d1","text":"...","units":[{"raw":"...","norm":"..."}]}
mn-orthography lexnorm predict --gold test.jsonl --method hybrid --out pred.hybrid.jsonl
mn-orthography lexnorm score --gold test.jsonl --pred hybrid=pred.hybrid.jsonl
```

---

## Rust 库接口

```rust
use mn_orthography::{CheckStatus, Engine};

let engine = Engine::embedded().unwrap();

// 1. 视觉等价正字法恢复（满足幂等性与 UTN #57 字形等价）
assert_eq!(engine.correct_text("ᠪᠢᠴᠢᠪᠥᠷᠢ ᠳᠣᠷᠠᠳ"), "ᠪᠢᠴᠢᠪᠦᠷᠢ ᠳᠤᠷᠠᠳ");

// 2. 完整语法格附加成分校对
assert_eq!(engine.correct_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ"), "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ");

// 3. 词典与形态核验
let checks = engine.check_text("ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ");
assert_eq!(checks[0].status, CheckStatus::ValidStemAndSuffix);
assert_eq!(checks[1].status, CheckStatus::OrthographicMismatch);

// 4. 同形兼容前缀补全与语境下词预测
let candidates = engine.predict("ᠮᠤᠩᠭ", None, 5);
assert!(candidates.iter().any(|c| c.candidate.starts_with("ᠮᠣᠩᠭᠣᠯ")));
```

---

## 标准基准评测

评测运行于 Apple Silicon 单核线程（`--release` 编译），内置单元与一致性测试随 `cargo test --release` 直接执行；扩展外部语料评测通过环境变量 `MN_EAC_WORDS_JSON`（GB/T 25914-2023 标准验证词表 JSON 数组）与 `MN_LOOKALIKE_BENCH_DIR`（MultiLexNorm 格式 `dev.jsonl` / `test.jsonl` 目录）挂载执行。

### 1. 国家标准字形等价与数学不变式验证

在 **GB/T 25914-2023 国家标准验证词表（EAC Conformance，`972` 词）** 以及留出评测全集（`1,973` 句）上验证三项核心不变式：

| 验证集 | 规模 | 字符长度一致性 | UTN #57 书写单元等价率 | 二次作用幂等率 $f(f(x))=f(x)$ |
|---|---:|---:|---:|---:|
| GB/T 25914-2023 标准验证词表 | 972 词 | **100.00%** (972/972) | **100.00%** (972/972) | **100.00%** (972/972) |
| 开发集 `dev` | 595 句 | **100.00%** (595/595) | **100.00%** (595/595) | **100.00%** (595/595) |
| 测试集 `test` | 1,378 句 | **100.00%** (1,378/1,378) | **100.00%** (1,378/1,378) | **100.00%** (1,378/1,378) |

### 2. MultiLexNorm（W-NUT 2021）同形异码规范化基准

遵循 MultiLexNorm 评测协议：设金标需改且改对单元数为 `TP`、金标原对而被改动单元数为 `FP`、金标需改而残留单元数为 `FN`，则偏差消减率定义为 $\mathrm{ERR} = (\mathrm{TP} - \mathrm{FP}) / (\mathrm{TP} + \mathrm{FN})$，修改精确率与召回率加权指标采用重精确率的 $F_{0.5}$（$\beta = 0.5$），同字异码率按每 100 个蒙古文字母计。合成评测集（`synthetic`）由规范留出句按实测同形分布注入单点同形替换构造，整套 `test`（`1,378` 句 / `23,101` 计分单元）单核耗时 `0.62s`：

| 划分 | 架构模式 | Synthetic ERR | Synthetic P | Synthetic R | Synthetic F0.5 | Synthetic 同字异码率 | OCR F0.5 | 全集 Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dev` | 原始输入 (`raw`) | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.1550 | 0.0000 | 0.0000 |
| `dev` | 语料多数票表 (`table`) | 0.4845 | 1.0000 | 0.4845 | 0.8246 | 0.0693 | 0.5932 | 0.4549 |
| `dev` | 音位树分类器 (`lgbm`) | 0.6701 | 0.8039 | 0.8454 | 0.8119 | 0.7164 | 0.3957 | 0.7882 |
| `dev` | 规律 + 词表 (`laws`) | 0.9639 | 0.9895 | 0.9691 | 0.9853 | 0.0116 | 0.9459 | 0.9569 |
| `dev` | **混合引擎 (`hybrid`)** | **0.9639** | **0.9895** | **0.9691** | **0.9853** | **0.0116** | **0.9459** | **0.9569** |
| `test` | 原始输入 (`raw`) | 0.0000 | 1.0000 | 0.0000 | 0.0000 | 1.2310 | 0.0000 | 0.0000 |
| `test` | 语料多数票表 (`table`) | 0.4703 | 1.0000 | 0.4703 | 0.8162 | 0.1004 | 0.4762 | 0.4587 |
| `test` | 音位树分类器 (`lgbm`) | 0.6791 | 0.8307 | 0.8198 | 0.8285 | 0.5813 | 0.2619 | 0.7663 |
| `test` | 规律 + 词表 (`laws`) | **0.9275** | **0.9907** | 0.9319 | **0.9783** | **0.0581** | 0.7447 | 0.9069 |
| `test` | **混合引擎 (`hybrid`)** | 0.9253 | 0.9838 | **0.9341** | 0.9734 | 0.0687 | **0.7843** | **0.9121** |

### 3. 输入法预测基准（留出测试集 `352` 句真实文本）

在留出测试集上评测词干前缀字符节省率（$\mathrm{KSR}@K = (\text{词干总字符数} - \text{首次进入前 } K \text{ 候选所需前缀字符数}) / \text{词干总字符数}$）、首三字符圆唇元音同形翻转后的精确词干召回率 `Recall@5`、词干后格附加成分命中率及单次按键预测延迟：

| 指标 | 结果 |
|---|---:|
| 词干前缀字符节省率 `KSR@1` / `KSR@3` / `KSR@5` | **27.47%** / **40.53%** / **45.36%** |
| 同形键位翻转精确词干召回率（3 字符前缀 `Recall@5`，`n = 1,856`） | **67.40%** |
| 词干后格附加成分预测命中率 `Hit@1` / `Hit@3`（`n = 1,125`） | **54.40%** / **75.02%** |
| 单次预测延迟 `p50` / `p99` | **39 µs** / **1.39 ms** |

---

## 离线模型重训与测试

安装离线重训依赖（`pip install lightgbm mongol-norm numpy`）后，可通过 `scripts/train_models.py` 从自定义语料（JSONL 含 `text` 字段）、词表 JSON 数组（每项含 `core`、`word_uses`、`table_spelling`）与西里尔对照词表 TSV（三列 `source<TAB>cyrillic<TAB>traditional`，支持 `toli` 与 `lexicon` 来源标签）重新训练两套 LightGBM 树模型并导出 `data/orthography.bin.gz`：

```bash
python scripts/train_models.py \
  --corpus corpus.jsonl \
  --lexicon-json lexicon_entries.json \
  --cyrillic-tsv cyrillic_hudum.tsv \
  --out data/orthography.bin.gz
```

运行内置单元、格变体矩阵（136 组组合）、国标字形一致性与集成测试套件：

```bash
cargo test --release
```

## 致谢与许可证

- 本项目采用 [Apache-2.0](LICENSE) 许可证开源。
- 传统蒙古文 UTN #57 / GB/T 25914-2023 书写单元计算通过 Cargo 依赖 [`mongol-norm`](https://github.com/Satsrag/mongol-norm)（MIT License）完成。
