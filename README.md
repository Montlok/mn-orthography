# mn-orthography

纯 Rust 实现的传统蒙古文（回鹘式蒙古文 / Hudum）正字法规范化、词典与构词核验、输入法词干/格词缀预测及同形异码评测工具库与命令行程序。

核心引擎融合四层确定性与统计机制，单文件内置紧凑压缩模型（`2.5 MB`，`#![forbid(unsafe_code)]`）：

1. **UTN #57 / GB/T 25914-2023 视觉字形等价判定**：基于纯 Rust 零依赖字形引擎 [`mongol-norm`](https://github.com/Satsrag/mongol-norm) 计算书写单元序列，保证同形异码规范化前后整词渲染字形与自由变体选择符（`FVS1..FVS4`）槽位严格一致。
2. **传统蒙古文音系与形态学规律（Poppe §§32–34, §§224, §§281–309）**：
   - 格附加成分（属格 `ᠶᠢᠨ/ᠤ/ᠤᠨ`、宾格 `ᠶᠢ/ᠢ`、与位格 `ᠳᠤ/ᠲᠤ/ᠳᠤᠷ/ᠲᠤᠷ`、造格 `ᠪᠠᠷ/ᠢᠶᠠᠷ`、反身领属 `ᠪᠠᠨ/ᠢᠶᠠᠨ`、从格 `ᠠᠴᠠ/ᠡᠴᠡ`、共同格 `ᠲᠠᠢ/ᠲᠡᠢ` 等）按前接词干末音类别（元音、鼻音 `n`、响音 `ng/l/m`、塞擦/塞音 `b/g/d/r/s/t`）与词干末元音阴阳属性链式选择变体；
   - 分写词尾元音（`MVS + ᠠ/ᠡ`）及元音间半元音 `ᠶ` / 双元音尾 `ᠢ` 位置规则（兼顾词末辅音后 `ᠢ` 与内部 `FVS` 保持）；
   - 首音节 `ᠠ/ᠤ`、`ᠡ/ᠦ` 及中性元音 `ᠢ` 后的非首音节圆唇元音和谐律、复合长元音/双元音槽位律，以及古籍/文献前舌喉音字母（`U+1888 ᢈ`、`U+1889 ᢉ`）阴阳锁定律。
3. **视觉等价类词表与形态词根剥离**：17.8 万词条的前缀压缩词表、西里尔词头交叉核实的传统蒙古文词干与动词词根（`-ᠬᠤ/-ᠬᠦ`），支持派生/屈折后缀剥离后的词根回查与重新和谐。
4. **原生 Rust LightGBM 梯度提升树推理**：
   - `lgbm_oov`（28 维音位配列与构词特征树集成）：校验西里尔词源候选首音节 `o/u`、`ö/ü` 的音位后验概率并对未知长词进行高置信推断；
   - `lgbm_ctx`（14 维双侧词干互信息、前接词缀转移与句末标点特征树集成）：消解视觉同形词（如系词 `ᠪᠤᠢ` 等）在上下文中的规范拼法。

---

## 安装与构建

需要 Rust `1.82+`：

```bash
cargo build --release
```

编译产物位于 `target/release/mn-orthography`，内置默认模型，无需额外字体或外部词表文件即可直接运行。

---

## 命令行用法

### 1. 正字法规范化（`correct`）

默认保持整词视觉字形不变（适用于 OCR 文本后处理、语料库码位统一）；添加 `--grammar` 时同时规范可见的格附加成分变体（如 `ᠭᠠᠵᠠᠷ ᠳᠤ -> ᠭᠠᠵᠠᠷ ᠲᠤ`、`ᠦᠨᠳᠦᠰᠦᠨ ᠤᠨ -> ᠦᠨᠳᠦᠰᠦᠨ ᠦ`，适用于文本校对与输入法辅助）。

```bash
# 单句规范化（默认 hybrid 模式）
mn-orthography correct --text "ᠮᠣᠩᠭᠤᠯ ᠦᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ ᠳᠣᠷᠠᠳ"

# 输出详细修改位置、类别与判定依据 JSON
mn-orthography correct --text "ᠦᠯᠡᠳᠡᠭᠰᠡᠨ ᠪᠣᠢ᠃" --detailed

# 启用完整语法格变体校对
mn-orthography correct --text "ᠭᠠᠵᠠᠷ ᠳᠤ ᠦᠨᠳᠦᠰᠦᠨ ᠤᠨ" --grammar

# 批量处理 JSONL 文件中的指定字段
mn-orthography correct --input raw.jsonl --field text --out clean.jsonl
```

可通过 `--mode` 选择推理架构：`hybrid`（默认，规律 + 词表 + LightGBM）、`laws`（规律 + 词表）、`lgbm`（音系边界律 + 纯 LightGBM）。

### 2. 词典与正字法核验（`check`）

逐词输出词干/词缀切分、阴阳和谐类、词表频次、词典收录状态、视觉同形词簇及规范建议：

```bash
mn-orthography check --text "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ"
mn-orthography check --text "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ" --issues-only
```

### 3. 输入预测与形态补全（`predict`）

支持同形容错前缀补全（如输入 `ᠮᠤᠩᠭ` 自动召回 `ᠮᠣᠩᠭᠣᠯ` 系列词条）、基于词干音系属性的 `MVS/NNBSP` 附加成分预测，以及基于前文语境的下词预测：

```bash
# 词干前缀补全（自动兼容 o/u、ö/ü 同形输入）
mn-orthography predict --prefix "ᠮᠤᠩᠭ" --top-k 5

# 词干后的格词缀和谐预测
mn-orthography predict --prefix "ᠦᠨᠳᠦᠰᠦᠨ " --top-k 5

# 结合前文语境预测下一词与附加成分
mn-orthography predict --context "ᠮᠣᠩᠭᠣᠯ" --top-k 8
```

### 4. 拉丁转写查看（`translit`）

将 `U+1820–U+1842` 映射为一一对应的拉丁符号（`o/u/ö/ü`、`t/d`、`q/g`、`i/y` 清晰区分，`MVS` 为 `-`，`NNBSP` 为 `_`，`FVS1..4` 为 `¹²³⁴`）：

```bash
mn-orthography translit --text "ᠮᠣᠩᠭᠣᠯ ᠤᠨ ᠦᠶ᠎ᠡ"
```

### 5. 等价类建表、表正则化与同形异码率统计

保持与 JSONL 语料流水线完全兼容的子命令：

```bash
# 从语料统计构建 o/u、ö/ü 标准写法表
mn-orthography classes --text corpus/*.jsonl --out standard.json --min-count 20 --share 0.95

# 按标准写法表批量改写 JSONL 并输出 SHA256SUMS 与 report.json
mn-orthography standardize --standard standard.json --src a.jsonl b.jsonl --out-dir standardized

# 无参考文本同形异码率（每百蒙古文字母）
mn-orthography std-rate --standard standard.json --text eval=eval.jsonl:text

# 参考文本对齐的整页 OCR 同形异码率
mn-orthography ocr-rate --pages refs.jsonl --pred ocr=pred.jsonl

# MultiLexNorm 格式逐词评测
mn-orthography lexnorm predict --gold test.jsonl --method hybrid --out pred.hybrid.jsonl
mn-orthography lexnorm score --gold test.jsonl --pred hybrid=pred.hybrid.jsonl
```

---

## Rust 库接口

```rust
use mn_orthography::{Engine, CheckStatus};

let engine = Engine::embedded().unwrap();

// 1. 视觉等价正字法恢复
assert_eq!(engine.correct_text("ᠪᠢᠴᠢᠪᠥᠷᠢ ᠳᠣᠷᠠᠳ"), "ᠪᠢᠴᠢᠪᠦᠷᠢ ᠳᠤᠷᠠᠳ");

// 2. 完整语法格变体校对
assert_eq!(engine.correct_grammar("ᠭᠠᠵᠠᠷ\u{202f}ᠳᠤ"), "ᠭᠠᠵᠠᠷ\u{202f}ᠲᠤ");

// 3. 词典与形态核验
let checks = engine.check_text("ᠮᠣᠩᠭᠣᠯ\u{202f}ᠤᠨ ᠪᠢᠴᠢᠪᠥᠷᠢ");
assert_eq!(checks[0].status, CheckStatus::ValidStemAndSuffix);
assert_eq!(checks[1].status, CheckStatus::OrthographicMismatch);

// 4. 输入补全与下词预测
let candidates = engine.predict("ᠮᠤᠩᠭ", None, 5);
assert!(candidates.iter().any(|c| c.candidate.starts_with("ᠮᠣᠩᠭᠣᠯ")));
```

---

## 基准评测

在传统蒙古文同字异码基准集（`dev` 595 句，`test` 1,378 句 / 23,101 计分单元）上的无偏合成测试集（`synthetic`，规范写法取自未注入错误的原句）及全集表现，单核 CPU 推理耗时约 `0.31s`（约 `4,475 句/秒`）：

| 划分 | 系统 | Synthetic ERR | Synthetic F0.5 | Synthetic 同字异码率 (/100字母) | OCR F0.5 | 全集 Recall |
|---|---|---:|---:|---:|---:|---:|
| `dev` | 原样不改 | 0.0000 | 0.0000 | 1.1550 | 0.0000 | 0.0000 |
| `dev` | 多数票表 | 0.4845 | 0.8246 | 0.0693 | 0.5932 | 0.4549 |
| `dev` | 旧版语法矫正器 | 0.8763 | 0.9508 | 0.0578 | 0.9195 | 0.8784 |
| `dev` | 纯 LightGBM (`lgbm`) | 0.6495 | 0.7921 | 0.6240 | 0.3597 | 0.7647 |
| `dev` | 规律 + 词表 (`laws`) | 0.9639 | 0.9853 | 0.0116 | 0.9459 | 0.9569 |
| `dev` | **混合引擎 (`hybrid`)** | **0.9639** | **0.9853** | **0.0116** | **0.9459** | **0.9569** |
| `test` | 原样不改 | 0.0000 | 0.0000 | 1.2310 | 0.0000 | 0.0000 |
| `test` | 多数票表 | 0.4703 | 0.8162 | 0.1004 | 0.4762 | 0.4587 |
| `test` | 旧版语法矫正器 | 0.8835 | 0.9600 | 0.1110 | 0.8333 | 0.9033 |
| `test` | 纯 LightGBM (`lgbm`) | 0.6484 | 0.7974 | 0.5443 | 0.2619 | 0.7329 |
| `test` | 规律 + 词表 (`laws`) | **0.9275** | **0.9783** | **0.0581** | 0.7447 | 0.9069 |
| `test` | **混合引擎 (`hybrid`)** | 0.9253 | 0.9734 | 0.0687 | **0.7843** | **0.9121** |

- 在 `dev` 全集上，`hybrid` 取得 `ALL ERR = 0.9333`、`ALL F0.5 = 0.9690`（优于旧版矫正器的 `0.8784` / `0.9564`）。
- 在盲测 `test` 的无偏合成集上，`laws` 与 `hybrid` 分别达到 `F0.5 = 0.9783` 与 `0.9734`（残余错误率较旧版矫正器降低 `36%`–`38%`，同字异码率较原始文本降低约 `18–21` 倍）；在 `OCR` 噪声集上，融合 LightGBM 的 `hybrid` 比纯规律词表提升 `+3.96` 个 F0.5 百分点并取得最高全集召回率（`0.9121`）。

---

## 离线重训与模型导出

需要重新从语料与词典训练 LightGBM 树模型并生成 `data/orthography.bin.gz` 时，可使用 `scripts/train_models.py`（依赖 `lightgbm`、`mongol-norm`、`numpy`）：

```bash
python scripts/train_models.py \
  --corpus formal_and_web.jsonl \
  --dict-review dict_review.json \
  --cyrillic-tsv cyrillic_hudum.tsv \
  --out data/orthography.bin.gz
```

## 测试

```bash
cargo test --release
```

## 致谢与许可证

- 本项目采用 [Apache-2.0](LICENSE) 许可证开源。
- 传统蒙古文 UTN #57 / GB/T 25914-2023 字形等价计算通过 Cargo 依赖 [`mongol-norm`](https://github.com/Satsrag/mongol-norm)（MIT License）完成。
