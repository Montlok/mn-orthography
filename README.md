# mn-orthography

传统蒙古文同形异码元音（`o/u`、`ö/ü`）等价类建表、文本正字法正则化与同形异码率度量工具。仅依赖 Python 标准库，支持 Python 3.10 及以上版本。

## 背景

传统蒙古文中，`ᠣ`（`U+1823`，`o`）与 `ᠤ`（`U+1824`，`u`）字形一致，`ᠥ`（`U+1825`，`ö`）与 `ᠦ`（`U+1826`，`ü`）字形一致。同一词形在不同文本来源中可能以不同码位组合记录，呈现出视觉相同而底层码位不同的同形异码现象。

可通过 `mn_orthography.translit.tr` 将传统蒙古文码位转写为拉丁字母以直观区分：

```python
>>> from mn_orthography.translit import tr
>>> tr("\u182c\u1823\u1828\u1822"), tr("\u182c\u1824\u1828\u1822")
('qoni', 'quni')
```

## 等价类与标准写法表

1. **书写单元切分**：文本按空白字符、`MVS`（`U+180E`）、`NNBSP`（`U+202F`）与 `NBSP`（`U+00A0`）切分为独立单元（词干与各附加成分分别作为独立单元），并剥离单元两端 `U+1820–U+18AA` 范围外的标点与符号。
2. **同形折叠归并**：对含 `o`、`u`、`ö`、`ü` 的单元，将 `u → o`、`ü → ö` 映射后归入同一等价类。
3. **主导写法判定**：当某一等价类在建表语料中的总频次达到 `min_count`（默认 `20`），且最高频写法的占比达到 `share`（默认 `0.95`）时，该等价类记为可判定类，其最高频写法作为该类的标准写法写入表文件。其余单元在正则化时保持原样。

表文件 JSON 结构：

```json
{
  "min_count": 20,
  "share": 0.95,
  "standard": {
    "<折叠键>": "<标准写法>"
  }
}
```

## 同形异码率度量

指标定义为每 100 个蒙古文字母（`U+1820–U+18AA`）中发生 `o↔u` 或 `ö↔ü` 偏移的字母数，分别输出两组分项与总计：

- **基于标准写法表度量（`std_rate`）**：在可判定等价类的单元内，逐位比对文本写法与标准写法，记录不一致的 `o/u`、`ö/ü` 次数及方向分布；分母为待测文本的全部蒙古文字母总数。
- **基于参考文本对齐度量（`rate ocr`）**：文本经 `NFC` 归一化并清理 `FVS1..FVS4`、`ZWJ`、`ZWNJ`（`MVS`、`NNBSP`、`NBSP` 归并为空格）后，先使用 `difflib` 对齐词序列，再在替换段（长度 ≤ 400 字符）内按最小编辑距离对齐字符，统计参考字母对齐到同组另一元音字母的次数及方向分布；分母为参考文本的蒙古文字母总数。

## 命令行用法

输入文件格式均为 UTF-8 JSONL（每行一个 JSON 对象）。可在仓库根目录直接运行，或先执行 `pip install .`。

### 1. 构建标准写法表

统计输入 JSONL 中 `text` 字段的单元分布并导出标准写法表：

```bash
python -m mn_orthography.classes --text corpus/*.jsonl --out standard.json --min-count 20 --share 0.95
```

标准输出打印汇总 JSON：`classes`（等价类总数）、`classes_with_several_spellings`（存在多种写法的等价类数）、`decidable_classes`（可判定等价类数）、`word_tokens`（含目标元音的单元总频次）、`word_tokens_in_decidable_classes`（可判定类覆盖的单元频次占比）。

### 2. 文本正字法正则化

按标准写法表对 JSONL 文件中的 `text` 字段执行正则化：

```bash
python -m mn_orthography.standardize --standard standard.json --src corpus/a.jsonl corpus/b.jsonl --out-dir standardized
```

可判定等价类的单元替换为标准写法，分隔符、标点及 JSON 对象中的其余字段原样保留。结果按原文件名原子写入 `--out-dir`（经 `.part` 临时文件重命名），同时生成 `SHA256SUMS` 校验文件与包含各文件 `docs`、`words_changed`、`letters_changed` 统计的 `report.json`。

### 3. 基于标准写法表统计同形异码率

`--text` 参数格式为 `名称=路径:字段名`：

```bash
python -m mn_orthography.std_rate --standard standard.json --text eval=eval.jsonl:text pred=pred.jsonl:hypothesis
```

每项输出一行 JSON，包含 `texts`、`letters`、`rate_per_100_letters`、`ou_per_100_letters`、`oeue_per_100_letters`、`misused`、`decided_share` 与 `direction`（键格式为 `标准字母>文本字母`）。

### 4. 基于参考文本对齐统计同形异码率

参考文件每行包含 `{"id", "text"}`，待测文件每行包含 `{"id", "hypothesis"}`，按非空参考页的 `id` 配对：

```bash
python -m mn_orthography.rate ocr --pages refs.jsonl --pred model=pred.jsonl
```

每项输出一行 JSON，包含 `pages`、`letters`、`ou_*` 与 `oeue_*` 分项（`per_100_letters`、`per_occurrence`、`misused`、`occurrences`）、合计 `rate_per_100_letters` 以及 `direction`（键格式为 `参考字母>输出字母`）。

### 5. 拉丁转写辅助查看

将蒙古文码位输出管道化转写为拉丁字母以便终端排查：

```bash
python -m mn_orthography.std_rate --standard standard.json --text pred=pred.jsonl:hypothesis \
  | python -c "import sys; from mn_orthography.translit import tr; print(tr(sys.stdin.read()), end='')"
```

## 测试

```bash
pip install -e ".[test]"
python -m pytest -q
```

## 许可证

Apache-2.0，见 [LICENSE](LICENSE)。
