# 形态规则表

| 文件 | 内容 |
|---|---|
| `suffixes.tsv` | 构形与高产构词词缀清单。`status=explicit` 为语法标准中明文规定的条目，`status=corpus` 为语料归纳后待核对的条目 |
| `residual.tsv` | 最近一次审计后，语料高频但规则表解释不了的词缀形式 |
| `factors.tsv` | 从语料挖掘并在独立语料上验证过的条件选择因子（和谐重置、连接元音、变体选择、词干属性），含两份语料的样本量与比例及采取的动作 |
| `hidden_n.tsv` | 隐 n 词干：同一词干既以元音收尾又以 ᠨ 收尾出现，两份语料都成立的词干 |
| `harmony_class.tsv` | 词干级和谐类：只含 ᠢ 的中性词干的实际类别，以及与表面元音相反的稳定例外（ᠳᠡᠰ 取阳性、ᠳᠠᠯᠠᠢ/ᠳᠠᠶᠢᠨ 取阴性、汉语与外来借词取阳性） |
| `misspelled_stems.tsv` | 表面类与词缀类相反、且字形混淆变体（ᠠ/ᠡ、ᠤ/ᠦ、ᠬ/ᠭ、词尾 ᠨ→ᠠ）在词表中更常见的词干——带语料证据的纠错对 |
| `realset_candidates.tsv` | 真实误拼测试集的机器初筛（四分片）：`source` 为 `lookalike→…` 的是同字异码/ᠶᠢ 写法（可作编码测试集），`rejected` / `inconsistent` 的是待人工定稿的疑似误拼；在 `verdict` 列填 ok / fix:<正确形> / skip |
| `normalization.tsv` | 字形骨架聚类 + 范式证据选正字的产出：`kind=lookalike` 为异码/异写归一，`kind=misspelling` 为自动金标纠错对（含置信度、词次、分片数、相容/不相容分写证据、管线状态） |
| `compounds.tsv` | 正字能拆成两个名词性词干的复合词 |
| `segmentation_conflicts.tsv` | 同簇正字最优切分词干不一致的簇，用于审查切分错误与残留异码正字 |
| `stems.tsv.gz` | 归纳得到的运行时词干词典（词干、类别 V/N/A、范式规模、连接元音使用率），由 `morph-induce --lexicon-out` 生成，随库嵌入 |

列说明：`masculine`/`feminine` 为阳性、阴性基本形；`allomorphs` 列出其他变体及条件；`connect` 表示辅音结尾词干前是否插入连接元音；`attaches_to` 为可接的词干类别；`followed_by` 为可后接的词缀类别（接续表）；`stem_n_drop` 表示词干末 ᠨ 在该词缀前脱落；`harmony_after` 为 `front` 时其后词缀一律取阴性；`notes` 以 common / literary / rare / archaic 开头给出使用频度；`connect_after` 限定只有词干末字母在集合内时才出现连接元音；`gloss` 与 `allomorphs` 里的 "after …" 条件会被解析为前字母约束。

词干词典不手工维护：`mn-orthography morph-induce` 在词形频表上用期望最大化推断词干集合及其属性（动/名、连接元音使用率），范式复用度是主要信号。

生成、审计与词干归纳：

```
python3 scripts/morph_induce.py --corpus corpus.jsonl --out /tmp/morph
python3 scripts/morph_audit.py --rules data/morph/suffixes.tsv --induced /tmp/morph --out /tmp/morph/audit
mn-orthography morph-induce --counts /tmp/morph/types.tsv --out /tmp/morph/em
mn-orthography morph ᠪᠣᠯᠤᠭᠰᠠᠨ
python3 scripts/morph_factors.py --discover /tmp/morph/A --validate /tmp/morph/B --rules data/morph/suffixes.tsv --out /tmp/morph/factors
python3 scripts/morph_realset.py --splits /tmp/morph/A /tmp/morph/B /tmp/morph/C /tmp/morph/D --out data/morph/realset_candidates.tsv
python3 scripts/morph_clusters.py --splits /tmp/morph/A /tmp/morph/B /tmp/morph/C /tmp/morph/D --out data/morph
python3 scripts/morph_harmony_class.py --discover /tmp/morph/A --validate /tmp/morph/B --types /tmp/morph/AB_types.tsv --out data/morph
```

运行时：`Engine::is_known_word_or_root` 在词表与词典都查不到时，以"已知词干 + 合法词缀链"作最后判定；`check` 输出的 `analysis` 字段给出最优切分，`valid_morphology` 状态表示该词仅由形态分析确认。

因子挖掘的做法：发现集与验证集来自不同分片；同一条件下主导选项一致且两边都 ≥95%、样本 ≥100 才记为 validated。

## 验证记录

| 项目 | 发现集 A（分片 00000） | 验证集 B（00011） | 新增 C（00005） | 新增 D（00017） |
|---|---|---|---|---|
| 词形数（词次 ≥3） | 86.8k | 49.2k | 49.4k | 52.5k |
| 分写约定 | MVS 作分写符 | 空格 | 空格 | 空格 |
| 因子一致性 | 挖掘 | 490 条 validated | 486/490 成立 | 486/490 成立 |
| 正式管线形态分析覆盖（词次） | — | — | 93.3% | 93.3% |
| 仅旧词表放行 | — | — | 2.7% | 2.7% |
| 拒绝 | — | — | 0.2% | 0.3% |

词干词典只由 A+B 归纳；C、D 完全未参与。C/D 上被拒绝的高频词形以真实错误为主（和谐违例 ᠮᠡᠳᠡᠨᠠ / ᠢᠷᠡᠵᠤ、乱码 ᠰᠡᠢᠢᠠ、旧拼法 ᠴᠤᠬᠴᠠᠵᠢᠭᠤᠯᠤᠬᠰᠠᠨ）。四条未在 C/D 上复现的因子均为小样本（n<600）或切分伪影，未进规则表。

### 错误模型候选（`Grammar::edit_neighborhood` / `candidates`）

加权字形编辑（齿形字母增删替换、ᠤ/ᠦ、ᠣ/ᠥ、ᠬ/ᠭ、ᠲ/ᠳ、ᠶ/ᠢ、借词字母、整词阴阳翻转；词尾 ᠠ/ᠡ↔ᠨ 与 ᠬ↔ᠭ 按语料证据降价）与形态接受复合。
在 `fix` 里只作兜底：折叠词表给不出候选时才启用，因此能覆盖词表外的屈折形式，而不与词表候选竞争。

- 语料挖出的 20 对词干纠错（`misspelled_stems.tsv`），无上下文 top-1 14/20、top-3 18/20。
- 合成噪声基准（均匀随机编辑，`mn_noisy_v1` test）上与词表方案持平；新增的少量"误改"经核对多为金标残留错误（ᠨᠠᠢᠭᠡᠮ→ᠨᠡᠢᠭᠡᠮ 等和谐违例）。
- 尝试过把形态特征加入 LightGBM 重排并重训（23 维）：自身验证集 top-1 0.930，但基准盲测下降，已回退到 20 维模型；合成训练噪声与真实错误分布不一致是主要原因，真实误拼测试集是下一步前提。
