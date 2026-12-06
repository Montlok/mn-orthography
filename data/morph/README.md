# 形态规则表

| 文件 | 内容 |
|---|---|
| `suffixes.tsv` | 构形与高产构词词缀清单。`status=explicit` 为语法标准中明文规定的条目，`status=corpus` 为语料归纳后待核对的条目 |
| `residual.tsv` | 最近一次审计后，语料高频但规则表解释不了的词缀形式 |
| `factors.tsv` | 从语料挖掘并在独立语料上验证过的条件选择因子（和谐重置、连接元音、变体选择、词干属性），含两份语料的样本量与比例及采取的动作 |
| `hidden_n.tsv` | 隐 n 词干：同一词干既以元音收尾又以 ᠨ 收尾出现，两份语料都成立的词干 |
| `harmony_class.tsv` | 词干级和谐类：只含 ᠢ 的中性词干的实际类别，以及与表面元音相反的稳定例外（ᠳᠡᠰ 取阳性、ᠳᠠᠯᠠᠢ/ᠳᠠᠶᠢᠨ 取阴性、汉语与外来借词取阳性） |
| `misspelled_stems.tsv` | 表面类与词缀类相反、且字形混淆变体（ᠠ/ᠡ、ᠤ/ᠦ、ᠬ/ᠭ、词尾 ᠨ→ᠠ）在词表中更常见的词干——带语料证据的纠错对 |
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
python3 scripts/morph_harmony_class.py --discover /tmp/morph/A --validate /tmp/morph/B --types /tmp/morph/AB_types.tsv --out data/morph
```

运行时：`Engine::is_known_word_or_root` 在词表与词典都查不到时，以"已知词干 + 合法词缀链"作最后判定；`check` 输出的 `analysis` 字段给出最优切分，`valid_morphology` 状态表示该词仅由形态分析确认。

因子挖掘的做法：发现集与验证集来自不同分片；同一条件下主导选项一致且两边都 ≥95%、样本 ≥100 才记为 validated。
