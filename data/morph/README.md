# 形态规则表

| 文件 | 内容 |
|---|---|
| `suffixes.tsv` | 构形与高产构词词缀清单。`status=explicit` 为语法标准中明文规定的条目，`status=corpus` 为语料归纳后待核对的条目 |
| `residual.tsv` | 最近一次审计后，语料高频但规则表解释不了的词缀形式 |

列说明：`masculine`/`feminine` 为阳性、阴性基本形；`allomorphs` 列出其他变体及条件；`connect` 表示辅音结尾词干前是否插入连接元音；`attaches_to` 为可接的词干类别；`followed_by` 为可后接的词缀类别（接续表）；`stem_n_drop` 表示词干末 ᠨ 在该词缀前脱落；`harmony_after` 为 `front` 时其后词缀一律取阴性；`notes` 以 common / literary / rare / archaic 开头给出使用频度。

词干词典不手工维护：`mn-orthography morph-induce` 在词形频表上用期望最大化推断词干集合及其属性（动/名、连接元音使用率），范式复用度是主要信号。

生成、审计与词干归纳：

```
python3 scripts/morph_induce.py --corpus corpus.jsonl --out /tmp/morph
python3 scripts/morph_audit.py --rules data/morph/suffixes.tsv --induced /tmp/morph --out /tmp/morph/audit
mn-orthography morph-induce --counts /tmp/morph/types.tsv --out /tmp/morph/em
mn-orthography morph ᠪᠣᠯᠤᠭᠰᠠᠨ
```
