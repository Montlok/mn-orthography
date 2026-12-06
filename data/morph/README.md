# 形态规则表

| 文件 | 内容 |
|---|---|
| `suffixes.tsv` | 构形与高产构词词缀清单。`status=explicit` 为语法标准中明文规定的条目，`status=corpus` 为语料归纳后待核对的条目 |
| `residual.tsv` | 最近一次审计后，语料高频但规则表解释不了的词缀形式 |

列说明：`masculine`/`feminine` 为阳性、阴性基本形；`allomorphs` 列出其他变体及条件；`connect` 表示辅音结尾词干前是否插入连接元音；`attaches_to` 为可接的词干类别；`followed_by` 为可后接的词缀类别（接续表）。

生成与审计：

```
python3 scripts/morph_induce.py --corpus corpus.jsonl --out /tmp/morph
python3 scripts/morph_audit.py --rules data/morph/suffixes.tsv --induced /tmp/morph --out /tmp/morph/audit
```
