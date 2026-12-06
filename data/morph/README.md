# 形态数据

| 文件 | 内容 |
|---|---|
| `suffixes.tsv` | 词缀表：形式、位置类、连接元音、接续、前字母条件、词干末 ᠨ 脱落、和谐重置 |
| `stems.tsv.gz` | 词干词典：词干、类别（V 动词 / N 名词 / A 两用）、范式规模、连接元音使用率 |
| `normalization.tsv.gz` | 写法归一表：异写 → 正字，类别 m（误拼）/ l（同形异码） |

重建：

```
python3 scripts/morph_induce.py --corpus corpus.jsonl --out work/
mn-orthography morph-induce --counts work/types.tsv --out work/em --lexicon-out data/morph/stems.tsv.gz
python3 scripts/morph_clusters.py --splits work/ --out work/clusters
```

列说明见各文件表头；`suffixes.tsv` 的 `gloss` 与 `allomorphs` 中的 "after …" 会被解析为前字母约束。
