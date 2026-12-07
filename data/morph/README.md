# 形态数据

| 文件 | 内容 |
|---|---|
| `suffixes.tsv` | 词缀表：阳性与阴性形式、变体、位置类、连接元音、接续类别、词干末 `ᠨ` 脱落与和谐重置 |
| `stems.tsv.gz` | 词干词典：词干、词类（`V` 动词 / `N` 名词 / `A` 兼类）、范式规模、连接元音比例 |
| `normalization.tsv.gz` | 写法归一表：异写与正字映射及类别（`m` 误拼 / `l` 同形异码） |
| `valency.tsv` | 动词配价表：多分片后验上界归纳的高置信不及物动词词根与支配格类别 |

重建命令：

```bash
python3 scripts/morph_induce.py --corpus corpus.jsonl --out work/
mn-orthography morph-induce --counts work/types.tsv --out work/em --lexicon-out data/morph/stems.tsv.gz
python3 scripts/morph_clusters.py --splits work/ --out work/clusters
python3 scripts/grammar_valency.py --shards corpus.jsonl --out data/morph/valency.tsv
```

