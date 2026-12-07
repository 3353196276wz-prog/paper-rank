# rerank/ — 任务 1：统计重排 ⊕ LLM 判定的对照实验

独立的对照实验包，回答一个问题：在原系统之外加一种「jieba + BM25/TF-IDF 统计重排」，再和原系统依赖的 LLM 判定用 RRF 融合，效果和成本各是多少。

**原系统没有被修改。** 本包只读地导入原系统的 `ranker.py`（作为参照路线）和 `run.metrics`（仅用于核对指标实现）。`original_files.sha256.json` 记录了建立本目录之前 44 个原文件的 SHA-256，`benchmark` 每次运行都会重新核对。

交付物在 [`output/任务1_交付.md`](output/任务1_交付.md)（网页版 `任务1_交付.html`）。

## 三路

| 路 | 定义 | 每查询 LLM 调用 |
|---|---|---:|
| ① 纯LLM | 上游 Paper-Agent 的语义过滤，原样复刻：每 20 篇一批，模型返回保留的序号，保留者维持来源顺序 | 6.38 |
| ② 纯统计 | jieba 分词 → BM25F 与 TF-IDF 各出一个名次 → RRF 融合。不用标签，不用 LLM | 0 |
| ③ 混合 | 用 ② 粗排，只把前 20 篇交给 LLM 精判（正好一批），再用 RRF 融合统计名次与 LLM 名次，输出融合排序 JSON | 1.00 |

可选的第四路是朴素贝叶斯相关分类器，一共试了四种形式：伯努利 / 多项式 × 按查询词取特征 / 候选整袋词，其中「多项式 + 候选整袋词」就是课件里 `MultinomialNB` 的做法。四种都只用 dev 标签训练、按种子留一交叉验证选权重；它们在测试集上都没有带来统计上可靠的提升，所以没有进入最终的混合路（见交付文档附录 A2）。

## 复现

在 `paper-rank-main/` 下执行：

```bash
python -m pip install jieba tiktoken matplotlib markdown && python -m rerank.benchmark --all
```

有冻结的 `data/papers.json` 时优先使用，否则用 `rerank/data/`（缺失时自动从 CSFCube 固定版本重建，需要联网）。LLM 判定读 `cache/llm/judgments.json` 里的缓存，不需要 API Key。输出见 `output/`：

| 文件 | 内容 |
|---|---|
| `任务1_交付.md` / `.html` | 一句话结论、三路对比表、复现命令、3 条备答、附录 |
| `method.png` / `.svg` | 方法示意图（数字取自 `results.json`） |
| `three_way_table.csv` | 对比表，可直接贴进表格软件 |
| `results.json` | 全部数字：分数、置信区间、成本、敏感性、数据与文件校验 |
| `per_query.csv` | 每个查询、每条路的指标 |
| `rankings/<查询>.json` | 融合排序 JSON：各路名次、混合排序、人工等级、RRF 分数 |

`python -m rerank.benchmark --split dev` 把 dev 集的结果写到 `output/dev/`。

## LLM 判定是怎么来的

`llm_judge.py` 里的系统提示词、消息格式、批大小（20）、摘要截断（1000 字符）和分析回答的正则都与上游 `src/graph/search_node.py`（版本 b0a04dda）一致，所以「纯LLM」一路测量的就是原系统实际依赖的那次判定。

- 现有缓存由 GLM-5.4 产生（经 ZCode 子智能体逐批阅读任务文件作答），共 198 个批次：测试集 166 个「全部候选」批次 + 26 个「级联」批次，另有 1 个 dev 试点查询的 6 个批次。子智能体只被允许读取任务文件，不接触人工标注。
- 换成部署使用的模型：设置 `RERANK_LLM_API_KEY`（可选 `RERANK_LLM_BASE_URL`、`RERANK_LLM_MODEL`），运行 `python -m rerank.llm_judge api`，再跑复现命令。API 模式会记录服务端返回的真实 token 用量。
- 用其他智能体重新判定：`python -m rerank.llm_judge emit --force` 写出任务文件，回答写入 `cache/llm/answers/`，然后 `python -m rerank.llm_judge ingest`。
- `python -m rerank.llm_judge status` 查看还差多少批次。

## 代码

| 文件 | 作用 |
|---|---|
| `tokenize.py` | jieba 分词与停用词（NLTK 英文表 + 常用中文停用词） |
| `scoring.py` | BM25F、TF-IDF、朴素贝叶斯相关分类器（伯努利与多项式）、RRF；只用标准库 |
| `routes.py` | 三条路的组成：统计重排、LLM 保留序、RRF 融合、级联，以及 `ranking_json` |
| `llm_judge.py` | LLM 判定：提示词、解析、缓存、token 计数，emit / ingest / api / status |
| `benchmark.py` | 对比实验：指标、bootstrap 区间、成本、敏感性，写出全部结果 |
| `build_data.py` | 没有 `data/` 时，用项目自带的 `scripts/prepare_csfcube.py` 重建到 `rerank/data/` |
| `resolve_citations.py` | 用项目自带的解析器补 OpenAlex 参考文献（给原系统的图方法用） |
| `make_figure.py` / `make_report.py` | 由 `results.json` 生成示意图与交付文档 |
| `test_rerank.py` | `python -m unittest rerank.test_rerank`；装了 scikit-learn 时还会核对多项式朴素贝叶斯与 `MultinomialNB` 的数值是否一致 |

统计重排的超参数（BM25F 的 k1、标题权重、RRF 的 k = 60、级联取前 20 篇）都是事先固定的常用值，没有在测试集上调过；附录里的事后敏感性分析只用于说明结论稳健。

`build_data.py` 的下载走多个 jsDelivr 节点再回退到 GitHub Contents API：本机到 `raw.githubusercontent.com` 不通，而 jsDelivr 对个别文件会 301 到那里。
