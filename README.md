# Paper Rank

Paper Rank 在 Paper-Agent 的检索与阅读之间重排论文。上游负责多源检索、去重和语义筛选。新增模块按来源顺序、标题摘要与引文关系对通过筛选的候选排序，再把前 K 篇交给原有阅读节点。

## 在线工作台

- 使用独立账号创建调研，查看自己的会话与产物。管理员在「账号」页创建成员，在「系统配置」维护模型。[登录工作台](https://43.142.246.252/login)
- 两个固定案例支持匿名查看先读清单、引文图和随机游走。[RDMA 回放](https://43.142.246.252/sessions?walk=rdma) · [FewRel 回放](https://43.142.246.252/sessions?walk=fewrel)

## 快速开始

独立排序只需 Python 3.10+。这个离线示例使用虚构论文，输出逐篇排序与引文依据。

```bash
python -m unittest test_ranker
python paper_agent_bridge.py --topic "citation graph for research papers" --input examples/demo-papers.json --offline --output work/demo.json
```

要启动带可视化的 Paper-Agent 工作台，请准备 Python 3.12、uv、Node.js 22 和 npm。首次安装需要联网，之后两个快照可离线回放。

```bash
python workbench.py setup
python workbench.py serve
```

- [RDMA 回放](http://127.0.0.1:8786/sessions?walk=rdma)展示 21 篇候选中的先读五篇。点第三篇，能看到原序第 17、结合文本后第 16、加入引用图后第 3。
- [FewRel 回放](http://127.0.0.1:8786/sessions?walk=fewrel)使用 107 篇固定候选，支持查看引文图、访问概率和读者路径。
- [会话工作台](http://127.0.0.1:8786/sessions)可发起新的调研。在线运行需要可访问论文源和已配置的模型服务。模型凭据在本机工作台设置。

服务器可以启用独立账号。成员只访问自己的会话与产物，管理员在「账号」页建号并维护模型配置。初始化与 HTTPS 接入方式见 [部署说明](DEPLOYMENT.md#启用独立账号)。

## 排序方法

1. 用 TF-IDF 计算问题与标题、摘要的相似度。将文本排名和原顺序做等权倒数排名融合，归一化为重启分布 $p$。
2. 在候选论文之间建图。直接引用从引用者指向被引者。共享至少两条参考文献的论文增加双向边。
3. 以 75% 的概率沿加权边转移，以 25% 的概率按 $p$ 重启。没有出边的状态按 $p$ 跳转。迭代得到稳态分布 $\pi$。
4. 以 $0.65p + 0.35\pi$ 重排有连接的候选。完全孤立的论文保留融合名次。

## 测试集结果

用 CSFCube 人工判断评价 26 个测试查询，每种方法使用同一候选池。nDCG@5 同时衡量前五篇的分级相关性与排序位置。

| 方法 | nDCG@5 | 前五篇中平均高相关篇数 |
|---|---:|---:|
| SPECTER 来源顺序 | 0.449 | 1.81 |
| BM25 | 0.427 | 1.73 |
| TF-IDF | 0.454 | 1.85 |
| 来源与文本融合 | **0.523** | **2.19** |
| 融合后加入直接引用 | 0.467 | 2.04 |
| 融合后加入直接引用和共同参考 | 0.492 | 2.04 |

完整图方法相对无图融合有 8 个查询提高、4 个持平、14 个下降。平均差为 −0.031，按查询种子重采样的 95% 区间为 [−0.075, 0.014]。[实验协议](PROTOCOL.md) · [统计结果](results/summary.json)

## 代码与复现

| 路径 | 用途 |
|---|---|
| `ranker.py` | 文本排序、建图、个性化 PageRank |
| `paper_agent_bridge.py` | 对候选文件执行排序 |
| `integration/` | 固定上游版本、增量补丁、新增 Vue 组件和服务 |
| `results/walk/` | RDMA 和 FewRel 的回放快照 |
| `run.py`、`scripts/` | 重算实验、处理数据和审计结果 |
| `deployment/` | Linux 用户服务模板 |

安装器下载固定版 Paper-Agent，验证哈希后应用补丁。完整实验复算使用课程提交包中的冻结 `data/` 和 `sources/`，解压后可执行 `python run.py --out work/reproduction`。使用脚本重新抓取数据时，OpenAlex 的更新可能造成差异。实验附页使用完整结果目录，随课堂提交包提供。[部署与课堂展示](DEPLOYMENT.md) · [来源与署名](NOTICE.md)
