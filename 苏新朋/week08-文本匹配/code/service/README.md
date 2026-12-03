# 服务演示

MatchService 将模型包装为三个接口：

- match(a, b)：计算相似度并按阈值给出标签。
- search(query, k)：把文档编码后缓存，检索 query 的 Top-K 近邻。
- merge(events)：将相似事件分组并把边界样本放入人工复核。

演示使用 LCQMC 样本：

    python service/demo.py --split test --k 3

默认加载 outputs/checkpoints/biencoder_cosine_best.pt。模型或 checkpoint 不可用时，服务会标记 degraded 并使用字符 Jaccard 兜底；兜底分数不能当作 MacBERT 模型结果。
