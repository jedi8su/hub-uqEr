# 实验输出目录

运行实验后，各类产物按用途分开放置：

- `checkpoints/`：BiEncoder、CrossEncoder 的最优模型权重和验证集阈值。
- `logs/`：训练参数、逐轮指标、控制台输出、测试指标和对比结果。
- `figures/`：数据分布、相似度分布、模型对比和错误分析图表。

每次训练的配置与设备信息保存在对应的 `*_train.json`；评估指标保存在 `*_eval.json`。同名 `.log` 文件保留运行时输出，`*_steps.jsonl` 记录训练步级 loss，便于复现和画曲线。
