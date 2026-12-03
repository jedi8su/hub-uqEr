# LCQMC 实验数据

本项目使用从 week8 教学快照复制的 LCQMC 采样数据。训练文件由 train_sample_30k.jsonl 改名为 train.jsonl，以符合各训练脚本默认约定。

| 文件 | 条数 | 正例 | 负例 |
|---|---:|---:|---:|
| train.jsonl | 30,000 | 17,525 | 12,475 |
| validation.jsonl | 8,802 | 4,402 | 4,400 |
| test.jsonl | 12,500 | 6,250 | 6,250 |

字段：sentence1、sentence2、label。label=1 表示相似，label=0 表示不相似。

validation 用于选 checkpoint 和阈值；test 留作最终报告。运行脚本前不要把 test 用于训练或超参数选择。
