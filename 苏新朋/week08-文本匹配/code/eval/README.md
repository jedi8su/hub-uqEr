# 评估与错误分析

本目录提供：

- compare_methods.py：在同一 LCQMC split 上比较词面方法与 Bi/Cross checkpoint。
- eval_same_subset.py：在固定随机子集上重评 BERT 方法，保证样本完全一致。
- analyze_badcases.py：拆解误报和漏报，导出典型错误。

训练完成后，在 code/ 下运行：

    python eval/compare_methods.py --split test
    python eval/eval_same_subset.py --split test --n_samples 200 --seed 42
    python eval/analyze_badcases.py --split test

不要用 test 选择 checkpoint 或调阈值。BiEncoder 阈值从 checkpoint 读取，checkpoint 在 validation 上选出。
