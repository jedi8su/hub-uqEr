# 数据工具

- explore_data.py：统计当前 LCQMC split 的标签、句长并保存图表。
- download_data.py：可下载 AFQMC、LCQMC 和 BQ 的原始或采样数据。

当前项目已经包含 LCQMC 的 train、validation、test 文件，直接运行训练不需要重新下载。运行探索：

    python tools/explore_data.py --data_dir data/lcqmc --output_dir outputs/figures
