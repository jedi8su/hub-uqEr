# 词面基线

三种无需微调 MacBERT 的基线，用来给 LCQMC 匹配实验建立参照：

- 编辑距离与字符 Jaccard：比较字符串字符重叠。
- BM25：使用词项频率、逆文档频率和长度归一化打分。
- TF-IDF + LinearSVC：在字符 n-gram 特征上训练线性分类器。

从 code/ 运行：

    python baseline/edit_distance.py --split test
    python baseline/bm25.py --split test
    python baseline/tfidf_svm.py --split test

每个基线只在 validation 上标定阈值；`--split test` 会固定使用该阈值做最终评估，test 标签不参与调参。省略 `--split test` 时仅评估 validation。基线的阈值量纲可能不同，不能直接把 BM25 原始分与余弦分数比较。
