# BiEncoder 训练

BiEncoder 使用共享的 MacBERT 编码器分别处理句子 A 和 B，Mean Pooling 后得到归一化向量。Cosine 直接使用句对标签；Triplet 训练使用 anchor、positive、negative 三元组。

    python biencoder/train.py --loss cosine --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
    python biencoder/train.py --loss triplet --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42

数据默认从 data/lcqmc 读取，模型默认从项目根目录 pretrain_models/chinese-macbert-base 读取。训练在 validation 上选 checkpoint 和阈值，最佳模型保存到 outputs/checkpoints/，日志保存到 outputs/logs/。

最终测试：

    python biencoder/evaluate.py --ckpt outputs/checkpoints/biencoder_cosine_best.pt --split test
