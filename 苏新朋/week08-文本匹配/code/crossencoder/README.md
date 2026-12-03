# CrossEncoder 训练

CrossEncoder 将两个句子拼接，输入共享的 MacBERT，再用分类头预测相似或不相似。每对文本都需要一次联合前向，因此它适合与 BiEncoder 召回配合，也可以在 LCQMC 上做成对分类对照。

    python crossencoder/train.py --epochs 3 --num_hidden_layers 4 --batch_size 32 --seed 42
    python crossencoder/evaluate.py --ckpt outputs/checkpoints/crossencoder_best.pt --split test

训练默认从 data/lcqmc 读取样本，按 validation weighted F1 选 checkpoint。test 仅用于最终评估。
