# EuroSAT MLP Homework

NumPy 手写三层 MLP，用于 EuroSAT RGB 遥感图像 10 类土地覆盖分类。

本项目满足：

1. 不使用 PyTorch、TensorFlow、JAX 等自动微分框架。
2. 使用手写前向传播、反向传播和参数更新。
3. 包含数据加载与预处理、模型定义、训练循环、测试评估、超参数查找五个模块。
4. 支持自定义隐藏层大小、至少两种激活函数切换、SGD、学习率衰减、交叉熵损失、L2 正则、最优权重保存、测试集评估、混淆矩阵、第一层权重可视化和错例分析。

## 环境依赖


1. `numpy`
2. `Pillow`
3. `matplotlib`
4. `scikit-learn`

## 项目结构

```text
DL/
├── hw1.md
├── README.md
├── src/
│   ├── activations.py
│   ├── dataset.py
│   ├── layers.py
│   ├── losses.py
│   ├── metrics.py
│   ├── model.py
│   ├── optim.py
│   ├── pipeline.py
│   ├── trainer.py
│   ├── utils.py
│   └── visualize.py
├── scripts/
│   ├── train.py
│   ├── evaluate.py
│   └── search.py
└── outputs/
```

## 实现顺序

1. 数据模块：扫描类别目录、做分层划分、完成归一化、batch 生成和可选数据增强。
2. 模型模块：实现 `Linear`、激活函数、Dropout、`MLP` 组网。
3. 训练模块：实现 `SoftmaxCrossEntropyLoss`、反向传播、SGD、学习率衰减、L2 正则、梯度裁剪、验证集最优保存和 early stopping。
4. 评估模块：加载最优权重，在测试集上输出 accuracy、balanced accuracy、per-class accuracy 和 confusion matrix。
5. 分析模块：导出训练曲线、第一层权重可视化、测试错例图。
6. 搜索模块：用 `search.py` 做网格搜索或随机搜索，记录不同超参数组合的表现。

## 运行命令

下面命令默认在 `/home/gmemory/DL` 下执行。

### 1. 标准训练

```bash
/home/gmemory/miniconda3/envs/sopm_py310/bin/python scripts/train.py \
  --data-dir /home/gmemory/DL/EuroSAT_RGB \
  --run-name eurosat-mlp-baseline \
  --hidden-dims 512,128 \
  --activation relu \
  --dropout 0.1 \
  --epochs 30 \
  --batch-size 128 \
  --lr 0.01 \
  --weight-decay 1e-4 \
  --momentum 0.9 \
  --scheduler step \
  --step-size 10 \
  --gamma 0.5 \
  --train-augment \
  --cache-images
```

### 2. 快速烟雾测试

只取少量数据检查流程，不用于最终结果：

```bash
/home/gmemory/miniconda3/envs/sopm_py310/bin/python scripts/train.py \
  --data-dir /home/gmemory/DL/EuroSAT_RGB \
  --run-name eurosat-smoke \
  --subset-fraction 0.02 \
  --epochs 2 \
  --batch-size 64 \
  --hidden-dims 128,64 \
  --lr 0.01 \
  --train-augment
```

### 3. 加载最优模型做测试评估

```bash
/home/gmemory/miniconda3/envs/sopm_py310/bin/python scripts/evaluate.py \
  --checkpoint /home/gmemory/DL/outputs/experiments/eurosat-mlp-baseline/checkpoints/best_model.npz \
  --split test
```

### 4. 网格搜索或随机搜索

网格搜索：

```bash
/home/gmemory/miniconda3/envs/sopm_py310/bin/python scripts/search.py \
  --search-name eurosat-grid \
  --mode grid \
  --max-runs 8 \
  --epochs 15 \
  --batch-size 128 \
  --activation-options relu,tanh \
  --hidden-dims-options '256,64;512,128;512,256' \
  --lr-options 0.03,0.01,0.003 \
  --weight-decay-options 0.0,0.0001,0.001 \
  --dropout-options 0.0,0.1 \
  --train-augment
```

随机搜索：

```bash
/home/gmemory/miniconda3/envs/sopm_py310/bin/python scripts/search.py \
  --search-name eurosat-random \
  --mode random \
  --max-runs 10 \
  --epochs 15 \
  --batch-size 128 \
  --train-augment
```

## 结果输出

每次训练会生成：

```text
outputs/experiments/<run_name>/
├── checkpoints/
│   └── best_model.npz
├── figures/
│   ├── confusion_matrix.png
│   ├── first_layer_weights.png
│   ├── misclassified_examples.png
│   └── training_curves.png
└── logs/
    ├── config.json
    ├── history.csv
    ├── history.json
    ├── summary.json
    └── training_summary.json
```

`scripts/evaluate.py` 会额外输出：

```text
outputs/experiments/<run_name>/evaluation/
├── figures/
│   ├── test_confusion_matrix.png
│   ├── test_first_layer_weights.png
│   └── test_misclassified_examples.png
└── logs/
    └── test_metrics.json
```

`scripts/search.py` 会输出：

```text
outputs/searches/<search_name>/
├── results.csv
├── results.json
└── search_space.json
```
## 说明
### 1. 自动微分与反向传播


1. `src/layers.py` 中手写 `Linear.backward`
2. `src/activations.py` 中手写激活函数反向传播
3. `src/losses.py` 中手写 `SoftmaxCrossEntropyLoss.backward`
4. `src/model.py` 中通过层级反向调用完成全网络反传

### 2. 五个代码模块


1. 数据加载与预处理：`src/dataset.py`
2. 模型定义：`src/layers.py`, `src/activations.py`, `src/model.py`
3. 训练循环：`src/trainer.py`, `src/optim.py`
4. 测试评估：`src/metrics.py`, `scripts/evaluate.py`
5. 超参数查找：`scripts/search.py`

### 3. 模型与优化细节

1. 自定义隐藏层大小：`--hidden-dims`
2. 两种以上激活函数：`relu`, `leaky_relu`, `tanh`, `sigmoid`
3. SGD：`src/optim.py`
4. 学习率衰减：`constant`, `step`, `cosine`
5. 交叉熵损失：`src/losses.py`
6. L2 正则：`weight_decay`
7. 验证集最优权重自动保存：`Trainer.fit`

### 4. 参数查找


1. 支持网格搜索和随机搜索
2. 可搜索学习率、隐藏层大小、正则强度、激活函数、dropout
3. 自动记录每组实验结果

### 5. 测试评估



1. 导入训练好的最优模型权重
2. 输出测试集 accuracy
3. 计算并保存 confusion matrix

### 6. 图说明


1. 训练/验证 loss 曲线：`training_curves.png`
2. 验证 accuracy 曲线：`training_curves.png`
3. 第一层权重可视化：`first_layer_weights.png`
4. 错例分析图：`misclassified_examples.png`

