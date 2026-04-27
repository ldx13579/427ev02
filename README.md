# 基于ResNet的遥感图像地物分类系统

本项目实现了一个基于ResNet-50的遥感图像地物分类系统，支持高分辨率多光谱遥感影像，通过ImageNet预训练模型进行迁移学习，在少量标注样本下提升分类精度并防止过拟合。

## 功能特点

- **深度神经网络**: 使用50层残差网络(ResNet-50)进行图像分类
- **迁移学习**: 利用ImageNet预训练模型进行迁移学习，适应少量标注样本场景
- **多光谱支持**: 支持普通RGB图像和多光谱遥感影像
- **防止过拟合**: 集成多种防止过拟合机制，包括Dropout、L2正则化、早停等
- **数据增强**: 支持丰富的数据增强策略，提升模型泛化能力
- **完整工具链**: 提供训练、评估、预测完整功能

## 项目结构

```
427ev02/
├── __init__.py           # 项目初始化文件
├── requirements.txt      # Python依赖包列表
├── config/
│   ├── __init__.py       # 配置模块初始化
│   └── config.py         # 配置参数定义
├── data/
│   ├── __init__.py       # 数据模块初始化
│   ├── dataset.py        # 数据集定义
│   └── transforms.py     # 数据变换和增强
├── models/
│   ├── __init__.py       # 模型模块初始化
│   └── resnet.py         # ResNet-50模型定义
├── train.py              # 训练脚本
├── evaluate.py           # 评估脚本
└── predict.py            # 预测脚本
```

## 安装依赖

```bash
pip install -r requirements.txt
```

## 数据准备

### 数据目录结构

项目期望的数据目录结构如下：

```
data/
├── train/                # 训练集
│   ├── 建筑物/
│   ├── 农田/
│   ├── 水体/
│   ├── 林地/
│   ├── 草地/
│   ├── 道路/
│   └── 裸地/
├── val/                  # 验证集
│   ├── 建筑物/
│   ├── 农田/
│   ├── 水体/
│   ├── 林地/
│   ├── 草地/
│   ├── 道路/
│   └── 裸地/
└── test/                 # 测试集
    ├── 建筑物/
    ├── 农田/
    ├── 水体/
    ├── 林地/
    ├── 草地/
    ├── 道路/
    └── 裸地/
```

### 支持的图像格式

- PNG (.png)
- JPEG (.jpg, .jpeg)
- TIFF (.tif, .tiff)

### 类别定义

默认支持以下7个类别：

| 类别 | 说明 |
|------|------|
| 建筑物 | 人工建筑物，如房屋、工厂等 |
| 农田 | 农业种植用地 |
| 水体 | 河流、湖泊、海洋等水域 |
| 林地 | 森林、树木密集区域 |
| 草地 | 草原、牧场等草地 |
| 道路 | 公路、铁路等交通设施 |
| 裸地 | 未被植被覆盖的土地 |

可在 `config/config.py` 中修改 `CLASSES` 参数自定义类别。

## 使用方法

### 1. 配置参数

在 `config/config.py` 中修改配置参数：

```python
# 数据配置
DATA_DIR = 'data'
TRAIN_DIR = 'data/train'
VAL_DIR = 'data/val'
TEST_DIR = 'data/test'

# 图像配置
IMAGE_SIZE = 224
NUM_CHANNELS = 3  # RGB图像，多光谱影像可修改为对应通道数

# 训练配置
BATCH_SIZE = 16
NUM_EPOCHS = 50
LEARNING_RATE = 1e-4

# 防止过拟合配置
DROPOUT_RATE = 0.5
L2_REGULARIZATION = 1e-4
EARLY_STOPPING_PATIENCE = 10
USE_DATA_AUGMENTATION = True

# 设备配置
DEVICE = 'cuda'  # 使用GPU，改为'cpu'使用CPU
```

### 2. 训练模型

```bash
# 基本训练
python train.py

# 指定GPU设备
python train.py --gpu 0

# 从检查点恢复训练
python train.py --resume results/latest_checkpoint.pth
```

训练过程中会自动保存：
- `results/best_model.pth`: 最佳模型（基于验证准确率）
- `results/latest_checkpoint.pth`: 最新检查点
- `results/training_history.csv`: 训练历史记录
- `results/tensorboard/`: TensorBoard日志目录

### 3. 评估模型

```bash
# 基本评估
python evaluate.py --checkpoint results/best_model.pth

# 指定测试数据目录
python evaluate.py --checkpoint results/best_model.pth --test_dir data/test

# 指定结果保存目录
python evaluate.py --checkpoint results/best_model.pth --save_dir results/evaluation

# 指定批次大小
python evaluate.py --checkpoint results/best_model.pth --batch_size 32
```

评估会生成：
- `evaluation_metrics.json`: 详细评估指标
- `confusion_matrix.png`: 混淆矩阵图
- `prediction_results.npz`: 预测结果数组

### 4. 预测图像

```bash
# 预测单张图像
python predict.py --checkpoint results/best_model.pth --input image.png

# 预测目录中的所有图像
python predict.py --checkpoint results/best_model.pth --input images/

# 可视化预测结果
python predict.py --checkpoint results/best_model.pth --input image.png --visualize

# 保存结果到目录
python predict.py --checkpoint results/best_model.pth --input image.png --output results/predictions

# 返回前3个预测结果
python predict.py --checkpoint results/best_model.pth --input image.png --top_k 3
```

## 防止过拟合机制

本项目集成了多种防止过拟合的机制：

### 1. 数据增强 (Data Augmentation)

- 随机水平/垂直翻转
- 随机旋转
- 颜色抖动（亮度、对比度、饱和度、色相）
- 随机裁剪和缩放
- 高斯模糊和噪声

### 2. 正则化 (Regularization)

- **Dropout**: 在全连接层中使用Dropout，默认丢弃率0.5
- **L2正则化**: 通过权重衰减(Weight Decay)实现
- **梯度裁剪**: 防止梯度爆炸

### 3. 早停 (Early Stopping)

当验证准确率连续多个epoch没有改善时，自动停止训练，防止过拟合。

### 4. 学习率调度 (Learning Rate Scheduling)

- 当验证指标不再改善时，自动降低学习率
- 支持余弦退火学习率调度

### 5. 迁移学习策略

- 先冻结骨干网络，只训练分类头
- 一定轮数后解冻骨干网络进行微调
- 为骨干网络和分类头设置不同的学习率

## 多光谱影像支持

如需使用多光谱影像（多于3个通道），修改以下配置：

```python
# config/config.py
NUM_CHANNELS = 4  # 例如4通道多光谱影像

# 图像预处理时确保通道数匹配
```

模型会自动调整输入层以支持多通道输入，并利用预训练模型的RGB通道权重初始化新通道。

## 配置参数说明

### 训练参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| BATCH_SIZE | 16 | 批次大小 |
| NUM_EPOCHS | 50 | 最大训练轮数 |
| LEARNING_RATE | 1e-4 | 初始学习率 |
| WEIGHT_DECAY | 1e-4 | 权重衰减系数 |
| MOMENTUM | 0.9 | 动量系数 |

### 迁移学习参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| USE_PRETRAINED | True | 是否使用预训练权重 |
| FREEZE_BACKBONE | False | 是否冻结骨干网络 |
| FREEZE_EPOCHS | 5 | 冻结骨干网络的轮数 |

### 防止过拟合参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| DROPOUT_RATE | 0.5 | Dropout丢弃率 |
| L2_REGULARIZATION | 1e-4 | L2正则化系数 |
| EARLY_STOPPING_PATIENCE | 10 | 早停容忍轮数 |
| USE_DATA_AUGMENTATION | True | 是否使用数据增强 |

## 性能调优建议

### 1. 数据量较小时

- 增加数据增强强度
- 提高Dropout率 (0.5-0.7)
- 增加L2正则化系数
- 延长冻结骨干网络的轮数
- 使用更小的学习率

### 2. 数据量较大时

- 减少Dropout率 (0.2-0.3)
- 减少或取消L2正则化
- 缩短冻结骨干网络的轮数
- 使用稍大的学习率

### 3. 训练速度优化

- 增大批次大小 (需确保GPU内存足够)
- 增加数据加载的工作线程数
- 使用混合精度训练 (需额外配置)

## 常见问题

### Q1: 如何修改类别数量？

修改 `config/config.py` 中的 `CLASSES` 列表：

```python
CLASSES = ['类别1', '类别2', '类别3']  # 根据实际类别修改
NUM_CLASSES = len(CLASSES)
```

### Q2: 如何使用CPU训练？

修改 `config/config.py`：

```python
DEVICE = 'cpu'
```

或在训练时设置环境变量：

```bash
CUDA_VISIBLE_DEVICES=-1 python train.py
```

### Q3: 训练时出现显存不足怎么办？

- 减小 `BATCH_SIZE` (如改为8或4)
- 减小 `IMAGE_SIZE` (如改为128)
- 使用梯度累积 (需修改代码)

### Q4: 如何恢复中断的训练？

```bash
python train.py --resume results/latest_checkpoint.pth
```

### Q5: 如何可视化训练过程？

启动TensorBoard：

```bash
tensorboard --logdir results/tensorboard
```

然后在浏览器中访问 `http://localhost:6006`

## 依赖库

- **PyTorch**: 深度学习框架
- **TorchVision**: 计算机视觉工具库
- **NumPy**: 数值计算
- **OpenCV**: 图像处理
- **Pillow**: 图像读取
- **Scikit-learn**: 机器学习工具
- **Matplotlib**: 可视化
- **Seaborn**: 统计可视化
- **TQDM**: 进度条
- **Albumentations**: 数据增强

## 许可证

本项目基于 MIT 许可证开源。

## 联系方式

如有问题或建议，欢迎提交 Issue 或 Pull Request。
