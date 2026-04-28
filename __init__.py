"""
基于ResNet的遥感图像地物分类系统

使用高分辨率多光谱遥感影像，设计50层残差网络识别建筑物、农田、水体、林地等类别，
通过ImageNet预训练模型进行迁移学习，在少量标注样本下提升分类精度并防止过拟合。

功能特点：
- 支持高分辨率多光谱遥感影像
- 基于ResNet-50的深度神经网络
- ImageNet预训练模型迁移学习
- 多种防止过拟合机制
- 数据增强策略
- 早停和学习率调度

模块结构：
- config/: 配置模块
- data/: 数据加载和预处理模块
- models/: 模型定义模块
- train.py: 训练脚本
- evaluate.py: 评估脚本
- predict.py: 预测脚本

使用示例：
    # 训练模型
    python train.py
    
    # 评估模型
    python evaluate.py --checkpoint results/best_model.pth
    
    # 预测单张图像
    python predict.py --checkpoint results/best_model.pth --input image.png --visualize
"""

__version__ = '1.0.0'
__author__ = 'Remote Sensing Image Classification Team'

from .config import Config, AugmentationConfig
from .data import RemoteSensingDataset, get_data_loader, get_transform, denormalize
from .models import ResNet50Classifier, build_model

__all__ = [
    'Config',
    'AugmentationConfig',
    'RemoteSensingDataset',
    'get_data_loader',
    'get_transform',
    'denormalize',
    'ResNet50Classifier',
    'build_model'
]
