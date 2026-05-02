import os

class Config:
    # 项目根目录
    ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    
    # 数据配置
    DATA_DIR = os.path.join(ROOT_DIR, 'data')
    TRAIN_DIR = os.path.join(DATA_DIR, 'train')
    VAL_DIR = os.path.join(DATA_DIR, 'val')
    TEST_DIR = os.path.join(DATA_DIR, 'test')
    
    # 类别配置
    CLASSES = ['建筑物', '农田', '水体', '林地', '草地', '道路', '裸地']
    NUM_CLASSES = len(CLASSES)
    
    # 图像配置
    IMAGE_SIZE = 224
    NUM_CHANNELS = 3  # RGB，若使用多光谱影像可修改为对应通道数
    
    # 训练配置
    BATCH_SIZE = 16
    NUM_EPOCHS = 50
    LEARNING_RATE = 1e-4
    WEIGHT_DECAYY = 1e-4
    MOMENTUM = 0.9
    
    # 迁移学习配置
    USE_PRETRAINED = True
    FREEZE_BACKBONE = False  # 是否冻结骨干网络
    FREEZE_EPOCHS = 5  # 冻结骨干网络的训练轮数
    
    # 防止过拟合配置
    DROPOUT_RATE = 0.5
    L2_REGULARIZATION = 1e-4
    EARLY_STOPPING_PATIENCE = 10
    USE_DATA_AUGMENTATION = True
    
    # 动态深度配置
    USE_DYNAMIC_DEPTH = True  # 是否使用动态深度
    DYNAMIC_REDUCTION_RATIO = 16  # 路由网络压缩比例
    GUMBEL_TEMPERATURE = 1.0  # Gumbel-Softmax 初始温度
    GUMBEL_TEMPERATURE_ANNEAL = True  # 是否进行温度退火
    GUMBEL_MIN_TEMPERATURE = 0.5  # 最小温度
    TEMPERATURE_ANNEAL_RATE = 0.99  # 温度退火率
    
    # 谱注意力配置
    USE_SPECTRAL_ATTENTION = True  # 是否使用谱注意力
    SPECTRAL_ATTENTION_ON_INPUT = True  # 谱注意力是否应用在输入层
    SPECTRAL_REDUCTION_RATIO = 4  # 谱注意力压缩比例
    USE_MUTUAL_INFO = True  # 是否使用互信息估计
    
    # 不同模块的学习率
    LR_BACKBONE = 1e-5  # 骨干网络学习率
    LR_CLASSIFIER = 1e-4  # 分类头学习率
    LR_DYNAMIC = 1e-4  # 动态模块（路由、谱注意力）学习率
    
    # 模型保存配置
    SAVE_DIR = os.path.join(ROOT_DIR, 'results')
    MODEL_SAVE_PATH = os.path.join(SAVE_DIR, 'best_model.pth')
    LOG_SAVE_PATH = os.path.join(SAVE_DIR, 'training_log.csv')
    
    # 设备配置
    DEVICE = 'cuda'  # 可选 'cuda' 或 'cpu'
    
    # 随机种子
    SEED = 42
    
    # 模型类型选择
    MODEL_TYPE = 'dynamic'  # 可选: 'baseline', 'dynamic', 'spectral', 'dynamic_spectral'


class DynamicConfig:
    """动态深度模型专用配置"""
    
    # 路由网络配置
    ROUTER_REDUCTION_RATIO = 16
    INIT_TEMPERATURE = 1.0
    MIN_TEMPERATURE = 0.3
    TEMPERATURE_DECAY = 0.95
    
    # 跳过惩罚（可选，用于鼓励/抑制跳过行为）
    SKIP_PENALTY_WEIGHT = 0.0  # 设为0表示不使用惩罚
    SKIP_PENALTY_TARGET = 0.3  # 目标跳过率
    
    # Gumbel-Softmax 硬采样配置
    HARD_TRAINING = True  # 训练时是否使用硬采样
    HARD_INFERENCE = True  # 推理时是否使用硬采样


class SpectralConfig:
    """谱注意力专用配置"""
    
    # 谱注意力配置
    ATTENTION_TYPE = 'channel'  # 可选: 'channel', 'spatial', 'both'
    REDUCTION_RATIO = 4
    
    # 互信息估计配置
    MI_ESTIMATOR_HIDDEN = 64
    MI_USE_TANH = False
    
    # 温度参数
    INIT_TEMPERATURE = 1.0
    LEARNABLE_TEMPERATURE = True  # 是否学习温度参数


class FewShotConfig:
    """少样本学习配置"""
    
    # 少样本设置
    USE_FEW_SHOT = False
    SHOT = 5  # 每类样本数
    WAY = 5  # 类别数（如果使用N-way K-shot）
    QUERY = 15  # 查询样本数
    
    # 少样本数据增强
    FEW_SHOT_AUGMENTATION = True
    STRONG_AUGMENTATION = True  # 是否使用强增强


# 数据增强配置
class AugmentationConfig:
    # 训练时的数据增强
    TRAIN_TRANSFORMS = {
        'horizontal_flip': True,
        'vertical_flip': True,
        'rotation': 15,
        'brightness': 0.2,
        'contrast': 0.2,
        'saturation': 0.2,
        'hue': 0.1,
        'random_crop': True,
        'normalize': True
    }
    
    # 验证和测试时的数据增强
    VAL_TRANSFORMS = {
        'normalize': True
    }


# ============================================
# GNN（图神经网络）配置
# ============================================
class GNNConfig:
    """GNN模型专用配置"""
    
    # 超像素分割配置
    SLIC_N_SEGMENTS = 100  # 目标超像素数量
    SLIC_COMPACTNESS = 10.0  # SLIC紧凑度参数
    
    # 图构建配置
    ADJACENCY_TYPE = '8_neighbor'  # 邻接类型: '4_neighbor', '8_neighbor', 'morphological'
    EDGE_WEIGHT_TYPE = 'color_similarity'  # 边权重类型: 'binary', 'color_similarity', 'distance', 'combined'
    
    # GNN层配置
    GNN_HIDDEN_CHANNELS = [128, 256]  # 隐藏层维度
    GNN_OUT_CHANNELS = 512  # 输出维度
    GNN_CONV_TYPE = 'gcn'  # 卷积类型: 'gcn', 'gat', 'sage', 'cheb', 'spectral'
    GNN_HEADS = 1  # 注意力头数（仅GAT有效）
    GNN_DROPOUT = 0.1  # Dropout率
    USE_BATCH_NORM = True  # 是否使用批归一化
    USE_RESIDUAL = True  # 是否使用残差连接
    
    # 分类头配置
    CLASSIFIER_HIDDEN = 512  # 分类头隐藏层维度
    CLASSIFIER_DROPOUT = 0.5  # 分类头Dropout率
    
    # 特征配置
    USE_CNN_FEATURES = True  # 是否使用CNN特征作为节点特征
    CNN_FEATURE_DIM = 2048  # CNN特征维度


# ============================================
# MoCo（动量对比学习）配置
# ============================================
class MoCoConfig:
    """MoCo对比学习专用配置"""
    
    # 基础配置
    FEATURE_DIM = 128  # 对比学习特征维度
    QUEUE_SIZE = 65536  # 队列大小（负样本数量）
    MOMENTUM = 0.999  # 动量系数
    TEMPERATURE = 0.07  # 温度参数
    
    # MLP投影头
    USE_MLP = True  # 是否使用MLP投影头
    
    # 训练配置
    PRETRAIN_EPOCHS = 200  # 预训练轮数
    PRETRAIN_BATCH_SIZE = 32  # 预训练批次大小
    PRETRAIN_LEARNING_RATE = 0.03  # 预训练学习率
    PRETRAIN_WEIGHT_DECAY = 1e-4  # 预训练权重衰减
    
    # 数据增强配置（对比学习需要两个不同视图）
    USE_STRONG_AUGMENTATION = True  # 是否使用强增强
    COLOR_JITTER_STRENGTH = 1.0  # 颜色抖动强度
    USE_GRAYSCALE = True  # 是否使用灰度转换增强
    
    # 图数据增强配置（用于GNN对比学习）
    NODE_DROP_PROB = 0.2  # 节点丢弃概率
    EDGE_DROP_PROB = 0.2  # 边丢弃概率
    FEATURE_MASK_PROB = 0.1  # 特征掩码概率


# ============================================
# 少样本学习配置（5-shot）
# ============================================
class FiveShotConfig:
    """5-shot少样本学习专用配置"""
    
    # 基础设置
    SHOT = 5  # 每类标注样本数
    QUERY = 15  # 每类查询样本数
    WAY = 5  # N-way设置（可选）
    
    # 训练配置
    FEW_SHOT_EPOCHS = 100  # 少样本训练轮数
    FEW_SHOT_BATCH_SIZE = 8  # 批次大小
    FEW_SHOT_LEARNING_RATE = 1e-4  # 学习率
    
    # 微调策略
    USE_PRETRAINED_WEIGHTS = True  # 是否使用预训练权重
    FINE_TUNE_MODE = 'linear_probe'  # 微调模式: 'linear_probe', 'full_fine_tune', 'layerwise'
    
    # 数据增强
    FEW_SHOT_AUGMENTATION = True  # 是否使用数据增强
    AUGMENTATION_MULTIPLIER = 10  # 增强倍率（生成更多样本）
    
    # 正则化
    USE_LABEL_SMOOTHING = True  # 是否使用标签平滑
    LABEL_SMOOTHING_EPS = 0.1  # 标签平滑系数
    USE_DISTILLATION = False  # 是否使用知识蒸馏


# ============================================
# 跨区域迁移配置
# ============================================
class CrossDomainConfig:
    """跨区域迁移学习配置"""
    
    # 源域和目标域
    SOURCE_DOMAIN = 'region_A'  # 源域名称
    TARGET_DOMAIN = 'region_B'  # 目标域名称
    
    # 迁移策略
    TRANSFER_MODE = 'fine_tune'  # 迁移模式: 'fine_tune', 'domain_adversarial', 'feature_alignment'
    
    # 域对抗训练配置
    USE_DOMAIN_ADVERSARIAL = False  # 是否使用域对抗训练
    DOMAIN_DISCRIMINATOR_HIDDEN = 256  # 域判别器隐藏层维度
    DOMAIN_LAMBDA = 1.0  # 域损失权重
    
    # 特征对齐配置
    USE_MMD = False  # 是否使用最大均值差异
    MMD_KERNEL_TYPE = 'rbf'  # MMD核类型
    MMD_LAMBDA = 0.1  # MMD损失权重
    
    # 目标域适应配置
    TARGET_EPOCHS = 50  # 目标域适应轮数
    TARGET_LEARNING_RATE = 1e-5  # 目标域学习率
    USE_TARGET_PSEUDO_LABELS = True  # 是否使用目标域伪标签
    PSEUDO_LABEL_THRESHOLD = 0.8  # 伪标签阈值


# 不同模型类型的预设配置
MODEL_CONFIGS = {
    'baseline': {
        'use_dynamic_depth': False,
        'use_spectral_attention': False,
        'description': '原始 ResNet-50（基线模型）'
    },
    'dynamic': {
        'use_dynamic_depth': True,
        'use_spectral_attention': False,
        'description': '仅动态深度 ResNet-50'
    },
    'spectral': {
        'use_dynamic_depth': False,
        'use_spectral_attention': True,
        'description': '仅谱注意力 ResNet-50'
    },
    'dynamic_spectral': {
        'use_dynamic_depth': True,
        'use_spectral_attention': True,
        'description': '动态深度 + 谱注意力 ResNet-50'
    },
    # GNN模型配置
    'gnn_baseline': {
        'use_gnn': True,
        'gnn_conv_type': 'gcn',
        'use_cnn_features': True,
        'description': 'GNN基线模型（GCN）'
    },
    'gnn_gat': {
        'use_gnn': True,
        'gnn_conv_type': 'gat',
        'use_cnn_features': True,
        'description': 'GNN模型（GAT注意力机制）'
    },
    'gnn_spectral': {
        'use_gnn': True,
        'gnn_conv_type': 'spectral',
        'use_cnn_features': True,
        'description': 'GNN模型（谱图卷积）'
    },
    # 对比学习预训练模型
    'moco_pretrained': {
        'use_gnn': False,
        'use_moco_pretrain': True,
        'description': 'MoCo预训练 ResNet-50'
    },
    'gnn_moco': {
        'use_gnn': True,
        'gnn_conv_type': 'gcn',
        'use_moco_pretrain': True,
        'description': 'GNN + MoCo对比学习预训练'
    }
}
