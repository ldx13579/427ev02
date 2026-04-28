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
    }
}
