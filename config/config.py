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
    
    # 模型保存配置
    SAVE_DIR = os.path.join(ROOT_DIR, 'results')
    MODEL_SAVE_PATH = os.path.join(SAVE_DIR, 'best_model.pth')
    LOG_SAVE_PATH = os.path.join(SAVE_DIR, 'training_log.csv')
    
    # 设备配置
    DEVICE = 'cuda'  # 可选 'cuda' 或 'cpu'
    
    # 随机种子
    SEED = 42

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
