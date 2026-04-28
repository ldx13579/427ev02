import torchvision.transforms as transforms
import albumentations as A
from albumentations.pytorch import ToTensorV2
import numpy as np
from PIL import Image

def get_train_transforms(image_size=224, use_augmentation=True):
    """
    获取训练数据变换
    
    Args:
        image_size: 图像大小
        use_augmentation: 是否使用数据增强
    
    Returns:
        数据变换组合
    """
    if use_augmentation:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.1
            ),
            transforms.RandomResizedCrop(
                size=image_size,
                scale=(0.8, 1.0),
                ratio=(0.9, 1.1)
            ),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    else:
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])
    
    return transform

def get_val_transforms(image_size=224):
    """
    获取验证和测试数据变换
    
    Args:
        image_size: 图像大小
    
    Returns:
        数据变换组合
    """
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    return transform

def get_albumentations_transforms(image_size=224, is_train=True):
    """
    使用Albumentations库的数据变换
    提供更强大的数据增强能力
    
    Args:
        image_size: 图像大小
        is_train: 是否为训练模式
    
    Returns:
        Albumentations变换组合
    """
    if is_train:
        transform = A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.RandomRotate90(p=0.5),
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.1,
                scale_limit=0.1,
                rotate_limit=15,
                p=0.5
            ),
            A.OneOf([
                A.GaussianBlur(blur_limit=(3, 5), p=0.5),
                A.GaussNoise(var_limit=(10.0, 50.0), p=0.5)
            ], p=0.3),
            A.OneOf([
                A.RandomBrightnessContrast(
                    brightness_limit=0.2,
                    contrast_limit=0.2,
                    p=0.5
                ),
                A.HueSaturationValue(
                    hue_shift_limit=20,
                    sat_shift_limit=30,
                    val_shift_limit=20,
                    p=0.5
                )
            ], p=0.3),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    else:
        transform = A.Compose([
            A.Resize(height=image_size, width=image_size),
            A.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            ),
            ToTensorV2()
        ])
    
    return transform

class AlbumentationsTransform:
    """
    将Albumentations转换包装为可与PIL Image一起使用的类
    """
    
    def __init__(self, transform):
        self.transform = transform
    
    def __call__(self, img):
        # 将PIL Image转换为numpy数组
        img_np = np.array(img)
        
        # 应用Albumentations变换
        augmented = self.transform(image=img_np)
        img_tensor = augmented['image']
        
        return img_tensor

def get_transform(image_size=224, is_train=True, use_augmentation=True, use_albumentations=False):
    """
    统一的获取变换函数
    
    Args:
        image_size: 图像大小
        is_train: 是否为训练模式
        use_augmentation: 是否使用数据增强
        use_albumentations: 是否使用Albumentations库
    
    Returns:
        数据变换
    """
    if use_albumentations:
        transform = get_albumentations_transforms(image_size, is_train and use_augmentation)
        return AlbumentationsTransform(transform)
    else:
        if is_train:
            return get_train_transforms(image_size, use_augmentation)
        else:
            return get_val_transforms(image_size)

# 逆归一化，用于可视化
def denormalize(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """
    对张量进行逆归一化，用于可视化
    
    Args:
        tensor: 归一化后的张量
        mean: 均值
        std: 标准差
    
    Returns:
        逆归一化后的张量
    """
    mean = torch.tensor(mean).view(3, 1, 1)
    std = torch.tensor(std).view(3, 1, 1)
    return tensor * std + mean
