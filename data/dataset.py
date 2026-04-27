import os
import torch
from torch.utils.data import Dataset
from PIL import Image
import cv2
import numpy as np

class RemoteSensingDataset(Dataset):
    """
    遥感图像数据集类
    支持高分辨率多光谱遥感影像
    """
    
    def __init__(self, root_dir, transform=None, is_train=True, num_channels=3):
        """
        初始化数据集
        
        Args:
            root_dir: 数据根目录，包含类别子文件夹
            transform: 数据变换
            is_train: 是否为训练集
            num_channels: 图像通道数，默认3（RGB），多光谱影像可修改
        """
        self.root_dir = root_dir
        self.transform = transform
        self.is_train = is_train
        self.num_channels = num_channels
        
        # 获取类别列表
        self.classes = sorted([d for d in os.listdir(root_dir) 
                               if os.path.isdir(os.path.join(root_dir, d))])
        self.class_to_idx = {cls: idx for idx, cls in enumerate(self.classes)}
        self.idx_to_class = {idx: cls for cls, idx in self.class_to_idx.items()}
        
        # 加载图像路径和标签
        self.images = []
        self.labels = []
        
        for class_name in self.classes:
            class_dir = os.path.join(root_dir, class_name)
            if not os.path.isdir(class_dir):
                continue
                
            for img_name in os.listdir(class_dir):
                if img_name.lower().endswith(('.png', '.jpg', '.jpeg', '.tif', '.tiff')):
                    img_path = os.path.join(class_dir, img_name)
                    self.images.append(img_path)
                    self.labels.append(self.class_to_idx[class_name])
        
        print(f"加载了 {len(self.images)} 张图像，共 {len(self.classes)} 个类别")
        print(f"类别分布: {self._get_class_distribution()}")
    
    def _get_class_distribution(self):
        """获取类别分布"""
        from collections import Counter
        class_counts = Counter(self.labels)
        return {self.idx_to_class[idx]: count for idx, count in class_counts.items()}
    
    def __len__(self):
        return len(self.images)
    
    def __getitem__(self, idx):
        img_path = self.images[idx]
        label = self.labels[idx]
        
        # 读取图像
        image = self._load_image(img_path)
        
        # 应用变换
        if self.transform:
            image = self.transform(image)
        
        return image, label
    
    def _load_image(self, img_path):
        """
        加载图像
        支持普通RGB图像和多光谱影像
        """
        if self.num_channels == 3:
            # RGB图像
            image = Image.open(img_path).convert('RGB')
            return image
        else:
            # 多光谱影像
            image = cv2.imread(img_path, cv2.IMREAD_UNCHANGED)
            if image is None:
                raise ValueError(f"无法读取图像: {img_path}")
            
            # 确保通道数正确
            if image.shape[2] != self.num_channels:
                raise ValueError(f"图像通道数不匹配: 期望 {self.num_channels}, 实际 {image.shape[2]}")
            
            # 转换为PIL Image格式或保持numpy数组
            # 这里转换为PIL Image以便与torchvision transforms兼容
            image = Image.fromarray(image)
            return image
    
    def get_num_classes(self):
        return len(self.classes)
    
    def get_class_names(self):
        return self.classes

def get_data_loader(dataset, batch_size, shuffle=True, num_workers=4, pin_memory=True):
    """
    创建数据加载器
    
    Args:
        dataset: 数据集对象
        batch_size: 批次大小
        shuffle: 是否打乱
        num_workers: 工作线程数
        pin_memory: 是否锁定内存
    
    Returns:
        数据加载器
    """
    from torch.utils.data import DataLoader
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False
    )
    
    return loader
