import torch
import torch.nn as nn
import torchvision.models as models
from torchvision.models.resnet import ResNet50_Weights

class ResNet50Classifier(nn.Module):
    """
    基于ResNet-50的遥感图像分类模型
    支持迁移学习和多光谱影像
    """
    
    def __init__(
        self,
        num_classes,
        pretrained=True,
        freeze_backbone=False,
        dropout_rate=0.5,
        num_channels=3
    ):
        """
        初始化ResNet-50分类模型
        
        Args:
            num_classes: 类别数量
            pretrained: 是否使用ImageNet预训练权重
            freeze_backbone: 是否冻结骨干网络
            dropout_rate: Dropout率，用于防止过拟合
            num_channels: 输入图像通道数，默认3（RGB），多光谱影像可修改
        """
        super(ResNet50Classifier, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        self.dropout_rate = dropout_rate
        self.num_channels = num_channels
        
        # 加载ResNet-50模型
        if pretrained:
            self.backbone = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            print("已加载ImageNet预训练权重")
        else:
            self.backbone = models.resnet50(weights=None)
            print("使用随机初始化权重")
        
        # 修改输入层以支持多光谱影像
        if num_channels != 3:
            # 获取原始卷积层的权重
            original_conv1 = self.backbone.conv1
            in_channels = original_conv1.in_channels
            out_channels = original_conv1.out_channels
            kernel_size = original_conv1.kernel_size
            stride = original_conv1.stride
            padding = original_conv1.padding
            
            # 创建新的卷积层
            new_conv1 = nn.Conv2d(
                in_channels=num_channels,
                out_channels=out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                bias=False
            )
            
            # 复制RGB通道的权重，其他通道使用均值初始化
            with torch.no_grad():
                new_conv1.weight[:, :3, :, :] = original_conv1.weight
                for i in range(3, num_channels):
                    new_conv1.weight[:, i, :, :] = original_conv1.weight.mean(dim=1)
            
            self.backbone.conv1 = new_conv1
            print(f"已修改输入层以支持 {num_channels} 通道")
        
        # 替换全连接层
        in_features = self.backbone.fc.in_features
        
        # 创建新的分类头，包含Dropout防止过拟合
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        # 替换原始的全连接层
        self.backbone.fc = self.classifier
        
        # 冻结骨干网络（如果需要）
        if freeze_backbone:
            self._freeze_backbone()
            print("骨干网络已冻结")
        else:
            print("骨干网络未冻结，将进行微调")
    
    def _freeze_backbone(self):
        """冻结骨干网络的参数"""
        for param in self.backbone.parameters():
            param.requires_grad = False
        
        # 确保分类头的参数是可训练的
        for param in self.backbone.fc.parameters():
            param.requires_grad = True
    
    def unfreeze_backbone(self):
        """解冻骨干网络的参数"""
        for param in self.backbone.parameters():
            param.requires_grad = True
        print("骨干网络已解冻")
    
    def forward(self, x):
        """
        前向传播
        
        Args:
            x: 输入张量，形状为 [batch_size, num_channels, height, width]
        
        Returns:
            输出张量，形状为 [batch_size, num_classes]
        """
        return self.backbone(x)
    
    def get_backbone_features(self, x):
        """
        获取骨干网络的特征（用于特征可视化等）
        
        Args:
            x: 输入张量
        
        Returns:
            特征张量
        """
        # 提取到平均池化层之前的特征
        x = self.backbone.conv1(x)
        x = self.backbone.bn1(x)
        x = self.backbone.relu(x)
        x = self.backbone.maxpool(x)
        
        x = self.backbone.layer1(x)
        x = self.backbone.layer2(x)
        x = self.backbone.layer3(x)
        x = self.backbone.layer4(x)
        
        x = self.backbone.avgpool(x)
        x = torch.flatten(x, 1)
        
        return x
    
    def get_trainable_params(self):
        """
        获取可训练参数
        
        Returns:
            可训练参数列表
        """
        return [param for param in self.parameters() if param.requires_grad]
    
    def get_param_groups(self, lr_backbone=1e-5, lr_classifier=1e-4):
        """
        获取参数组，用于设置不同的学习率
        
        Args:
            lr_backbone: 骨干网络学习率
            lr_classifier: 分类头学习率
        
        Returns:
            参数组列表
        """
        # 分离骨干网络和分类头的参数
        backbone_params = []
        classifier_params = []
        
        for name, param in self.named_parameters():
            if 'fc' in name or 'classifier' in name:
                classifier_params.append(param)
            else:
                backbone_params.append(param)
        
        # 创建参数组
        param_groups = [
            {'params': backbone_params, 'lr': lr_backbone},
            {'params': classifier_params, 'lr': lr_classifier}
        ]
        
        return param_groups

def build_model(
    num_classes,
    pretrained=True,
    freeze_backbone=False,
    dropout_rate=0.5,
    num_channels=3
):
    """
    构建ResNet-50分类模型的便捷函数
    
    Args:
        num_classes: 类别数量
        pretrained: 是否使用预训练权重
        freeze_backbone: 是否冻结骨干网络
        dropout_rate: Dropout率
        num_channels: 输入通道数
    
    Returns:
        模型实例
    """
    model = ResNet50Classifier(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout_rate=dropout_rate,
        num_channels=num_channels
    )
    
    return model

# 测试代码
if __name__ == "__main__":
    # 创建模型
    model = build_model(
        num_classes=7,
        pretrained=True,
        freeze_backbone=False,
        dropout_rate=0.5,
        num_channels=3
    )
    
    # 打印模型结构
    print(model)
    
    # 测试前向传播
    x = torch.randn(2, 3, 224, 224)
    output = model(x)
    print(f"输入形状: {x.shape}")
    print(f"输出形状: {output.shape}")
    
    # 测试参数组
    param_groups = model.get_param_groups()
    print(f"参数组数量: {len(param_groups)}")
