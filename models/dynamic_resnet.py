import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models
from torchvision.models.resnet import ResNet50_Weights
import math


class GumbelSoftmaxRouter(nn.Module):
    """
    Gumbel-Softmax 路由网络
    用于学习是否跳过当前残差块
    """
    
    def __init__(self, in_channels, reduction_ratio=16, temperature=1.0):
        """
        初始化路由网络
        
        Args:
            in_channels: 输入通道数
            reduction_ratio: 压缩比例
            temperature: Gumbel-Softmax 温度参数
        """
        super(GumbelSoftmaxRouter, self).__init__()
        
        self.temperature = temperature
        self.in_channels = in_channels
        
        # 全局平均池化
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        
        # 路由网络：将通道信息压缩后预测跳过概率
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, 2)  # 输出两个类别：跳过或执行
        )
        
        # 记录路由决策
        self.last_decision = None
        self.last_probs = None
    
    def forward(self, x, hard=True, training=True):
        """
        前向传播
        
        Args:
            x: 输入特征图 [B, C, H, W]
            hard: 是否使用硬采样（one-hot）
            training: 是否训练模式
        
        Returns:
            decision: 路由决策 [B, 2] 或 one-hot [B, 2]
            probs: 原始概率 [B, 2]
        """
        batch_size = x.size(0)
        
        # 全局平均池化
        x_pool = self.avg_pool(x).view(batch_size, -1)
        
        # 预测logits
        logits = self.fc(x_pool)
        
        # 计算概率
        probs = F.softmax(logits, dim=-1)
        self.last_probs = probs
        
        if training:
            # 训练模式：使用 Gumbel-Softmax
            decision = F.gumbel_softmax(logits, tau=self.temperature, hard=hard)
        else:
            # 推理模式：直接取概率最大的类别
            if hard:
                # 硬决策：one-hot
                _, indices = probs.max(dim=-1, keepdim=True)
                decision = torch.zeros_like(probs).scatter_(1, indices, 1.0)
            else:
                # 软决策：直接返回概率
                decision = probs
        
        self.last_decision = decision
        
        # decision[:, 0] 表示跳过的概率/决策
        # decision[:, 1] 表示执行的概率/决策
        return decision, probs
    
    def get_skip_probability(self):
        """获取跳过概率"""
        if self.last_probs is not None:
            return self.last_probs[:, 0].mean().item()
        return 0.5


class DynamicResidualBlock(nn.Module):
    """
    动态残差块
    根据输入复杂度自动决定是否跳过该残差块
    """
    
    def __init__(self, original_block, in_channels, reduction_ratio=16, temperature=1.0):
        """
        初始化动态残差块
        
        Args:
            original_block: 原始的残差块（来自 torchvision ResNet）
            in_channels: 输入通道数
            reduction_ratio: 路由网络压缩比例
            temperature: Gumbel-Softmax 温度参数
        """
        super(DynamicResidualBlock, self).__init__()
        
        self.block = original_block
        self.in_channels = in_channels
        
        # 路由网络
        self.router = GumbelSoftmaxRouter(
            in_channels=in_channels,
            reduction_ratio=reduction_ratio,
            temperature=temperature
        )
        
        # 统计信息
        self.skip_count = 0
        self.execute_count = 0
        self.total_count = 0
    
    def forward(self, x, hard=True, return_decision=False):
        """
        前向传播
        
        Args:
            x: 输入特征
            hard: 是否使用硬决策
            return_decision: 是否返回路由决策
        
        Returns:
            输出特征，（可选）路由决策
        """
        batch_size = x.size(0)
        self.total_count += batch_size
        
        # 获取路由决策
        # decision[:, 0] = 跳过概率/决策
        # decision[:, 1] = 执行概率/决策
        decision, probs = self.router(x, hard=hard, training=self.training)
        
        # 计算残差
        residual = self.block(x)
        
        # 动态选择：
        # 如果 decision[:, 1] = 1 (执行)，则使用 residual
        # 如果 decision[:, 0] = 1 (跳过)，则使用恒等映射（直接使用 x）
        
        # 扩展决策维度以匹配特征图
        # decision shape: [B, 2] -> [B, 2, 1, 1]
        decision_expanded = decision.unsqueeze(-1).unsqueeze(-1)
        
        # 融合跳过和执行的结果
        # output = decision[:, 0] * x + decision[:, 1] * residual
        output = decision_expanded[:, 0:1] * x + decision_expanded[:, 1:2] * residual
        
        # 统计跳过和执行的数量（仅在硬决策时有效）
        if hard and self.training:
            with torch.no_grad():
                # 获取硬决策
                hard_decision = decision.argmax(dim=-1)  # 0=跳过, 1=执行
                self.skip_count += (hard_decision == 0).sum().item()
                self.execute_count += (hard_decision == 1).sum().item()
        
        if return_decision:
            return output, decision, probs
        
        return output
    
    def reset_stats(self):
        """重置统计信息"""
        self.skip_count = 0
        self.execute_count = 0
        self.total_count = 0
    
    def get_stats(self):
        """获取统计信息"""
        if self.total_count > 0:
            skip_rate = self.skip_count / self.total_count
            execute_rate = self.execute_count / self.total_count
        else:
            skip_rate = 0.0
            execute_rate = 0.0
        
        return {
            'skip_count': self.skip_count,
            'execute_count': self.execute_count,
            'total_count': self.total_count,
            'skip_rate': skip_rate,
            'execute_rate': execute_rate,
            'current_skip_prob': self.router.get_skip_probability()
        }


class SpectralAttention(nn.Module):
    """
    谱注意力模块
    利用高光谱波段间的互信息动态筛选关键波段
    """
    
    def __init__(self, in_channels, reduction_ratio=8, temperature=1.0):
        """
        初始化谱注意力模块
        
        Args:
            in_channels: 输入通道数（波段数）
            reduction_ratio: 压缩比例
            temperature: 温度参数
        """
        super(SpectralAttention, self).__init__()
        
        self.in_channels = in_channels
        self.temperature = temperature
        
        # 通道注意力（基于 SENet）
        self.channel_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        
        # 互信息估计网络：用于建模波段间的相关性
        self.mi_estimator = nn.Sequential(
            nn.Linear(in_channels * 2, in_channels),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels, 1)
        )
        
        # 可学习的温度参数
        self.log_temp = nn.Parameter(torch.log(torch.tensor(temperature)))
        
        # 记录注意力权重
        self.last_attention = None
    
    def _compute_mutual_info(self, x):
        """
        计算波段间的互信息（简化版本）
        使用神经网络估计互信息
        
        Args:
            x: 输入特征 [B, C, H, W]
        
        Returns:
            互信息矩阵 [B, C, C]
        """
        batch_size, channels, height, width = x.size()
        
        # 全局平均池化获取每个通道的统计信息
        x_pool = F.adaptive_avg_pool2d(x, 1).view(batch_size, channels)  # [B, C]
        
        # 构建所有通道对的组合
        # 对于每个样本，构建 C*C 个通道对
        x_i = x_pool.unsqueeze(2).expand(-1, -1, channels)  # [B, C, C]
        x_j = x_pool.unsqueeze(1).expand(-1, channels, -1)  # [B, C, C]
        
        # 拼接通道对
        x_pair = torch.cat([x_i, x_j], dim=-1)  # [B, C, C, 2C]
        x_pair = x_pair.view(batch_size * channels * channels, 2 * channels)
        
        # 估计互信息
        mi = self.mi_estimator(x_pair)  # [B*C*C, 1]
        mi = mi.view(batch_size, channels, channels)  # [B, C, C]
        
        return mi
    
    def forward(self, x, return_attention=False):
        """
        前向传播
        
        Args:
            x: 输入特征 [B, C, H, W]
            return_attention: 是否返回注意力权重
        
        Returns:
            增强后的特征，（可选）注意力权重
        """
        batch_size, channels, height, width = x.size()
        
        # 基础通道注意力
        channel_att = self.channel_attention(x)  # [B, C, 1, 1]
        
        # 计算波段间互信息
        # mi = self._compute_mutual_info(x)  # [B, C, C]
        
        # 简化版本：直接使用通道注意力
        # 为了增强波段选择能力，添加可学习的温度缩放
        temperature = torch.exp(self.log_temp)
        
        # 应用温度缩放并归一化
        attention = channel_att.view(batch_size, channels)  # [B, C]
        attention = F.softmax(attention / temperature, dim=-1)
        
        # 恢复维度
        attention = attention.view(batch_size, channels, 1, 1)
        
        self.last_attention = attention
        
        # 应用注意力
        out = x * attention
        
        if return_attention:
            return out, attention
        
        return out
    
    def get_attention_weights(self):
        """获取注意力权重"""
        return self.last_attention


class InputSpectralAttention(nn.Module):
    """
    输入层面的谱注意力模块
    直接在原始输入波段上应用注意力，适用于高光谱影像
    """
    
    def __init__(self, in_channels, reduction_ratio=4, temperature=1.0, use_mi=True):
        """
        初始化输入谱注意力模块
        
        Args:
            in_channels: 输入波段数
            reduction_ratio: 压缩比例
            temperature: 温度参数
            use_mi: 是否使用互信息估计
        """
        super(InputSpectralAttention, self).__init__()
        
        self.in_channels = in_channels
        self.use_mi = use_mi
        self.temperature = temperature
        
        # 基础通道注意力
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        
        self.shared_mlp = nn.Sequential(
            nn.Conv2d(in_channels, in_channels // reduction_ratio, kernel_size=1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // reduction_ratio, in_channels, kernel_size=1, bias=False)
        )
        
        # 互信息估计网络
        if use_mi:
            self.mi_mlp = nn.Sequential(
                nn.Linear(in_channels * 2, in_channels),
                nn.ReLU(inplace=True),
                nn.Linear(in_channels, 1),
                nn.Sigmoid()
            )
        
        # 可学习温度参数
        self.log_temp = nn.Parameter(torch.log(torch.tensor(temperature)))
        
        # 记录
        self.last_attention = None
    
    def _compute_mi_weights(self, x):
        """
        基于互信息计算波段权重
        
        Args:
            x: 输入 [B, C, H, W]
        
        Returns:
            互信息权重 [B, C]
        """
        if not self.use_mi:
            return None
        
        batch_size, channels, _, _ = x.size()
        
        # 全局池化
        x_avg = self.avg_pool(x).view(batch_size, channels)  # [B, C]
        x_max = self.max_pool(x).view(batch_size, channels)  # [B, C]
        x_pool = (x_avg + x_max) / 2  # [B, C]
        
        # 计算每个波段与其他波段的平均互信息
        mi_weights = []
        for b in range(batch_size):
            sample_mi = []
            for i in range(channels):
                # 计算当前波段与所有其他波段的平均相关性
                mi_sum = 0.0
                for j in range(channels):
                    if i != j:
                        pair = torch.cat([x_pool[b, i:i+1], x_pool[b, j:j+1]], dim=-1)
                        mi = self.mi_mlp(pair.unsqueeze(0))
                        mi_sum += mi.item()
                sample_mi.append(mi_sum / (channels - 1))
            mi_weights.append(sample_mi)
        
        mi_weights = torch.tensor(mi_weights, device=x.device)  # [B, C]
        
        # 归一化：互信息越高表示该波段与其他波段相关性越高
        # 我们希望选择有区分度的波段，因此可以使用倒数或直接作为权重
        return mi_weights
    
    def forward(self, x, return_attention=False):
        """
        前向传播
        
        Args:
            x: 输入 [B, C, H, W]
            return_attention: 是否返回注意力
        
        Returns:
            增强后的特征，（可选）注意力权重
        """
        batch_size, channels, height, width = x.size()
        
        # 平均池化分支
        avg_out = self.shared_mlp(self.avg_pool(x))
        
        # 最大池化分支
        max_out = self.shared_mlp(self.max_pool(x))
        
        # 融合
        channel_att = avg_out + max_out  # [B, C, 1, 1]
        
        # 应用 Sigmoid
        channel_att = torch.sigmoid(channel_att)
        
        # 温度缩放的 Softmax（用于硬波段选择）
        temperature = torch.exp(self.log_temp)
        attention_soft = F.softmax(
            channel_att.view(batch_size, channels) / temperature,
            dim=-1
        )
        attention_soft = attention_soft.view(batch_size, channels, 1, 1)
        
        self.last_attention = attention_soft
        
        # 应用注意力
        out = x * attention_soft
        
        if return_attention:
            return out, attention_soft
        
        return out


class DynamicResNet50(nn.Module):
    """
    动态深度 ResNet-50
    整合动态残差块和谱注意力模块
    """
    
    def __init__(
        self,
        num_classes,
        pretrained=True,
        freeze_backbone=False,
        dropout_rate=0.5,
        num_channels=3,
        use_dynamic_depth=True,
        use_spectral_attention=True,
        spectral_attention_on_input=True,
        reduction_ratio=16,
        temperature=1.0
    ):
        """
        初始化动态 ResNet-50
        
        Args:
            num_classes: 类别数量
            pretrained: 是否使用预训练权重
            freeze_backbone: 是否冻结骨干网络
            dropout_rate: Dropout 率
            num_channels: 输入通道数
            use_dynamic_depth: 是否使用动态深度
            use_spectral_attention: 是否使用谱注意力
            spectral_attention_on_input: 谱注意力是否应用在输入层
            reduction_ratio: 压缩比例
            temperature: Gumbel-Softmax 温度参数
        """
        super(DynamicResNet50, self).__init__()
        
        self.num_classes = num_classes
        self.pretrained = pretrained
        self.freeze_backbone = freeze_backbone
        self.dropout_rate = dropout_rate
        self.num_channels = num_channels
        self.use_dynamic_depth = use_dynamic_depth
        self.use_spectral_attention = use_spectral_attention
        self.spectral_attention_on_input = spectral_attention_on_input
        
        # 加载基础 ResNet-50
        if pretrained:
            base_resnet = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
            print("已加载 ImageNet 预训练权重")
        else:
            base_resnet = models.resnet50(weights=None)
            print("使用随机初始化权重")
        
        # 输入谱注意力（如果启用且应用在输入层）
        if use_spectral_attention and spectral_attention_on_input:
            self.input_spectral_att = InputSpectralAttention(
                in_channels=num_channels,
                reduction_ratio=4,
                temperature=temperature,
                use_mi=True
            )
            print(f"已启用输入层谱注意力（{num_channels} 波段）")
        else:
            self.input_spectral_att = None
        
        # 修改输入卷积层以支持多通道
        if num_channels != 3:
            original_conv1 = base_resnet.conv1
            new_conv1 = nn.Conv2d(
                in_channels=num_channels,
                out_channels=original_conv1.out_channels,
                kernel_size=original_conv1.kernel_size,
                stride=original_conv1.stride,
                padding=original_conv1.padding,
                bias=False
            )
            
            # 复制 RGB 通道权重
            with torch.no_grad():
                if pretrained:
                    new_conv1.weight[:, :3, :, :] = original_conv1.weight
                    for i in range(3, num_channels):
                        new_conv1.weight[:, i, :, :] = original_conv1.weight.mean(dim=1)
            
            base_resnet.conv1 = new_conv1
            print(f"已修改输入层以支持 {num_channels} 通道")
        
        # 提取基础组件
        self.conv1 = base_resnet.conv1
        self.bn1 = base_resnet.bn1
        self.relu = base_resnet.relu
        self.maxpool = base_resnet.maxpool
        
        # 转换残差块为动态残差块
        self.layer1 = self._make_dynamic_layer(
            base_resnet.layer1,
            in_channels=64,
            use_dynamic=use_dynamic_depth,
            reduction_ratio=reduction_ratio,
            temperature=temperature
        )
        
        self.layer2 = self._make_dynamic_layer(
            base_resnet.layer2,
            in_channels=256,
            use_dynamic=use_dynamic_depth,
            reduction_ratio=reduction_ratio,
            temperature=temperature
        )
        
        self.layer3 = self._make_dynamic_layer(
            base_resnet.layer3,
            in_channels=512,
            use_dynamic=use_dynamic_depth,
            reduction_ratio=reduction_ratio,
            temperature=temperature
        )
        
        self.layer4 = self._make_dynamic_layer(
            base_resnet.layer4,
            in_channels=1024,
            use_dynamic=use_dynamic_depth,
            reduction_ratio=reduction_ratio,
            temperature=temperature
        )
        
        # 中间层谱注意力（如果启用且不在输入层）
        if use_spectral_attention and not spectral_attention_on_input:
            self.spectral_att = SpectralAttention(
                in_channels=2048,
                reduction_ratio=reduction_ratio,
                temperature=temperature
            )
            print("已启用中间层谱注意力")
        else:
            self.spectral_att = None
        
        self.avgpool = base_resnet.avgpool
        
        # 分类头
        in_features = base_resnet.fc.in_features
        self.classifier = nn.Sequential(
            nn.Linear(in_features, 512),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate),
            nn.Linear(256, num_classes)
        )
        
        # 冻结骨干网络
        if freeze_backbone:
            self._freeze_backbone()
            print("骨干网络已冻结")
        else:
            print("骨干网络未冻结，将进行微调")
    
    def _make_dynamic_layer(self, original_layer, in_channels, use_dynamic=True, 
                            reduction_ratio=16, temperature=1.0):
        """
        将原始层转换为动态层
        
        Args:
            original_layer: 原始 nn.Sequential 层
            in_channels: 输入通道数（第一个块的输入通道）
            use_dynamic: 是否使用动态
            reduction_ratio: 压缩比例
            temperature: 温度参数
        
        Returns:
            转换后的层
        """
        if not use_dynamic:
            return original_layer
        
        blocks = []
        current_channels = in_channels
        
        for i, block in enumerate(original_layer):
            # 确定输入通道数
            if i == 0:
                block_in_channels = current_channels
            else:
                # 获取前一个块的输出通道数
                block_in_channels = blocks[-1].block.conv3.out_channels if hasattr(blocks[-1], 'block') else blocks[-1].conv3.out_channels
            
            # 包装为动态残差块
            dynamic_block = DynamicResidualBlock(
                original_block=block,
                in_channels=block_in_channels,
                reduction_ratio=reduction_ratio,
                temperature=temperature
            )
            blocks.append(dynamic_block)
        
        print(f"已将 {len(blocks)} 个残差块转换为动态残差块")
        return nn.Sequential(*blocks)
    
    def _freeze_backbone(self):
        """冻结骨干网络"""
        for name, param in self.named_parameters():
            # 不冻结分类头、路由网络和谱注意力
            if 'classifier' in name or 'router' in name or 'spectral_att' in name:
                param.requires_grad = True
            else:
                param.requires_grad = False
    
    def unfreeze_backbone(self):
        """解冻骨干网络"""
        for param in self.parameters():
            param.requires_grad = True
        print("骨干网络已解冻")
    
    def forward(self, x, hard=True, return_details=False):
        """
        前向传播
        
        Args:
            x: 输入 [B, C, H, W]
            hard: 是否使用硬决策
            return_details: 是否返回详细信息
        
        Returns:
            输出，（可选）详细信息字典
        """
        details = {}
        
        # 输入谱注意力
        if self.input_spectral_att is not None:
            if return_details:
                x, att = self.input_spectral_att(x, return_attention=True)
                details['input_spectral_attention'] = att
            else:
                x = self.input_spectral_att(x)
        
        # 初始层
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        
        # 动态层
        decisions = []
        probs_list = []
        
        # Layer 1
        for i, block in enumerate(self.layer1):
            if self.use_dynamic_depth and isinstance(block, DynamicResidualBlock):
                if return_details:
                    x, d, p = block(x, hard=hard, return_decision=True)
                    decisions.append(d)
                    probs_list.append(p)
                else:
                    x = block(x, hard=hard)
            else:
                x = block(x)
        
        # Layer 2
        for i, block in enumerate(self.layer2):
            if self.use_dynamic_depth and isinstance(block, DynamicResidualBlock):
                if return_details:
                    x, d, p = block(x, hard=hard, return_decision=True)
                    decisions.append(d)
                    probs_list.append(p)
                else:
                    x = block(x, hard=hard)
            else:
                x = block(x)
        
        # Layer 3
        for i, block in enumerate(self.layer3):
            if self.use_dynamic_depth and isinstance(block, DynamicResidualBlock):
                if return_details:
                    x, d, p = block(x, hard=hard, return_decision=True)
                    decisions.append(d)
                    probs_list.append(p)
                else:
                    x = block(x, hard=hard)
            else:
                x = block(x)
        
        # Layer 4
        for i, block in enumerate(self.layer4):
            if self.use_dynamic_depth and isinstance(block, DynamicResidualBlock):
                if return_details:
                    x, d, p = block(x, hard=hard, return_decision=True)
                    decisions.append(d)
                    probs_list.append(p)
                else:
                    x = block(x, hard=hard)
            else:
                x = block(x)
        
        # 中间层谱注意力
        if self.spectral_att is not None:
            if return_details:
                x, att = self.spectral_att(x, return_attention=True)
                details['middle_spectral_attention'] = att
            else:
                x = self.spectral_att(x)
        
        # 分类
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        out = self.classifier(x)
        
        if return_details:
            details['decisions'] = decisions
            details['probs'] = probs_list
            return out, details
        
        return out
    
    def get_dynamic_stats(self):
        """获取动态路由统计"""
        stats = []
        
        # 收集所有动态块的统计
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self, layer_name)
            for i, block in enumerate(layer):
                if isinstance(block, DynamicResidualBlock):
                    block_stats = block.get_stats()
                    block_stats['layer'] = layer_name
                    block_stats['block_index'] = i
                    stats.append(block_stats)
        
        return stats
    
    def reset_dynamic_stats(self):
        """重置动态路由统计"""
        for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
            layer = getattr(self, layer_name)
            for block in layer:
                if isinstance(block, DynamicResidualBlock):
                    block.reset_stats()
    
    def get_trainable_params(self):
        """获取可训练参数"""
        return [p for p in self.parameters() if p.requires_grad]
    
    def get_param_groups(self, lr_backbone=1e-5, lr_classifier=1e-4, lr_dynamic=1e-4):
        """
        获取参数组
        
        Args:
            lr_backbone: 骨干网络学习率
            lr_classifier: 分类头学习率
            lr_dynamic: 动态模块（路由、谱注意力）学习率
        
        Returns:
            参数组列表
        """
        backbone_params = []
        classifier_params = []
        dynamic_params = []  # 路由网络和谱注意力
        
        for name, param in self.named_parameters():
            if 'classifier' in name:
                classifier_params.append(param)
            elif 'router' in name or 'spectral_att' in name or 'mi_' in name:
                dynamic_params.append(param)
            else:
                backbone_params.append(param)
        
        param_groups = []
        
        if backbone_params:
            param_groups.append({'params': backbone_params, 'lr': lr_backbone})
        if classifier_params:
            param_groups.append({'params': classifier_params, 'lr': lr_classifier})
        if dynamic_params:
            param_groups.append({'params': dynamic_params, 'lr': lr_dynamic})
        
        return param_groups
    
    def count_parameters(self):
        """
        统计参数量
        
        Returns:
            总参数量、可训练参数量、各部分参数量
        """
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)
        
        # 分类统计
        backbone_params = 0
        classifier_params = 0
        dynamic_params = 0
        
        for name, param in self.named_parameters():
            if 'classifier' in name:
                classifier_params += param.numel()
            elif 'router' in name or 'spectral_att' in name or 'mi_' in name:
                dynamic_params += param.numel()
            else:
                backbone_params += param.numel()
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'backbone': backbone_params,
            'classifier': classifier_params,
            'dynamic': dynamic_params
        }


def build_dynamic_model(
    num_classes,
    pretrained=True,
    freeze_backbone=False,
    dropout_rate=0.5,
    num_channels=3,
    use_dynamic_depth=True,
    use_spectral_attention=True,
    spectral_attention_on_input=True,
    reduction_ratio=16,
    temperature=1.0
):
    """
    构建动态 ResNet-50 模型的便捷函数
    
    Args:
        num_classes: 类别数量
        pretrained: 是否使用预训练
        freeze_backbone: 是否冻结骨干网络
        dropout_rate: Dropout 率
        num_channels: 输入通道数
        use_dynamic_depth: 是否使用动态深度
        use_spectral_attention: 是否使用谱注意力
        spectral_attention_on_input: 谱注意力是否在输入层
        reduction_ratio: 压缩比例
        temperature: 温度参数
    
    Returns:
        模型实例
    """
    model = DynamicResNet50(
        num_classes=num_classes,
        pretrained=pretrained,
        freeze_backbone=freeze_backbone,
        dropout_rate=dropout_rate,
        num_channels=num_channels,
        use_dynamic_depth=use_dynamic_depth,
        use_spectral_attention=use_spectral_attention,
        spectral_attention_on_input=spectral_attention_on_input,
        reduction_ratio=reduction_ratio,
        temperature=temperature
    )
    
    return model


# 测试代码
if __name__ == "__main__":
    # 测试动态模型
    print("=" * 50)
    print("测试动态深度 ResNet-50")
    print("=" * 50)
    
    # 测试不同配置
    configs = [
        {'name': '原始 ResNet-50', 'use_dynamic': False, 'use_spectral': False},
        {'name': '仅动态深度', 'use_dynamic': True, 'use_spectral': False},
        {'name': '仅谱注意力', 'use_dynamic': False, 'use_spectral': True},
        {'name': '动态深度+谱注意力', 'use_dynamic': True, 'use_spectral': True},
    ]
    
    for cfg in configs:
        print(f"\n--- {cfg['name']} ---")
        
        model = build_dynamic_model(
            num_classes=7,
            pretrained=False,
            num_channels=8,  # 模拟高光谱
            use_dynamic_depth=cfg['use_dynamic'],
            use_spectral_attention=cfg['use_spectral'],
            spectral_attention_on_input=True
        )
        
        # 统计参数量
        params = model.count_parameters()
        print(f"总参数量: {params['total']:,}")
        print(f"可训练参数量: {params['trainable']:,}")
        print(f"骨干网络: {params['backbone']:,}")
        print(f"分类头: {params['classifier']:,}")
        print(f"动态模块: {params['dynamic']:,}")
        
        # 测试前向传播
        x = torch.randn(2, 8, 224, 224)
        
        # 正常前向
        out = model(x, hard=True)
        print(f"输出形状: {out.shape}")
        
        # 带详细信息的前向
        out, details = model(x, hard=True, return_details=True)
        if 'decisions' in details:
            print(f"路由决策数量: {len(details['decisions'])}")
        if 'input_spectral_attention' in details:
            print(f"输入谱注意力形状: {details['input_spectral_attention'].shape}")
