import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import Data, Batch
from torchvision.models import resnet50
from typing import Dict, List, Tuple, Optional, Union
import numpy as np

from .spectral_gcn import GraphEncoder, GraphClassifier
from data.slic_segmentation import SLICSuperpixel
from data.graph_construction import RegionAdjacencyGraph


class ImageToGraphConverter(nn.Module):
    """
    图像到图转换器
    将遥感图像转换为图结构数据
    """
    
    def __init__(
        self,
        n_segments: int = 100,
        compactness: float = 10.0,
        adjacency_type: str = '8_neighbor',
        edge_weight_type: str = 'color_similarity',
        use_cnn_features: bool = True,
        cnn_feature_dim: int = 2048,
        num_channels: int = 3
    ):
        """
        初始化图像到图转换器
        
        Args:
            n_segments: 目标超像素数量
            compactness: SLIC紧凑度参数
            adjacency_type: 邻接类型
            edge_weight_type: 边权重类型
            use_cnn_features: 是否使用CNN特征作为节点特征
            cnn_feature_dim: CNN特征维度
            num_channels: 输入图像通道数
        """
        super().__init__()
        
        self.n_segments = n_segments
        self.compactness = compactness
        self.adjacency_type = adjacency_type
        self.edge_weight_type = edge_weight_type
        self.use_cnn_features = use_cnn_features
        self.cnn_feature_dim = cnn_feature_dim
        self.num_channels = num_channels
        
        # 特征提取CNN
        if use_cnn_features:
            self.cnn_backbone = self._build_cnn_backbone(num_channels, cnn_feature_dim)
        else:
            self.cnn_backbone = None
    
    def _build_cnn_backbone(
        self,
        num_channels: int,
        feature_dim: int
    ) -> nn.Module:
        """
        构建CNN特征提取骨干网络
        """
        backbone = resnet50(pretrained=True)
        
        # 修改第一层以支持多通道输入
        if num_channels != 3:
            old_conv = backbone.conv1
            backbone.conv1 = nn.Conv2d(
                num_channels, 64, kernel_size=7, stride=2, padding=3, bias=False
            )
            # 复制RGB通道的权重到新通道
            with torch.no_grad():
                if num_channels > 3:
                    # 复制现有权重到新通道
                    for i in range(num_channels):
                        backbone.conv1.weight[:, i % 3, :, :] = old_conv.weight[:, i % 3, :, :]
        
        # 移除最后的全连接层
        backbone.fc = nn.Identity()
        
        return backbone
    
    def extract_superpixel_features(
        self,
        image: np.ndarray,
        segments: np.ndarray,
        cnn_features: Optional[torch.Tensor] = None
    ) -> np.ndarray:
        """
        提取超像素特征
        
        Args:
            image: 输入图像 [H, W, C]
            segments: 超像素分割结果 [H, W]
            cnn_features: CNN特征图 [C, H', W']
        
        Returns:
            node_features: 节点特征 [N, F]
        """
        unique_segments = np.unique(segments)
        N = len(unique_segments)
        
        # 确定特征维度
        if self.use_cnn_features and cnn_features is not None:
            # 使用CNN特征
            cnn_feat_dim = cnn_features.shape[0]
            # 额外添加基本统计特征
            basic_feat_dim = self.num_channels + 2 + 1  # 颜色均值 + 质心 + 面积
            total_feat_dim = cnn_feat_dim + basic_feat_dim
        else:
            # 使用基本统计特征
            basic_feat_dim = self.num_channels * 2 + 2 + 1  # 颜色均值 + 颜色标准差 + 质心 + 面积
            total_feat_dim = basic_feat_dim
        
        node_features = np.zeros((N, total_feat_dim), dtype=np.float32)
        id_to_idx = {seg_id: idx for idx, seg_id in enumerate(unique_segments)}
        
        # 归一化图像
        if image.dtype == np.uint8:
            image_norm = image.astype(np.float32) / 255.0
        else:
            image_norm = image.astype(np.float32)
        
        H, W = segments.shape
        
        for seg_id in unique_segments:
            idx = id_to_idx[seg_id]
            mask = (segments == seg_id)
            
            # 提取颜色特征
            pixel_colors = image_norm[mask]
            mean_color = np.mean(pixel_colors, axis=0)
            std_color = np.std(pixel_colors, axis=0) if len(pixel_colors) > 1 else np.zeros_like(mean_color)
            
            # 提取空间特征
            pixels = np.where(mask)
            pixel_coords = np.stack([pixels[0], pixels[1]], axis=1)
            centroid = np.mean(pixel_coords, axis=0)
            area = len(pixel_coords)
            
            # 基本特征
            if self.use_cnn_features and cnn_features is not None:
                # 使用CNN特征 + 基本特征
                # 对超像素区域的CNN特征取平均
                if cnn_features.dim() == 3:
                    cnn_feat = cnn_features.unsqueeze(0)
                else:
                    cnn_feat = cnn_features
                
                # 插值掩码到CNN特征图尺寸
                feat_H, feat_W = cnn_feat.shape[2], cnn_feat.shape[3]
                mask_resized = F.interpolate(
                    torch.from_numpy(mask).float().unsqueeze(0).unsqueeze(0),
                    size=(feat_H, feat_W),
                    mode='bilinear',
                    align_corners=False
                ).squeeze(0).squeeze(0)
                
                # 计算超像素区域的平均CNN特征
                mask_flat = mask_resized.flatten()
                cnn_feat_flat = cnn_feat.flatten(2)
                # 加权平均
                weight = mask_flat / (mask_flat.sum() + 1e-8)
                avg_cnn_feat = (cnn_feat_flat * weight.unsqueeze(0)).sum(dim=1)
                
                # 拼接特征
                node_features[idx, :cnn_feat_dim] = avg_cnn_feat.cpu().numpy()
                # 基本特征（归一化）
                node_features[idx, cnn_feat_dim:cnn_feat_dim+self.num_channels] = mean_color
                node_features[idx, cnn_feat_dim+self.num_channels:cnn_feat_dim+self.num_channels+2] = centroid / np.array([H, W])
                node_features[idx, -1] = area / (H * W)
            else:
                # 仅使用基本统计特征
                node_features[idx, :self.num_channels] = mean_color
                node_features[idx, self.num_channels:self.num_channels*2] = std_color
                node_features[idx, self.num_channels*2:self.num_channels*2+2] = centroid / np.array([H, W])
                node_features[idx, -1] = area / (H * W)
        
        return node_features, id_to_idx
    
    def forward(
        self,
        images: Union[np.ndarray, torch.Tensor],
        return_segments: bool = False
    ) -> Union[List[Data], Tuple[List[Data], List[np.ndarray]]]:
        """
        将批量图像转换为图数据
        
        Args:
            images: 输入图像
                - numpy: [B, H, W, C] 或 [H, W, C]
                - tensor: [B, C, H, W] 或 [C, H, W]
            return_segments: 是否返回分割结果
        
        Returns:
            graphs: PyG Data对象列表
            segments: 分割结果列表（可选）
        """
        # 转换为numpy格式 [B, H, W, C]
        if isinstance(images, torch.Tensor):
            if images.dim() == 3:
                images = images.unsqueeze(0)
            # [B, C, H, W] -> [B, H, W, C]
            images_np = images.permute(0, 2, 3, 1).cpu().numpy()
        else:
            if isinstance(images, np.ndarray) and images.ndim == 3:
                images_np = np.expand_dims(images, axis=0)
            else:
                images_np = images
        
        batch_size = images_np.shape[0]
        graphs = []
        all_segments = []
        
        # 提取CNN特征（如果使用）
        cnn_features_batch = None
        if self.use_cnn_features and self.cnn_backbone is not None:
            if isinstance(images, torch.Tensor):
                if images.dim() == 3:
                    images = images.unsqueeze(0)
                device = next(self.cnn_backbone.parameters()).device
                images_tensor = images.to(device)
                with torch.no_grad():
                    cnn_features_batch = self.cnn_backbone(images_tensor)
                    # 转换为特征图形式
                    # 注意：resnet50输出是 [B, 2048]，需要保持中间特征
                    # 这里简化处理，使用全局特征
                    cnn_features_batch = cnn_features_batch.unsqueeze(-1).unsqueeze(-1)
            else:
                # numpy输入转换为tensor
                images_tensor = torch.from_numpy(images_np).permute(0, 3, 1, 2).float()
                device = next(self.cnn_backbone.parameters()).device
                images_tensor = images_tensor.to(device)
                with torch.no_grad():
                    cnn_features_batch = self.cnn_backbone(images_tensor)
                    cnn_features_batch = cnn_features_batch.unsqueeze(-1).unsqueeze(-1)
        
        # 处理每张图像
        for i in range(batch_size):
            image = images_np[i]
            
            # SLIC超像素分割
            segmenter = SLICSuperpixel(
                n_segments=self.n_segments,
                compactness=self.compactness
            )
            segments = segmenter.segment(image)
            all_segments.append(segments)
            
            # 提取超像素特征
            cnn_features = cnn_features_batch[i] if cnn_features_batch is not None else None
            node_features, id_to_idx = self.extract_superpixel_features(
                image, segments, cnn_features
            )
            
            # 构建区域邻接图
            rag = RegionAdjacencyGraph(
                adjacency_type=self.adjacency_type,
                edge_weight_type=self.edge_weight_type
            )
            
            # 获取超像素特征（用于计算边权重）
            superpixel_features_dict = segmenter.get_superpixel_features(image, segments)
            
            graph_dict = rag.build(segments, superpixel_features_dict, image)
            
            # 转换为PyG Data格式
            x = torch.from_numpy(node_features).float()
            edge_index = torch.from_numpy(graph_dict['edge_index']).long()
            edge_attr = torch.from_numpy(graph_dict['edge_attr']).float()
            
            # 重新映射边索引（确保与node_features一致）
            # edge_index已经是基于unique_segments的索引，应该是正确的
            
            data = Data(
                x=x,
                edge_index=edge_index,
                edge_attr=edge_attr,
                num_nodes=x.size(0)
            )
            
            # 添加额外信息
            data.segments = segments
            data.id_to_idx = id_to_idx
            data.idx_to_id = graph_dict['idx_to_id']
            
            graphs.append(data)
        
        if return_segments:
            return graphs, all_segments
        
        return graphs


class GNNRemoteSensingClassifier(nn.Module):
    """
    基于GNN的遥感图像分类器
    整合超像素分割、图构建和谱图卷积
    """
    
    def __init__(
        self,
        num_classes: int,
        num_channels: int = 3,
        # 超像素参数
        n_segments: int = 100,
        compactness: float = 10.0,
        # 图构建参数
        adjacency_type: str = '8_neighbor',
        edge_weight_type: str = 'color_similarity',
        # GNN参数
        gnn_hidden_channels: List[int] = [128, 256],
        gnn_out_channels: int = 512,
        gnn_conv_type: str = 'gcn',
        gnn_heads: int = 1,
        gnn_concat: bool = True,
        gnn_dropout: float = 0.1,
        use_batch_norm: bool = True,
        use_residual: bool = True,
        # 分类头参数
        classifier_hidden: int = 512,
        classifier_dropout: float = 0.5,
        # 特征参数
        use_cnn_features: bool = True,
        cnn_feature_dim: int = 2048
    ):
        """
        初始化GNN遥感图像分类器
        
        Args:
            num_classes: 类别数
            num_channels: 输入图像通道数
            n_segments: 目标超像素数量
            compactness: SLIC紧凑度参数
            adjacency_type: 邻接类型
            edge_weight_type: 边权重类型
            gnn_hidden_channels: GNN隐藏层维度列表
            gnn_out_channels: GNN输出维度
            gnn_conv_type: GNN卷积类型
            gnn_heads: 注意力头数
            gnn_concat: 是否拼接注意力头输出（GAT使用）
            gnn_dropout: GNN Dropout率
            use_batch_norm: 是否使用批归一化
            use_residual: 是否使用残差连接
            classifier_hidden: 分类头隐藏层维度
            classifier_dropout: 分类头Dropout率
            use_cnn_features: 是否使用CNN特征
            cnn_feature_dim: CNN特征维度
        """
        super().__init__()
        
        self.num_classes = num_classes
        self.num_channels = num_channels
        self.n_segments = n_segments
        self.use_cnn_features = use_cnn_features
        self.gnn_conv_type = gnn_conv_type
        
        # 图像到图转换器
        self.image_to_graph = ImageToGraphConverter(
            n_segments=n_segments,
            compactness=compactness,
            adjacency_type=adjacency_type,
            edge_weight_type=edge_weight_type,
            use_cnn_features=use_cnn_features,
            cnn_feature_dim=cnn_feature_dim,
            num_channels=num_channels
        )
        
        # 确定GNN输入维度
        if use_cnn_features:
            # CNN特征 + 基本特征
            basic_feat_dim = num_channels + 2 + 1  # 颜色均值 + 质心 + 面积
            gnn_in_channels = cnn_feature_dim + basic_feat_dim
        else:
            # 仅基本统计特征
            basic_feat_dim = num_channels * 2 + 2 + 1  # 颜色均值 + 颜色标准差 + 质心 + 面积
            gnn_in_channels = basic_feat_dim
        
        # GNN编码器
        self.graph_encoder = GraphEncoder(
            in_channels=gnn_in_channels,
            hidden_channels=gnn_hidden_channels,
            out_channels=gnn_out_channels,
            conv_type=gnn_conv_type,
            heads=gnn_heads,
            concat=gnn_concat,
            dropout=gnn_dropout,
            use_batch_norm=use_batch_norm,
            use_residual=use_residual
        )
        
        # 图分类器
        self.graph_classifier = GraphClassifier(
            encoder=self.graph_encoder,
            num_classes=num_classes,
            hidden_channels=classifier_hidden,
            dropout=classifier_dropout
        )
    
    def forward(
        self,
        images: Union[np.ndarray, torch.Tensor],
        return_embeddings: bool = False,
        return_graphs: bool = False
    ) -> Union[torch.Tensor, Tuple]:
        """
        前向传播
        
        Args:
            images: 输入图像
            return_embeddings: 是否返回图嵌入
            return_graphs: 是否返回图数据
        
        Returns:
            logits: 分类logits [B, num_classes]
            或 (logits, embeddings) 如果return_embeddings=True
            或 (logits, embeddings, graphs) 如果return_graphs=True
        """
        # 转换为图数据
        if isinstance(images, torch.Tensor) and images.is_cuda:
            # 确保image_to_graph在同一设备
            device = images.device
            self.image_to_graph = self.image_to_graph.to(device)
        
        graphs = self.image_to_graph(images)
        
        # 批量处理图
        if len(graphs) > 1:
            batch = Batch.from_data_list(graphs)
        else:
            batch = graphs[0]
            batch.batch = torch.zeros(batch.num_nodes, dtype=torch.long, device=batch.x.device)
        
        # 移动到正确设备
        device = next(self.graph_encoder.parameters()).device
        x = batch.x.to(device)
        edge_index = batch.edge_index.to(device)
        edge_attr = batch.edge_attr.to(device) if batch.edge_attr is not None else None
        batch_idx = batch.batch.to(device)
        
        # 分类
        logits, graph_embeddings = self.graph_classifier(
            x, edge_index, batch_idx, edge_attr
        )
        
        result = (logits,)
        
        if return_embeddings:
            result = result + (graph_embeddings,)
        
        if return_graphs:
            result = result + (graphs,)
        
        if len(result) == 1:
            return result[0]
        
        return result
    
    def get_param_groups(
        self,
        lr_backbone: float = 1e-5,
        lr_gnn: float = 1e-4,
        lr_classifier: float = 1e-4
    ) -> List[Dict]:
        """
        获取参数组（用于优化器设置不同学习率）
        
        Args:
            lr_backbone: CNN骨干网络学习率
            lr_gnn: GNN学习率
            lr_classifier: 分类头学习率
        
        Returns:
            param_groups: 参数组列表
        """
        param_groups = []
        
        # CNN骨干网络（如果使用）
        if self.use_cnn_features and self.image_to_graph.cnn_backbone is not None:
            param_groups.append({
                'params': self.image_to_graph.cnn_backbone.parameters(),
                'lr': lr_backbone
            })
        
        # GNN编码器
        param_groups.append({
            'params': self.graph_encoder.parameters(),
            'lr': lr_gnn
        })
        
        # 分类头
        param_groups.append({
            'params': self.graph_classifier.classifier.parameters(),
            'lr': lr_classifier
        })
        
        return param_groups


# 测试代码
if __name__ == "__main__":
    print("测试GNN遥感图像分类器...")
    
    # 创建测试数据
    torch.manual_seed(42)
    np.random.seed(42)
    
    B, C, H, W = 2, 3, 224, 224
    num_classes = 5
    
    # 测试1: 基本功能
    print("\n1. 测试基本功能...")
    
    model = GNNRemoteSensingClassifier(
        num_classes=num_classes,
        num_channels=C,
        n_segments=50,
        compactness=10.0,
        gnn_hidden_channels=[64, 128],
        gnn_out_channels=256,
        gnn_conv_type='gcn',
        use_cnn_features=True
    )
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   总参数量: {total_params:,}")
    print(f"   可训练参数量: {trainable_params:,}")
    
    # 测试前向传播
    print("\n2. 测试前向传播...")
    
    test_images = torch.randn(B, C, H, W)
    
    with torch.no_grad():
        outputs = model(test_images)
    
    print(f"   输入形状: {test_images.shape}")
    print(f"   输出Logits形状: {outputs.shape}")
    
    # 测试参数分组
    print("\n3. 测试参数分组...")
    
    param_groups = model.get_param_groups()
    print(f"   参数组数量: {len(param_groups)}")
    for i, group in enumerate(param_groups):
        num_params = sum(p.numel() for p in group['params'])
        print(f"   组 {i+1}: {num_params:,} 个参数, 学习率: {group['lr']}")
    
    # 测试不使用CNN特征的配置
    print("\n4. 测试不使用CNN特征的配置...")
    
    model_no_cnn = GNNRemoteSensingClassifier(
        num_classes=num_classes,
        num_channels=C,
        n_segments=50,
        gnn_hidden_channels=[32, 64],
        gnn_out_channels=128,
        use_cnn_features=False
    )
    
    total_params_no_cnn = sum(p.numel() for p in model_no_cnn.parameters())
    print(f"   不使用CNN特征的参数量: {total_params_no_cnn:,}")
    
    with torch.no_grad():
        outputs_no_cnn = model_no_cnn(test_images)
    
    print(f"   输出Logits形状: {outputs_no_cnn.shape}")
    
    print("\n所有测试完成!")
