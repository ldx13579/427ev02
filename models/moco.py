import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms
from typing import Dict, List, Tuple, Optional, Union, Callable
import numpy as np
import copy


class MoCoQueue:
    """
    MoCo队列
    用于存储负样本的特征队列
    """
    
    def __init__(
        self,
        queue_size: int = 65536,
        feature_dim: int = 128,
        device: Optional[torch.device] = None
    ):
        """
        初始化MoCo队列
        
        Args:
            queue_size: 队列大小
            feature_dim: 特征维度
            device: 设备
        """
        self.queue_size = queue_size
        self.feature_dim = feature_dim
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 初始化队列
        self.queue = None
        self.queue_ptr = None
        self._init_queue()
    
    def _init_queue(self):
        """初始化队列"""
        self.queue = torch.randn(self.feature_dim, self.queue_size, device=self.device)
        self.queue = F.normalize(self.queue, dim=0)
        self.queue_ptr = torch.zeros(1, dtype=torch.long, device=self.device)
    
    @torch.no_grad()
    def enqueue(self, features: torch.Tensor):
        """
        将特征入队
        
        Args:
            features: 特征张量 [B, D]
        """
        batch_size = features.shape[0]
        
        # 归一化特征
        features = F.normalize(features, dim=1)
        
        # 计算可入队的数量
        ptr = int(self.queue_ptr)
        # 处理队列溢出
        if ptr + batch_size > self.queue_size:
            # 分两部分入队
            first_part = self.queue_size - ptr
            self.queue[:, ptr:ptr + first_part] = features[:first_part].T
            
            # 从头开始
            second_part = batch_size - first_part
            self.queue[:, :second_part] = features[first_part:].T
            self.queue_ptr[0] = second_part
        else:
            self.queue[:, ptr:ptr + batch_size] = features.T
            self.queue_ptr[0] = (ptr + batch_size) % self.queue_size
    
    def get_queue(self) -> torch.Tensor:
        """获取队列中的所有特征"""
        return self.queue
    
    def reset(self):
        """重置队列"""
        self._init_queue()
    
    def state_dict(self) -> Dict:
        """获取状态字典"""
        return {
            'queue': self.queue.cpu(),
            'queue_ptr': self.queue_ptr.cpu(),
            'queue_size': self.queue_size,
            'feature_dim': self.feature_dim
        }
    
    def load_state_dict(self, state_dict: Dict):
        """加载状态字典"""
        self.queue = state_dict['queue'].to(self.device)
        self.queue_ptr = state_dict['queue_ptr'].to(self.device)


class MoCo(nn.Module):
    """
    MoCo v2 动量对比学习框架
    用于无监督预训练
    """
    
    def __init__(
        self,
        base_encoder: nn.Module,
        feature_dim: int = 128,
        queue_size: int = 65536,
        momentum: float = 0.999,
        temperature: float = 0.07,
        mlp: bool = True,
        device: Optional[torch.device] = None
    ):
        """
        初始化MoCo
        
        Args:
            base_encoder: 基础编码器
            feature_dim: 特征输出维度
            queue_size: 队列大小
            momentum: 动量系数
            temperature: 温度参数
            mlp: 是否使用MLP投影头
            device: 设备
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature
        self.mlp = mlp
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建查询编码器（在线更新）
        self.encoder_q = base_encoder
        
        # 创建键编码器（动量更新）
        self.encoder_k = copy.deepcopy(base_encoder)
        
        # 冻结键编码器的参数
        for param_k in self.encoder_k.parameters():
            param_k.requires_grad = False
        
        # 创建投影头
        # 假设编码器的输出维度
        # 尝试推断编码器输出维度
        self._setup_projection_head(mlp)
        
        # 创建队列
        self.queue = MoCoQueue(
            queue_size=queue_size,
            feature_dim=feature_dim,
            device=self.device
        )
    
    def _setup_projection_head(self, mlp: bool):
        """设置投影头"""
        # 这里需要根据实际编码器调整
        # 假设编码器的输出是2048维（ResNet-50）
        # 或者使用一个简单的方法：添加一个自适应层
        
        # 检查编码器是否有fc层（如ResNet）
        if hasattr(self.encoder_q, 'fc'):
            in_features = self.encoder_q.fc.in_features
            # 替换fc层
            if mlp:
                self.encoder_q.fc = nn.Sequential(
                    nn.Linear(in_features, in_features),
                    nn.ReLU(),
                    nn.Linear(in_features, self.feature_dim)
                )
                self.encoder_k.fc = nn.Sequential(
                    nn.Linear(in_features, in_features),
                    nn.ReLU(),
                    nn.Linear(in_features, self.feature_dim)
                )
            else:
                self.encoder_q.fc = nn.Linear(in_features, self.feature_dim)
                self.encoder_k.fc = nn.Linear(in_features, self.feature_dim)
    
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """
        动量更新键编码器
        """
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
    
    @torch.no_grad()
    def _batch_shuffle(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        批量洗牌（用于多GPU训练）
        """
        batch_size = x.shape[0]
        idx_shuffle = torch.randperm(batch_size, device=self.device)
        idx_unshuffle = torch.argsort(idx_shuffle)
        
        return x[idx_shuffle], idx_unshuffle
    
    @torch.no_grad()
    def _batch_unshuffle(self, x: torch.Tensor, idx_unshuffle: torch.Tensor) -> torch.Tensor:
        """
        批量反洗牌
        """
        return x[idx_unshuffle]
    
    def forward(
        self,
        im_q: torch.Tensor,
        im_k: torch.Tensor,
        return_embeddings: bool = False
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        前向传播
        
        Args:
            im_q: 查询图像 [B, C, H, W]
            im_k: 键图像 [B, C, H, W]（不同视图）
            return_embeddings: 是否返回原始嵌入
        
        Returns:
            logits: 对比学习logits [B, 1+K]
            labels: 标签 [B]（第一个位置是正样本）
            或 (logits, labels, q, k) 如果return_embeddings=True
        """
        # 计算查询特征
        q = self.encoder_q(im_q)
        q = F.normalize(q, dim=1)
        
        # 计算键特征（动量编码器）
        with torch.no_grad():
            # 动量更新键编码器
            self._momentum_update_key_encoder()
            
            # 洗牌（用于多GPU）
            im_k, idx_unshuffle = self._batch_shuffle(im_k)
            
            # 计算键特征
            k = self.encoder_k(im_k)
            k = F.normalize(k, dim=1)
            
            # 反洗牌
            k = self._batch_unshuffle(k, idx_unshuffle)
        
        # 计算正样本相似度
        # Einstein sum: N是批次大小，D是特征维度
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        
        # 计算负样本相似度（从队列中）
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.get_queue().clone().detach()])
        
        # 拼接logits: [N, 1+K]
        logits = torch.cat([l_pos, l_neg], dim=1)
        
        # 应用温度
        logits = logits / self.temperature
        
        # 标签：正样本在第0位
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=self.device)
        
        # 入队新的键特征
        self.queue.enqueue(k)
        
        if return_embeddings:
            return logits, labels, q, k
        
        return logits, labels
    
    def get_encoder(self) -> nn.Module:
        """获取训练好的查询编码器（用于下游任务）"""
        # 移除投影头，返回原始编码器
        if hasattr(self.encoder_q, 'fc'):
            # 保存原始fc层，然后替换为Identity
            original_fc = self.encoder_q.fc
            self.encoder_q.fc = nn.Identity()
            encoder = copy.deepcopy(self.encoder_q)
            self.encoder_q.fc = original_fc
            return encoder
        return self.encoder_q


class GNNMoCo(nn.Module):
    """
    基于GNN的MoCo变体
    用于图结构数据的对比学习
    """
    
    def __init__(
        self,
        base_encoder: nn.Module,
        feature_dim: int = 128,
        queue_size: int = 65536,
        momentum: float = 0.999,
        temperature: float = 0.07,
        mlp: bool = True,
        device: Optional[torch.device] = None
    ):
        """
        初始化GNN MoCo
        
        Args:
            base_encoder: 基础GNN编码器
            feature_dim: 特征输出维度
            queue_size: 队列大小
            momentum: 动量系数
            temperature: 温度参数
            mlp: 是否使用MLP投影头
            device: 设备
        """
        super().__init__()
        
        self.feature_dim = feature_dim
        self.queue_size = queue_size
        self.momentum = momentum
        self.temperature = temperature
        self.mlp = mlp
        self.device = device if device is not None else torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # 创建查询编码器
        self.encoder_q = base_encoder
        
        # 创建键编码器
        self.encoder_k = copy.deepcopy(base_encoder)
        
        # 冻结键编码器
        for param_k in self.encoder_k.parameters():
            param_k.requires_grad = False
        
        # 投影头（将图嵌入映射到对比空间）
        # 假设编码器输出是graph_embedding
        if mlp:
            self.projector_q = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, feature_dim)
            )
            self.projector_k = nn.Sequential(
                nn.Linear(feature_dim, feature_dim),
                nn.ReLU(),
                nn.Linear(feature_dim, feature_dim)
            )
        else:
            self.projector_q = nn.Identity()
            self.projector_k = nn.Identity()
        
        # 创建队列
        self.queue = MoCoQueue(
            queue_size=queue_size,
            feature_dim=feature_dim,
            device=self.device
        )
    
    @torch.no_grad()
    def _momentum_update_key_encoder(self):
        """
        动量更新键编码器和投影头
        """
        # 更新编码器
        for param_q, param_k in zip(self.encoder_q.parameters(), self.encoder_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
        
        # 更新投影头
        for param_q, param_k in zip(self.projector_q.parameters(), self.projector_k.parameters()):
            param_k.data = param_k.data * self.momentum + param_q.data * (1. - self.momentum)
    
    def forward(
        self,
        graph_q: Tuple,
        graph_k: Tuple,
        return_embeddings: bool = False
    ) -> Union[Tuple[torch.Tensor, torch.Tensor], Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """
        前向传播（图版本）
        
        Args:
            graph_q: 查询图数据 (x, edge_index, batch, edge_attr)
            graph_k: 键图数据 (x, edge_index, batch, edge_attr)
            return_embeddings: 是否返回原始嵌入
        
        Returns:
            logits, labels, (q, k)
        """
        # 解包图数据
        x_q, edge_index_q, batch_q, edge_attr_q = graph_q
        x_k, edge_index_k, batch_k, edge_attr_k = graph_k
        
        # 计算查询特征
        # 假设encoder返回(logits, graph_embedding)或仅graph_embedding
        output_q = self.encoder_q(x_q, edge_index_q, batch_q, edge_attr_q)
        if isinstance(output_q, tuple):
            _, graph_emb_q = output_q
        else:
            graph_emb_q = output_q
        
        q = self.projector_q(graph_emb_q)
        q = F.normalize(q, dim=1)
        
        # 计算键特征
        with torch.no_grad():
            self._momentum_update_key_encoder()
            
            output_k = self.encoder_k(x_k, edge_index_k, batch_k, edge_attr_k)
            if isinstance(output_k, tuple):
                _, graph_emb_k = output_k
            else:
                graph_emb_k = output_k
            
            k = self.projector_k(graph_emb_k)
            k = F.normalize(k, dim=1)
        
        # 对比学习计算
        l_pos = torch.einsum('nc,nc->n', [q, k]).unsqueeze(-1)
        l_neg = torch.einsum('nc,ck->nk', [q, self.queue.get_queue().clone().detach()])
        
        logits = torch.cat([l_pos, l_neg], dim=1)
        logits = logits / self.temperature
        
        labels = torch.zeros(logits.shape[0], dtype=torch.long, device=self.device)
        
        self.queue.enqueue(k)
        
        if return_embeddings:
            return logits, labels, q, k
        
        return logits, labels


class MoCoLoss(nn.Module):
    """
    MoCo对比学习损失函数
    封装InfoNCE损失
    """
    
    def __init__(self, temperature: float = 0.07):
        """
        初始化MoCo损失
        
        Args:
            temperature: 温度参数
        """
        super().__init__()
        self.temperature = temperature
        self.criterion = nn.CrossEntropyLoss()
    
    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor
    ) -> torch.Tensor:
        """
        计算损失
        
        Args:
            logits: [B, 1+K]
            labels: [B]
        
        Returns:
            loss: 标量损失
        """
        return self.criterion(logits, labels)


class GraphContrastiveAugmentation:
    """
    图结构数据的对比增强
    用于生成不同视图的图数据
    """
    
    def __init__(
        self,
        node_drop_prob: float = 0.2,
        edge_drop_prob: float = 0.2,
        feature_mask_prob: float = 0.1,
        num_views: int = 2
    ):
        """
        初始化图增强
        
        Args:
            node_drop_prob: 节点丢弃概率
            edge_drop_prob: 边丢弃概率
            feature_mask_prob: 特征掩码概率
            num_views: 视图数量
        """
        self.node_drop_prob = node_drop_prob
        self.edge_drop_prob = edge_drop_prob
        self.feature_mask_prob = feature_mask_prob
        self.num_views = num_views
    
    def augment_node_drop(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        节点丢弃增强
        """
        num_nodes = x.size(0)
        
        # 随机选择要保留的节点
        keep_mask = torch.rand(num_nodes, device=x.device) > self.node_drop_prob
        keep_indices = torch.where(keep_mask)[0]
        
        # 确保至少保留一个节点
        if len(keep_indices) == 0:
            keep_indices = torch.tensor([0], device=x.device)
        
        # 重新索引边
        # 创建映射表
        node_map = torch.full((num_nodes,), -1, dtype=torch.long, device=x.device)
        node_map[keep_indices] = torch.arange(len(keep_indices), device=x.device)
        
        # 过滤边
        row, col = edge_index
        mask_keep = keep_mask[row] & keep_mask[col]
        
        new_edge_index = edge_index[:, mask_keep]
        new_edge_index = node_map[new_edge_index]
        
        # 过滤特征
        new_x = x[keep_indices]
        
        # 更新batch
        new_batch = batch[keep_indices] if batch is not None else None
        
        return new_x, new_edge_index, new_batch
    
    def augment_edge_drop(
        self,
        edge_index: torch.Tensor,
        num_edges: Optional[int] = None
    ) -> torch.Tensor:
        """
        边丢弃增强
        """
        if num_edges is None:
            num_edges = edge_index.size(1)
        
        # 随机选择要保留的边
        keep_mask = torch.rand(num_edges, device=edge_index.device) > self.edge_drop_prob
        
        return edge_index[:, keep_mask]
    
    def augment_feature_mask(
        self,
        x: torch.Tensor
    ) -> torch.Tensor:
        """
        特征掩码增强
        """
        mask = torch.rand_like(x) < self.feature_mask_prob
        x_aug = x.clone()
        x_aug[mask] = 0.0
        
        return x_aug
    
    def __call__(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None
    ) -> List[Tuple]:
        """
        生成多个增强视图
        
        Returns:
            views: 视图列表，每个元素是 (x, edge_index, batch, edge_attr)
        """
        views = []
        
        for _ in range(self.num_views):
            x_aug = x.clone()
            edge_index_aug = edge_index.clone()
            batch_aug = batch.clone() if batch is not None else None
            edge_attr_aug = edge_attr.clone() if edge_attr is not None else None
            
            # 应用增强
            # 1. 特征掩码
            if self.feature_mask_prob > 0:
                x_aug = self.augment_feature_mask(x_aug)
            
            # 2. 边丢弃
            if self.edge_drop_prob > 0:
                edge_index_aug = self.augment_edge_drop(edge_index_aug)
            
            # 3. 节点丢弃
            if self.node_drop_prob > 0:
                x_aug, edge_index_aug, batch_aug = self.augment_node_drop(
                    x_aug, edge_index_aug, batch_aug
                )
            
            views.append((x_aug, edge_index_aug, batch_aug, edge_attr_aug))
        
        return views


# 测试代码
if __name__ == "__main__":
    print("测试MoCo模块...")
    
    # 测试1: MoCo队列
    print("\n1. 测试MoCo队列...")
    queue = MoCoQueue(queue_size=100, feature_dim=128)
    
    # 测试入队
    test_features = torch.randn(10, 128)
    queue.enqueue(test_features)
    print(f"   队列指针位置: {queue.queue_ptr.item()}")
    
    # 测试2: MoCo基础类（使用简单MLP作为编码器）
    print("\n2. 测试MoCo基础类...")
    
    # 创建简单编码器
    class SimpleEncoder(nn.Module):
        def __init__(self, in_dim=512, out_dim=128):
            super().__init__()
            self.fc = nn.Linear(in_dim, out_dim)
        
        def forward(self, x):
            return self.fc(x)
    
    encoder = SimpleEncoder(in_dim=512, out_dim=128)
    
    moco = MoCo(
        base_encoder=encoder,
        feature_dim=128,
        queue_size=1000,
        momentum=0.999,
        temperature=0.07
    )
    
    # 测试前向传播
    B = 8
    im_q = torch.randn(B, 512)  # 模拟特征输入
    im_k = torch.randn(B, 512)
    
    with torch.no_grad():
        logits, labels = moco(im_q, im_k)
    
    print(f"   Logits形状: {logits.shape}")
    print(f"   Labels形状: {labels.shape}")
    
    # 测试3: 对比增强
    print("\n3. 测试图对比增强...")
    
    augmentor = GraphContrastiveAugmentation(
        node_drop_prob=0.2,
        edge_drop_prob=0.2,
        feature_mask_prob=0.1
    )
    
    # 创建测试图数据
    N = 50  # 节点数
    F = 16   # 特征维度
    E = 200  # 边数
    
    x = torch.randn(N, F)
    edge_index = torch.randint(0, N, (2, E))
    batch = torch.zeros(N, dtype=torch.long)
    
    # 生成增强视图
    views = augmentor(x, edge_index, batch)
    
    print(f"   生成了 {len(views)} 个增强视图")
    for i, (x_v, ei_v, b_v, _) in enumerate(views):
        print(f"   视图 {i+1}: 节点数={x_v.shape[0]}, 边数={ei_v.shape[1]}")
    
    print("\n所有测试完成!")
