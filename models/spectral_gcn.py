import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GATConv, SAGEConv, ChebConv
from torch_geometric.nn import global_mean_pool, global_max_pool, global_add_pool
from typing import Optional, Tuple, List, Dict
import math


class SpectralGCNConv(nn.Module):
    """
    谱图卷积层
    基于图拉普拉斯算子的特征分解实现谱卷积
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        K: int = 3,
        bias: bool = True,
        dropout: float = 0.0
    ):
        """
        初始化谱图卷积层
        
        Args:
            in_channels: 输入特征维度
            out_channels: 输出特征维度
            K: 切比雪夫多项式阶数
            bias: 是否使用偏置
            dropout: Dropout率
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.K = K
        self.dropout = dropout
        
        # 可学习参数：切比雪夫多项式系数
        self.weights = nn.Parameter(torch.Tensor(K, in_channels, out_channels))
        
        if bias:
            self.bias = nn.Parameter(torch.Tensor(out_channels))
        else:
            self.register_parameter('bias', None)
        
        self.reset_parameters()
    
    def reset_parameters(self):
        """初始化参数"""
        nn.init.kaiming_uniform_(self.weights, nonlinearity='relu')
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    
    def normalize_adjacency(
        self,
        adjacency: torch.Tensor,
        add_self_loops: bool = True,
        symmetric: bool = True
    ) -> torch.Tensor:
        """
        归一化邻接矩阵
        
        Args:
            adjacency: 邻接矩阵 [N, N]
            add_self_loops: 是否添加自环
            symmetric: 是否使用对称归一化
        
        Returns:
            normalized_adj: 归一化后的邻接矩阵
        """
        N = adjacency.size(0)
        
        # 添加自环
        if add_self_loops:
            adjacency = adjacency + torch.eye(N, device=adjacency.device)
        
        # 计算度矩阵
        deg = torch.sum(adjacency, dim=1)
        
        if symmetric:
            # 对称归一化：D^(-1/2) A D^(-1/2)
            deg_inv_sqrt = torch.pow(deg, -0.5)
            deg_inv_sqrt[torch.isinf(deg_inv_sqrt)] = 0.0
            
            normalized_adj = deg_inv_sqrt.unsqueeze(1) * adjacency * deg_inv_sqrt.unsqueeze(0)
        else:
            # 行列归一化：D^(-1) A
            deg_inv = torch.pow(deg, -1)
            deg_inv[torch.isinf(deg_inv)] = 0.0
            
            normalized_adj = deg_inv.unsqueeze(1) * adjacency
        
        return normalized_adj
    
    def compute_chebyshev_polynomials(
        self,
        x: torch.Tensor,
        normalized_laplacian: torch.Tensor
    ) -> List[torch.Tensor]:
        """
        计算切比雪夫多项式
        
        Args:
            x: 输入特征 [N, in_channels]
            normalized_laplacian: 归一化拉普拉斯矩阵 [N, N]
        
        Returns:
            polynomials: 切比雪夫多项式列表 [K, N, in_channels]
        """
        K = self.K
        polynomials = []
        
        # T_0(x) = x
        polynomials.append(x)
        
        if K > 1:
            # T_1(x) = L * x
            t1 = torch.matmul(normalized_laplacian, x)
            polynomials.append(t1)
        
        # T_k(x) = 2 * L * T_{k-1}(x) - T_{k-2}(x)
        for k in range(2, K):
            tk = 2 * torch.matmul(normalized_laplacian, polynomials[k-1]) - polynomials[k-2]
            polynomials.append(tk)
        
        return polynomials
    
    def forward(
        self,
        x: torch.Tensor,
        adjacency: Optional[torch.Tensor] = None,
        normalized_laplacian: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 输入特征 [N, in_channels]
            adjacency: 邻接矩阵 [N, N]（可选）
            normalized_laplacian: 归一化拉普拉斯矩阵 [N, N]（可选）
        
        Returns:
            out: 输出特征 [N, out_channels]
        """
        if normalized_laplacian is None and adjacency is None:
            raise ValueError("需要提供adjacency或normalized_laplacian")
        
        # 计算归一化拉普拉斯
        if normalized_laplacian is None:
            normalized_adj = self.normalize_adjacency(adjacency)
            # 归一化拉普拉斯：L = I - D^(-1/2) A D^(-1/2)
            N = adjacency.size(0)
            normalized_laplacian = torch.eye(N, device=adjacency.device) - normalized_adj
        
        # 计算切比雪夫多项式
        polynomials = self.compute_chebyshev_polynomials(x, normalized_laplacian)
        
        # 聚合多项式特征
        out = torch.zeros(x.size(0), self.out_channels, device=x.device)
        
        for k in range(self.K):
            # T_k @ W_k
            out = out + torch.matmul(polynomials[k], self.weights[k])
        
        # 应用偏置
        if self.bias is not None:
            out = out + self.bias
        
        # Dropout
        if self.dropout > 0:
            out = F.dropout(out, p=self.dropout, training=self.training)
        
        return out


class GraphConvolutionLayer(nn.Module):
    """
    通用图卷积层
    支持多种图卷积操作
    """
    
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        conv_type: str = 'gcn',
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        **kwargs
    ):
        """
        初始化图卷积层
        
        Args:
            in_channels: 输入特征维度
            out_channels: 输出特征维度
            conv_type: 卷积类型
                - 'gcn': 图卷积网络
                - 'gat': 图注意力网络
                - 'sage': GraphSAGE
                - 'cheb': 切比雪夫谱卷积
                - 'spectral': 自定义谱卷积
            heads: 注意力头数（仅GAT有效）
            concat: 是否拼接注意力头输出（仅GAT有效）
            dropout: Dropout率
            **kwargs: 其他参数
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.conv_type = conv_type.lower()
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        
        # 根据卷积类型选择层
        if self.conv_type == 'gcn':
            self.conv = GCNConv(in_channels, out_channels, **kwargs)
        elif self.conv_type == 'gat':
            self.conv = GATConv(
                in_channels, out_channels,
                heads=heads, concat=concat, dropout=dropout, **kwargs
            )
            # 调整输出维度
            if concat:
                self.out_channels = out_channels * heads
            else:
                self.out_channels = out_channels
        elif self.conv_type == 'sage':
            self.conv = SAGEConv(in_channels, out_channels, **kwargs)
        elif self.conv_type == 'cheb':
            K = kwargs.get('K', 3)
            self.conv = ChebConv(in_channels, out_channels, K=K, **kwargs)
        elif self.conv_type == 'spectral':
            K = kwargs.get('K', 3)
            self.conv = SpectralGCNConv(in_channels, out_channels, K=K, dropout=dropout)
        else:
            raise ValueError(f"不支持的卷积类型: {conv_type}")
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        normalized_laplacian: Optional[torch.Tensor] = None,
        adjacency: Optional[torch.Tensor] = None,
        **kwargs
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征 [N, in_channels]
            edge_index: 边索引 [2, E]（PyG卷积使用）
            edge_attr: 边属性 [E, ...]（可选，PyG卷积使用）
            normalized_laplacian: 预计算的归一化拉普拉斯矩阵 [N, N]（仅spectral卷积）
            adjacency: 预计算的邻接矩阵 [N, N]（仅spectral卷积，会自动计算拉普拉斯）
        
        Returns:
            out: 输出特征 [N, out_channels]
        """
        if self.conv_type == 'spectral':
            # 自定义谱卷积需要预计算的拉普拉斯矩阵或邻接矩阵
            # 不再从edge_index动态构建稠密邻接矩阵（避免内存爆炸）
            if normalized_laplacian is None and adjacency is None:
                raise ValueError(
                    "Spectral卷积需要提供预计算的normalized_laplacian或adjacency矩阵。"
                    "请在图构建阶段预计算拉普拉斯矩阵，避免从edge_index动态构建稠密矩阵。"
                )
            out = self.conv(x, adjacency=adjacency, normalized_laplacian=normalized_laplacian)
        else:
            # PyG标准卷积
            if edge_attr is not None and self.conv_type == 'gcn':
                # GCN支持边权重
                out = self.conv(x, edge_index, edge_weight=edge_attr)
            else:
                out = self.conv(x, edge_index)
        
        return out


class GraphEncoder(nn.Module):
    """
    图编码器
    多层图卷积网络，用于编码图结构数据
    """
    
    def __init__(
        self,
        in_channels: int,
        hidden_channels: List[int],
        out_channels: int,
        conv_type: str = 'gcn',
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        use_batch_norm: bool = True,
        use_residual: bool = True,
        **kwargs
    ):
        """
        初始化图编码器
        
        Args:
            in_channels: 输入特征维度
            hidden_channels: 隐藏层维度列表
            out_channels: 输出特征维度
            conv_type: 卷积类型
            heads: 注意力头数（GAT使用）
            concat: 是否拼接注意力头输出（GAT使用）
            dropout: Dropout率
            use_batch_norm: 是否使用批归一化
            use_residual: 是否使用残差连接
            **kwargs: 其他参数
        """
        super().__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.out_channels = out_channels
        self.conv_type = conv_type
        self.heads = heads
        self.concat = concat
        self.use_batch_norm = use_batch_norm
        self.use_residual = use_residual
        self.dropout = dropout
        
        # 构建卷积层
        self.convs = nn.ModuleList()
        self.bns = nn.ModuleList()
        
        # 输入层
        current_channels = in_channels
        first_conv = GraphConvolutionLayer(
            current_channels, hidden_channels[0],
            conv_type=conv_type, heads=heads, concat=concat, dropout=dropout, **kwargs
        )
        self.convs.append(first_conv)
        current_channels = first_conv.out_channels
        
        if use_batch_norm:
            self.bns.append(nn.BatchNorm1d(current_channels))
        
        # 隐藏层
        for i in range(1, len(hidden_channels)):
            conv = GraphConvolutionLayer(
                current_channels, hidden_channels[i],
                conv_type=conv_type, heads=heads, concat=concat, dropout=dropout, **kwargs
            )
            self.convs.append(conv)
            current_channels = conv.out_channels
            
            if use_batch_norm:
                self.bns.append(nn.BatchNorm1d(current_channels))
        
        # 输出层：继承前序层的 heads 和 concat 参数
        # 对于 GAT，如果 concat=True 且 heads>1，前序层输出维度是 hidden_channels[-1] * heads
        # 输出层保持相同的 heads 和 concat 配置
        self.out_conv = GraphConvolutionLayer(
            current_channels, out_channels,
            conv_type=conv_type, heads=heads, concat=concat, dropout=dropout, **kwargs
        )
        
        # 更新输出维度（考虑 GAT 的 concat 情况）
        self.out_channels = self.out_conv.out_channels
        
        # 输出层 BN
        self.out_bn = nn.BatchNorm1d(self.out_channels) if use_batch_norm else None
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        edge_attr: Optional[torch.Tensor] = None,
        normalized_laplacian: Optional[torch.Tensor] = None,
        adjacency: Optional[torch.Tensor] = None,
        return_intermediate: bool = False
    ) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 节点特征 [N, in_channels]
            edge_index: 边索引 [2, E]（PyG卷积使用）
            edge_attr: 边属性 [E, ...]（可选，PyG卷积使用）
            normalized_laplacian: 预计算的归一化拉普拉斯矩阵 [N, N]（仅spectral卷积）
            adjacency: 预计算的邻接矩阵 [N, N]（仅spectral卷积）
            return_intermediate: 是否返回中间层特征
        
        Returns:
            out: 输出特征 [N, out_channels]
            或 (out, intermediate_list) 如果return_intermediate=True
        """
        intermediate = []
        h = x
        
        # 隐藏层
        for i, conv in enumerate(self.convs):
            h_prev = h
            h = conv(h, edge_index, edge_attr, normalized_laplacian=normalized_laplacian, adjacency=adjacency)
            
            # 残差连接
            if self.use_residual and h.shape == h_prev.shape:
                h = h + h_prev
            
            # 批归一化
            if self.use_batch_norm and i < len(self.bns):
                h = self.bns[i](h)
            
            # 激活和Dropout
            h = F.relu(h)
            if self.dropout > 0:
                h = F.dropout(h, p=self.dropout, training=self.training)
            
            if return_intermediate:
                intermediate.append(h)
        
        # 输出层
        out = self.out_conv(h, edge_index, edge_attr, normalized_laplacian=normalized_laplacian, adjacency=adjacency)
        
        if self.use_residual and out.shape == h.shape:
            out = out + h
        
        if self.out_bn is not None:
            out = self.out_bn(out)
        
        if return_intermediate:
            return out, intermediate
        
        return out
    
    def get_graph_embedding(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        normalized_laplacian: Optional[torch.Tensor] = None,
        adjacency: Optional[torch.Tensor] = None,
        pooling_type: str = 'mean'
    ) -> torch.Tensor:
        """
        获取整个图的嵌入表示（图级别）
        单图与批量图输出形状保持一致：[num_graphs, out_channels]
        
        Args:
            x: 节点特征 [N, in_channels]
            edge_index: 边索引 [2, E]
            batch: 批次索引 [N]，区分不同图（None表示单图）
            edge_attr: 边属性
            normalized_laplacian: 预计算的归一化拉普拉斯矩阵
            adjacency: 预计算的邻接矩阵
            pooling_type: 池化类型 ('mean', 'max', 'sum')
        
        Returns:
            graph_embedding: 图级别嵌入 [num_graphs, out_channels]
            单图时 batch=None，输出形状 [1, out_channels]
            批量图时 batch 有值，输出形状 [B, out_channels]
        """
        # 获取节点嵌入
        node_embeddings = self.forward(x, edge_index, edge_attr, normalized_laplacian, adjacency)
        
        # 图级别池化
        if batch is None:
            # 单图：显式创建 batch 向量，统一使用 PyG 的 global_pool
            # 这样单图和批量图的处理逻辑一致
            num_nodes = node_embeddings.size(0)
            batch = torch.zeros(num_nodes, dtype=torch.long, device=node_embeddings.device)
        
        # 统一使用 PyG 的 global_pool 函数
        if pooling_type == 'mean':
            graph_embedding = global_mean_pool(node_embeddings, batch)
        elif pooling_type == 'max':
            graph_embedding = global_max_pool(node_embeddings, batch)
        elif pooling_type == 'sum':
            graph_embedding = global_add_pool(node_embeddings, batch)
        else:
            graph_embedding = global_mean_pool(node_embeddings, batch)
        
        # 确保输出形状一致：[num_graphs, out_channels]
        # 单图时 batch 全为0，输出 [1, out_channels]
        # 批量图时输出 [B, out_channels]
        return graph_embedding


class GraphClassifier(nn.Module):
    """
    图分类器
    结合图编码器和分类头
    """
    
    def __init__(
        self,
        encoder: GraphEncoder,
        num_classes: int,
        hidden_channels: int = 512,
        dropout: float = 0.5
    ):
        """
        初始化图分类器
        
        Args:
            encoder: 图编码器
            num_classes: 类别数
            hidden_channels: 分类头隐藏层维度
            dropout: Dropout率
        """
        super().__init__()
        
        self.encoder = encoder
        self.num_classes = num_classes
        self.dropout = dropout
        
        # 分类头
        self.classifier = nn.Sequential(
            nn.Linear(encoder.out_channels, hidden_channels),
            nn.BatchNorm1d(hidden_channels),
            nn.ReLU(),
            nn.Dropout(p=dropout),
            nn.Linear(hidden_channels, num_classes)
        )
    
    def forward(
        self,
        x: torch.Tensor,
        edge_index: torch.Tensor,
        batch: Optional[torch.Tensor] = None,
        edge_attr: Optional[torch.Tensor] = None,
        normalized_laplacian: Optional[torch.Tensor] = None,
        adjacency: Optional[torch.Tensor] = None,
        pooling_type: str = 'mean'
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        前向传播
        
        Args:
            x: 节点特征 [N, in_channels]
            edge_index: 边索引 [2, E]
            batch: 批次索引 [N]
            edge_attr: 边属性
            normalized_laplacian: 预计算的归一化拉普拉斯矩阵
            adjacency: 预计算的邻接矩阵
            pooling_type: 池化类型
        
        Returns:
            logits: 分类logits [num_graphs, num_classes]
            graph_embedding: 图嵌入 [num_graphs, encoder.out_channels]
        """
        # 获取图嵌入
        graph_embedding = self.encoder.get_graph_embedding(
            x, edge_index, batch, edge_attr, normalized_laplacian, adjacency, pooling_type
        )
        
        # 分类
        logits = self.classifier(graph_embedding)
        
        return logits, graph_embedding


# 测试代码
if __name__ == "__main__":
    print("测试谱图卷积模块...")
    
    # 创建测试数据
    torch.manual_seed(42)
    np.random.seed(42)
    
    import numpy as np
    
    # 模拟图数据
    N = 50  # 节点数
    F = 8   # 输入特征维度
    E = 200 # 边数
    
    # 节点特征
    x = torch.randn(N, F)
    
    # 边索引（随机生成）
    edge_index = torch.randint(0, N, (2, E))
    # 确保是无向图
    edge_index = torch.cat([edge_index, torch.stack([edge_index[1], edge_index[0]])], dim=1)
    
    # 边属性
    edge_attr = torch.rand(edge_index.size(1))
    
    # 测试1: 谱图卷积层
    print("\n1. 测试谱图卷积层...")
    spectral_conv = SpectralGCNConv(
        in_channels=F,
        out_channels=16,
        K=3,
        dropout=0.1
    )
    
    # 构建邻接矩阵
    adjacency = torch.zeros(N, N)
    adjacency[edge_index[0], edge_index[1]] = edge_attr
    
    out = spectral_conv(x, adjacency=adjacency)
    print(f"   输入形状: {x.shape}")
    print(f"   输出形状: {out.shape}")
    
    # 测试2: 通用图卷积层
    print("\n2. 测试通用图卷积层（不同类型）...")
    
    conv_types = ['gcn', 'gat', 'sage', 'cheb']
    for conv_type in conv_types:
        if conv_type == 'gat':
            conv = GraphConvolutionLayer(F, 16, conv_type=conv_type, heads=2, concat=True)
        elif conv_type == 'cheb':
            conv = GraphConvolutionLayer(F, 16, conv_type=conv_type, K=3)
        else:
            conv = GraphConvolutionLayer(F, 16, conv_type=conv_type)
        
        out = conv(x, edge_index, edge_attr if conv_type == 'gcn' else None)
        print(f"   {conv_type.upper()}: 输入 {x.shape} -> 输出 {out.shape}")
    
    # 测试3: 图编码器
    print("\n3. 测试图编码器...")
    encoder = GraphEncoder(
        in_channels=F,
        hidden_channels=[32, 64],
        out_channels=128,
        conv_type='gcn',
        use_batch_norm=True,
        use_residual=True,
        dropout=0.1
    )
    
    out = encoder(x, edge_index, edge_attr)
    print(f"   编码器输出形状: {out.shape}")
    
    # 测试图级别嵌入
    batch = torch.zeros(N, dtype=torch.long)  # 单图
    graph_emb = encoder.get_graph_embedding(x, edge_index, batch, edge_attr, pooling_type='mean')
    print(f"   图级别嵌入形状: {graph_emb.shape}")
    
    # 测试4: 图分类器
    print("\n4. 测试图分类器...")
    classifier = GraphClassifier(
        encoder=encoder,
        num_classes=5,
        hidden_channels=256,
        dropout=0.5
    )
    
    logits, emb = classifier(x, edge_index, batch, edge_attr)
    print(f"   分类Logits形状: {logits.shape}")
    print(f"   图嵌入形状: {emb.shape}")
    
    print("\n所有测试完成!")
