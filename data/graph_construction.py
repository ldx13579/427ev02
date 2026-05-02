import numpy as np
import cv2
from typing import Dict, List, Tuple, Optional, Union
import torch
import torch.nn.functional as F
from scipy.sparse import csr_matrix, lil_matrix
import networkx as nx


class RegionAdjacencyGraph:
    """
    区域邻接图(RAG)构建器
    根据超像素分割结果构建图结构
    """
    
    def __init__(
        self,
        adjacency_type: str = '8_neighbor',
        edge_weight_type: str = 'color_similarity',
        sigma: float = 1.0,
        include_self_loops: bool = False
    ):
        """
        初始化区域邻接图构建器
        
        Args:
            adjacency_type: 邻接类型
                - '4_neighbor': 4邻域（上下左右）
                - '8_neighbor': 8邻域（包含对角线）
                - 'morphological': 形态学膨胀邻接
            edge_weight_type: 边权重类型
                - 'color_similarity': 颜色相似度
                - 'distance': 空间距离
                - 'combined': 颜色相似度 + 距离
                - 'binary': 二值边（无权重）
            sigma: 高斯核参数
            include_self_loops: 是否包含自环
        """
        self.adjacency_type = adjacency_type
        self.edge_weight_type = edge_weight_type
        self.sigma = sigma
        self.include_self_loops = include_self_loops
        
        # 缓存图结构
        self._adjacency = None
        self._edge_index = None
        self._edge_attr = None
        self._node_features = None
        self._num_nodes = None
    
    def build(
        self,
        segments: np.ndarray,
        superpixel_features: Optional[Dict[int, Dict]] = None,
        image: Optional[np.ndarray] = None
    ) -> Dict:
        """
        构建区域邻接图
        
        Args:
            segments: 超像素分割结果 [H, W]
            superpixel_features: 超像素特征字典
            image: 输入图像 [H, W, C]，用于计算颜色特征
        
        Returns:
            graph: 图结构字典
                - 'adjacency': 邻接矩阵 [N, N]，N为节点数
                - 'edge_index': PyG格式的边索引 [2, E]
                - 'edge_attr': 边属性/权重 [E]
                - 'node_features': 节点特征 [N, F]
                - 'num_nodes': 节点数
        """
        # 获取唯一超像素ID
        unique_segments = np.unique(segments)
        self._num_nodes = len(unique_segments)
        
        # 创建ID到索引的映射
        id_to_idx = {seg_id: idx for idx, seg_id in enumerate(unique_segments)}
        idx_to_id = {idx: seg_id for seg_id, idx in id_to_idx.items()}
        
        # 构建邻接关系
        adjacency = self._build_adjacency(segments, unique_segments, id_to_idx)
        
        # 计算边权重
        edge_index, edge_attr = self._compute_edge_weights(
            adjacency, superpixel_features, segments, image, id_to_idx, idx_to_id
        )
        
        # 提取节点特征
        node_features = self._extract_node_features(
            superpixel_features, segments, image, id_to_idx, idx_to_id
        )
        
        # 保存结果
        self._adjacency = adjacency
        self._edge_index = edge_index
        self._edge_attr = edge_attr
        self._node_features = node_features
        
        return {
            'adjacency': adjacency,
            'edge_index': edge_index,
            'edge_attr': edge_attr,
            'node_features': node_features,
            'num_nodes': self._num_nodes,
            'id_to_idx': id_to_idx,
            'idx_to_id': idx_to_id
        }
    
    def _build_adjacency(
        self,
        segments: np.ndarray,
        unique_segments: np.ndarray,
        id_to_idx: Dict[int, int]
    ) -> csr_matrix:
        """
        构建邻接矩阵
        
        Args:
            segments: 超像素分割结果
            unique_segments: 唯一超像素ID
            id_to_idx: ID到索引的映射
        
        Returns:
            adjacency: 稀疏邻接矩阵
        """
        num_nodes = self._num_nodes
        adjacency = lil_matrix((num_nodes, num_nodes), dtype=np.float32)
        
        # 定义邻域偏移
        if self.adjacency_type == '4_neighbor':
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        elif self.adjacency_type == '8_neighbor':
            offsets = [(-1, -1), (-1, 0), (-1, 1),
                      (0, -1),          (0, 1),
                      (1, -1),  (1, 0), (1, 1)]
        elif self.adjacency_type == 'morphological':
            # 使用形态学膨胀找到邻接
            return self._build_adjacency_morphological(segments, unique_segments, id_to_idx)
        else:
            offsets = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        
        # 遍历图像像素寻找邻接关系
        H, W = segments.shape
        
        for y in range(1, H - 1):
            for x in range(1, W - 1):
                current_seg = segments[y, x]
                
                for dy, dx in offsets:
                    neighbor_seg = segments[y + dy, x + dx]
                    
                    if current_seg != neighbor_seg:
                        # 不同超像素，添加边
                        idx1 = id_to_idx[current_seg]
                        idx2 = id_to_idx[neighbor_seg]
                        
                        # 标记邻接关系（后续计算权重）
                        adjacency[idx1, idx2] = 1.0
                        adjacency[idx2, idx1] = 1.0
        
        # 添加自环
        if self.include_self_loops:
            for i in range(num_nodes):
                adjacency[i, i] = 1.0
        
        return adjacency.tocsr()
    
    def _build_adjacency_morphological(
        self,
        segments: np.ndarray,
        unique_segments: np.ndarray,
        id_to_idx: Dict[int, int]
    ) -> csr_matrix:
        """
        使用形态学膨胀构建邻接矩阵
        """
        num_nodes = self._num_nodes
        adjacency = lil_matrix((num_nodes, num_nodes), dtype=np.float32)
        
        # 定义结构元素
        kernel = np.ones((3, 3), dtype=np.uint8)
        
        for seg_id in unique_segments:
            # 创建二值掩码
            mask = (segments == seg_id).astype(np.uint8)
            
            # 膨胀
            dilated = cv2.dilate(mask, kernel, iterations=1)
            
            # 找到膨胀后覆盖的其他超像素
            boundary = dilated - mask
            
            # 找到边界像素对应的超像素
            neighbor_segs = np.unique(segments[boundary > 0])
            
            # 添加邻接关系
            idx1 = id_to_idx[seg_id]
            
            for neighbor_seg in neighbor_segs:
                if neighbor_seg != seg_id:
                    idx2 = id_to_idx[neighbor_seg]
                    adjacency[idx1, idx2] = 1.0
        
        # 添加自环
        if self.include_self_loops:
            for i in range(num_nodes):
                adjacency[i, i] = 1.0
        
        return adjacency.tocsr()
    
    def _compute_edge_weights(
        self,
        adjacency: csr_matrix,
        superpixel_features: Optional[Dict[int, Dict]],
        segments: np.ndarray,
        image: Optional[np.ndarray],
        id_to_idx: Dict[int, int],
        idx_to_id: Dict[int, int]
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        计算边权重
        
        Returns:
            edge_index: [2, E]
            edge_attr: [E]
        """
        # 提取边索引
        rows, cols = adjacency.nonzero()
        edge_index = np.vstack([rows, cols])
        E = len(rows)
        
        # 计算边属性
        edge_attr = np.ones(E, dtype=np.float32)
        
        if self.edge_weight_type == 'binary':
            # 二值边
            edge_attr = np.ones(E, dtype=np.float32)
        elif self.edge_weight_type in ['color_similarity', 'combined']:
            # 颜色相似度
            if superpixel_features is not None:
                for e_idx in range(E):
                    idx1 = rows[e_idx]
                    idx2 = cols[e_idx]
                    
                    seg_id1 = idx_to_id[idx1]
                    seg_id2 = idx_to_id[idx2]
                    
                    feat1 = superpixel_features[seg_id1]
                    feat2 = superpixel_features[seg_id2]
                    
                    # 颜色相似度
                    color1 = feat1['mean_color']
                    color2 = feat2['mean_color']
                    color_dist = np.sum((color1 - color2) ** 2)
                    
                    if self.edge_weight_type == 'color_similarity':
                        # 高斯核
                        edge_attr[e_idx] = np.exp(-color_dist / (2 * self.sigma ** 2))
                    else:
                        # combined: 颜色 + 空间距离
                        centroid1 = feat1['centroid']
                        centroid2 = feat2['centroid']
                        spatial_dist = np.sum((centroid1 - centroid2) ** 2)
                        
                        # 综合权重
                        color_sim = np.exp(-color_dist / (2 * self.sigma ** 2))
                        spatial_sim = np.exp(-spatial_dist / (2 * (self.sigma * 10) ** 2))
                        edge_attr[e_idx] = color_sim * spatial_sim
        elif self.edge_weight_type == 'distance':
            # 空间距离
            if superpixel_features is not None:
                for e_idx in range(E):
                    idx1 = rows[e_idx]
                    idx2 = cols[e_idx]
                    
                    seg_id1 = idx_to_id[idx1]
                    seg_id2 = idx_to_id[idx2]
                    
                    feat1 = superpixel_features[seg_id1]
                    feat2 = superpixel_features[seg_id2]
                    
                    centroid1 = feat1['centroid']
                    centroid2 = feat2['centroid']
                    spatial_dist = np.sum((centroid1 - centroid2) ** 2)
                    
                    edge_attr[e_idx] = np.exp(-spatial_dist / (2 * self.sigma ** 2))
        
        return edge_index, edge_attr
    
    def _extract_node_features(
        self,
        superpixel_features: Optional[Dict[int, Dict]],
        segments: np.ndarray,
        image: Optional[np.ndarray],
        id_to_idx: Dict[int, int],
        idx_to_id: Dict[int, int]
    ) -> np.ndarray:
        """
        提取节点特征
        """
        num_nodes = self._num_nodes
        
        # 确定特征维度
        if superpixel_features is not None:
            # 使用超像素特征
            first_key = list(superpixel_features.keys())[0]
            first_feat = superpixel_features[first_key]
            
            # 拼接特征：颜色均值 + 颜色标准差 + 质心 + 面积
            mean_color_dim = len(first_feat['mean_color'])
            std_color_dim = len(first_feat['std_color'])
            centroid_dim = len(first_feat['centroid'])
            area_dim = 1
            
            total_dim = mean_color_dim + std_color_dim + centroid_dim + area_dim
            
            node_features = np.zeros((num_nodes, total_dim), dtype=np.float32)
            
            for idx in range(num_nodes):
                seg_id = idx_to_id[idx]
                feat = superpixel_features[seg_id]
                
                # 归一化特征
                node_features[idx, :mean_color_dim] = feat['mean_color']
                node_features[idx, mean_color_dim:mean_color_dim+std_color_dim] = feat['std_color']
                node_features[idx, mean_color_dim+std_color_dim:mean_color_dim+std_color_dim+centroid_dim] = feat['centroid'] / np.array([segments.shape[0], segments.shape[1]])
                node_features[idx, -1] = feat['area'] / (segments.shape[0] * segments.shape[1])
        else:
            # 默认特征：one-hot编码
            node_features = np.eye(num_nodes, dtype=np.float32)
        
        return node_features
    
    def get_networkx_graph(self) -> nx.Graph:
        """
        转换为NetworkX图（用于可视化和分析）
        """
        if self._adjacency is None:
            raise ValueError("需要先调用build()方法")
        
        G = nx.from_scipy_sparse_array(self._adjacency)
        
        # 添加节点特征
        if self._node_features is not None:
            for i in range(self._num_nodes):
                G.nodes[i]['feature'] = self._node_features[i]
        
        return G
    
    def visualize(
        self,
        segments: np.ndarray,
        image: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        show_node_labels: bool = False
    ):
        """
        可视化区域邻接图
        """
        import matplotlib.pyplot as plt
        
        G = self.get_networkx_graph()
        
        # 获取超像素质心作为节点位置
        # 这里简单使用网格布局，实际应该使用超像素质心
        pos = nx.spring_layout(G, k=0.5, iterations=50)
        
        # 计算节点大小（基于超像素面积）
        node_sizes = [300 for _ in range(self._num_nodes)]
        
        # 绘制图
        plt.figure(figsize=(12, 10))
        
        # 绘制边
        edges = G.edges()
        if self._edge_attr is not None:
            # 根据边权重调整边的颜色和宽度
            edge_colors = [self._edge_attr[i] for i, (u, v) in enumerate(edges)]
            nx.draw_networkx_edges(G, pos, edge_color=edge_colors, edge_cmap=plt.cm.viridis, alpha=0.7)
        else:
            nx.draw_networkx_edges(G, pos, alpha=0.5)
        
        # 绘制节点
        nx.draw_networkx_nodes(G, pos, node_size=node_sizes, node_color='lightblue', alpha=0.8)
        
        # 绘制标签
        if show_node_labels:
            nx.draw_networkx_labels(G, pos, font_size=8)
        
        plt.title('Region Adjacency Graph (RAG)')
        plt.axis('off')
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
        
        plt.close()


# 便捷函数
def build_rag(
    segments: np.ndarray,
    superpixel_features: Optional[Dict[int, Dict]] = None,
    image: Optional[np.ndarray] = None,
    adjacency_type: str = '8_neighbor',
    edge_weight_type: str = 'color_similarity'
) -> Dict:
    """
    便捷函数：构建区域邻接图
    
    Args:
        segments: 超像素分割结果
        superpixel_features: 超像素特征
        image: 输入图像
        adjacency_type: 邻接类型
        edge_weight_type: 边权重类型
    
    Returns:
        graph: 图结构字典
    """
    rag = RegionAdjacencyGraph(
        adjacency_type=adjacency_type,
        edge_weight_type=edge_weight_type
    )
    
    return rag.build(segments, superpixel_features, image)


def batch_build_rag(
    segmentations: np.ndarray,
    features_list: Optional[List[Dict]] = None,
    images: Optional[np.ndarray] = None,
    verbose: bool = True
) -> List[Dict]:
    """
    批量构建区域邻接图
    
    Args:
        segmentations: 分割结果批次 [B, H, W]
        features_list: 每个样本的超像素特征列表
        images: 输入图像批次 [B, H, W, C]
        verbose: 是否显示进度
    
    Returns:
        graphs: 图结构列表
    """
    batch_size = len(segmentations)
    graphs = []
    
    iterator = range(batch_size)
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="构建RAG")
    
    for i in iterator:
        segments = segmentations[i]
        features = features_list[i] if features_list is not None else None
        image = images[i] if images is not None else None
        
        graph = build_rag(segments, features, image)
        graphs.append(graph)
    
    return graphs


# 测试代码
if __name__ == "__main__":
    # 测试数据
    from slic_segmentation import SLICSuperpixel
    
    # 创建测试图像
    np.random.seed(42)
    test_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    
    # 执行SLIC分割
    print("执行SLIC超像素分割...")
    segmenter = SLICSuperpixel(n_segments=50, compactness=10.0)
    segments = segmenter.segment(test_image)
    print(f"超像素数量: {segmenter.get_num_superpixels()}")
    
    # 提取超像素特征
    print("\n提取超像素特征...")
    features = segmenter.get_superpixel_features(test_image)
    print(f"提取了 {len(features)} 个超像素的特征")
    
    # 构建区域邻接图
    print("\n构建区域邻接图...")
    
    # 测试不同配置
    configurations = [
        {'adjacency_type': '4_neighbor', 'edge_weight_type': 'binary'},
        {'adjacency_type': '8_neighbor', 'edge_weight_type': 'color_similarity'},
        {'adjacency_type': 'morphological', 'edge_weight_type': 'combined'}
    ]
    
    for config in configurations:
        print(f"\n配置: {config}")
        
        rag = RegionAdjacencyGraph(
            adjacency_type=config['adjacency_type'],
            edge_weight_type=config['edge_weight_type']
        )
        
        graph = rag.build(segments, features, test_image)
        
        print(f"  节点数: {graph['num_nodes']}")
        print(f"  边数: {graph['edge_index'].shape[1]}")
        print(f"  节点特征形状: {graph['node_features'].shape}")
        
        # 检查邻接矩阵
        adj = graph['adjacency']
        print(f"  邻接矩阵非零元素数: {adj.nnz}")
    
    print("\n测试完成!")
