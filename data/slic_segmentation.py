import numpy as np
import cv2
from skimage.segmentation import slic, felzenszwalb, quickshift
from skimage.segmentation import mark_boundaries
from skimage.color import rgb2gray
import matplotlib.pyplot as plt
from typing import Tuple, Dict, List, Optional
import torch


class SLICSuperpixel:
    """
    SLIC超像素分割器
    用于将遥感影像分割为超像素区域
    """
    
    def __init__(
        self,
        n_segments: int = 100,
        compactness: float = 10.0,
        max_iter: int = 10,
        sigma: float = 0.0,
        start_label: int = 0,
        convert2lab: bool = True
    ):
        """
        初始化SLIC超像素分割器
        
        Args:
            n_segments: 目标超像素数量
            compactness: 紧凑度参数，值越大超像素越规则
            max_iter: 最大迭代次数
            sigma: 高斯平滑标准差
            start_label: 起始标签
            convert2lab: 是否转换为LAB颜色空间
        """
        self.n_segments = n_segments
        self.compactness = compactness
        self.max_iter = max_iter
        self.sigma = sigma
        self.start_label = start_label
        self.convert2lab = convert2lab
        
        # 缓存分割结果
        self._segments = None
        self._num_superpixels = None
    
    def segment(self, image: np.ndarray) -> np.ndarray:
        """
        对图像进行SLIC超像素分割
        
        Args:
            image: 输入图像，形状为 [H, W, C]，取值范围 [0, 255] 或 [0, 1]
        
        Returns:
            segments: 分割结果，形状为 [H, W]，每个像素值表示所属超像素ID
        """
        # 确保图像是uint8类型
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        # 确保是3通道图像
        if len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        elif image.shape[2] > 3:
            # 多光谱影像，使用前3个通道或取平均
            image = image[:, :, :3]
        
        # 执行SLIC分割
        try:
            self._segments = slic(
                image,
                n_segments=self.n_segments,
                compactness=self.compactness,
                max_iter=self.max_iter,
                sigma=self.sigma,
                start_label=self.start_label,
                convert2lab=self.convert2lab
            )
        except Exception as e:
            print(f"SLIC分割出错: {e}，尝试使用默认参数")
            self._segments = slic(
                image,
                n_segments=self.n_segments,
                compactness=10.0,
                start_label=0
            )
        
        # 统计实际超像素数量
        self._num_superpixels = len(np.unique(self._segments))
        
        return self._segments
    
    def get_superpixel_features(
        self,
        image: np.ndarray,
        segments: Optional[np.ndarray] = None
    ) -> Dict[int, Dict]:
        """
        提取每个超像素的特征
        
        Args:
            image: 输入图像 [H, W, C]
            segments: 分割结果 [H, W]，可选
        
        Returns:
            features: 字典，键为超像素ID，值为特征字典
                - 'mean_color': 平均颜色 [C]
                - 'std_color': 颜色标准差 [C]
                - 'centroid': 质心坐标 [2]
                - 'area': 超像素面积（像素数）
                - 'pixels': 属于该超像素的像素坐标列表
        """
        if segments is None:
            segments = self._segments
        
        if segments is None:
            raise ValueError("需要先执行segment()方法或提供segments参数")
        
        # 确保图像是float类型
        if image.dtype == np.uint8:
            image = image.astype(np.float32) / 255.0
        
        features = {}
        unique_segments = np.unique(segments)
        
        for seg_id in unique_segments:
            # 获取当前超像素的掩码
            mask = (segments == seg_id)
            
            # 提取属于该超像素的像素
            pixels = np.where(mask)
            pixel_coords = np.stack([pixels[0], pixels[1]], axis=1)
            
            # 提取颜色特征
            pixel_colors = image[mask]
            
            # 计算特征
            mean_color = np.mean(pixel_colors, axis=0)
            std_color = np.std(pixel_colors, axis=0) if len(pixel_colors) > 1 else np.zeros_like(mean_color)
            centroid = np.mean(pixel_coords, axis=0)
            area = len(pixel_coords)
            
            features[seg_id] = {
                'mean_color': mean_color,
                'std_color': std_color,
                'centroid': centroid,
                'area': area,
                'pixels': pixel_coords,
                'mask': mask
            }
        
        return features
    
    def visualize(
        self,
        image: np.ndarray,
        segments: Optional[np.ndarray] = None,
        save_path: Optional[str] = None,
        show_centroids: bool = True
    ) -> np.ndarray:
        """
        可视化超像素分割结果
        
        Args:
            image: 输入图像
            segments: 分割结果
            save_path: 保存路径
            show_centroids: 是否显示质心
        
        Returns:
            可视化图像
        """
        if segments is None:
            segments = self._segments
        
        if segments is None:
            raise ValueError("需要先执行segment()方法或提供segments参数")
        
        # 确保图像是uint8
        if image.dtype != np.uint8:
            if image.max() <= 1.0:
                image = (image * 255).astype(np.uint8)
            else:
                image = image.astype(np.uint8)
        
        # 绘制边界
        vis_image = mark_boundaries(image, segments)
        
        # 显示质心
        if show_centroids:
            features = self.get_superpixel_features(image, segments)
            for seg_id, feat in features.items():
                centroid = feat['centroid'].astype(int)
                cv2.circle(vis_image, (centroid[1], centroid[0]), 2, (255, 0, 0), -1)
        
        # 保存
        if save_path:
            plt.imsave(save_path, vis_image)
        
        return vis_image
    
    def get_num_superpixels(self) -> int:
        """获取实际超像素数量"""
        return self._num_superpixels if self._num_superpixels is not None else 0


class MultiScaleSuperpixel:
    """
    多尺度超像素分割
    使用不同参数生成多个尺度的超像素
    """
    
    def __init__(
        self,
        scales: List[Dict] = None
    ):
        """
        初始化多尺度超像素分割器
        
        Args:
            scales: 尺度配置列表，每个元素是包含n_segments和compactness的字典
        """
        if scales is None:
            self.scales = [
                {'n_segments': 50, 'compactness': 5.0},
                {'n_segments': 100, 'compactness': 10.0},
                {'n_segments': 200, 'compactness': 20.0}
            ]
        else:
            self.scales = scales
        
        self.segmenters = [
            SLICSuperpixel(**scale) for scale in self.scales
        ]
        
        self._segmentations = None
    
    def segment(self, image: np.ndarray) -> List[np.ndarray]:
        """
        多尺度分割
        
        Args:
            image: 输入图像
        
        Returns:
            segmentations: 各尺度的分割结果列表
        """
        self._segmentations = []
        
        for segmenter in self.segmenters:
            segments = segmenter.segment(image)
            self._segmentations.append(segments)
        
        return self._segmentations
    
    def get_segmentations(self) -> List[np.ndarray]:
        """获取所有尺度的分割结果"""
        return self._segmentations


# 辅助函数
def slic_segment_image(
    image: np.ndarray,
    n_segments: int = 100,
    compactness: float = 10.0
) -> Tuple[np.ndarray, int]:
    """
    对单张图像执行SLIC分割的便捷函数
    
    Args:
        image: 输入图像
        n_segments: 目标超像素数量
        compactness: 紧凑度
    
    Returns:
        segments: 分割结果
        num_superpixels: 实际超像素数量
    """
    segmenter = SLICSuperpixel(
        n_segments=n_segments,
        compactness=compactness
    )
    segments = segmenter.segment(image)
    num_superpixels = segmenter.get_num_superpixels()
    
    return segments, num_superpixels


def batch_slic_segment(
    images: np.ndarray,
    n_segments: int = 100,
    compactness: float = 10.0,
    verbose: bool = True
) -> np.ndarray:
    """
    批量执行SLIC分割
    
    Args:
        images: 输入图像批次 [B, H, W, C]
        n_segments: 目标超像素数量
        compactness: 紧凑度
        verbose: 是否显示进度
    
    Returns:
        segmentations: 分割结果 [B, H, W]
    """
    batch_size = images.shape[0]
    segmentations = []
    
    iterator = range(batch_size)
    if verbose:
        from tqdm import tqdm
        iterator = tqdm(iterator, desc="SLIC分割")
    
    for i in iterator:
        segments, _ = slic_segment_image(
            images[i],
            n_segments=n_segments,
            compactness=compactness
        )
        segmentations.append(segments)
    
    return np.array(segmentations)


# 测试代码
if __name__ == "__main__":
    # 创建测试图像
    np.random.seed(42)
    test_image = np.random.randint(0, 256, (256, 256, 3), dtype=np.uint8)
    
    # 测试SLIC超像素分割
    print("测试SLIC超像素分割...")
    segmenter = SLICSuperpixel(n_segments=50, compactness=10.0)
    segments = segmenter.segment(test_image)
    
    print(f"目标超像素数量: 50")
    print(f"实际超像素数量: {segmenter.get_num_superpixels()}")
    print(f"分割结果形状: {segments.shape}")
    
    # 测试特征提取
    print("\n测试超像素特征提取...")
    features = segmenter.get_superpixel_features(test_image)
    print(f"提取了 {len(features)} 个超像素的特征")
    
    if features:
        first_key = list(features.keys())[0]
        print(f"第一个超像素特征:")
        for key, value in features[first_key].items():
            if isinstance(value, np.ndarray):
                print(f"  {key}: shape={value.shape}")
            else:
                print(f"  {key}: {value}")
    
    # 测试多尺度分割
    print("\n测试多尺度超像素分割...")
    multi_segmenter = MultiScaleSuperpixel()
    segmentations = multi_segmenter.segment(test_image)
    print(f"多尺度分割结果数量: {len(segmentations)}")
    for i, seg in enumerate(segmentations):
        print(f"  尺度 {i+1}: 超像素数量 = {len(np.unique(seg))}")
    
    print("\n测试完成!")
