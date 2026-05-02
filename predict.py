import os
import sys
import argparse
import torch
import torch.nn.functional as F
from PIL import Image
import numpy as np
import json
import matplotlib.pyplot as plt

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import Config
from data.transforms import get_transform, denormalize
from models.resnet import build_model

class ImagePredictor:
    """图像预测器"""
    
    def __init__(self, model, device, class_names, transform):
        """
        初始化预测器
        
        Args:
            model: 训练好的模型
            device: 设备
            class_names: 类别名称列表
            transform: 图像变换
        """
        self.model = model
        self.device = device
        self.class_names = class_names
        self.transform = transform
        
        # 设置模型为评估模式
        self.model.eval()
    
    def predict(self, image_path, top_k=5):
        """
        预测单张图像
        
        Args:
            image_path: 图像路径
            top_k: 返回前k个预测结果
        
        Returns:
            预测结果字典
        """
        # 加载图像
        image = Image.open(image_path).convert('RGB')
        
        # 应用变换
        image_tensor = self.transform(image).unsqueeze(0)
        image_tensor = image_tensor.to(self.device)
        
        # 预测
        with torch.no_grad():
            outputs = self.model(image_tensor)
            probs = F.softmax(outputs, dim=1)
            
            # 获取top-k预测
            top_probs, top_indices = probs.topk(top_k, dim=1)
        
        # 转换为Python列表
        top_probs = top_probs[0].cpu().numpy()
        top_indices = top_indices[0].cpu().numpy()
        
        # 构建结果
        results = {
            'image_path': image_path,
            'predictions': []
        }
        
        for i in range(len(top_probs)):
            idx = top_indices[i]
            results['predictions'].append({
                'class': self.class_names[idx],
                'class_id': int(idx),
                'probability': float(top_probs[i]),
                'percentage': f"{top_probs[i] * 100:.2f}%"
            })
        
        # 最可能的预测
        results['top_prediction'] = results['predictions'][0]
        
        return results, image
    
    def predict_batch(self, image_paths, top_k=5):
        """
        批量预测
        
        Args:
            image_paths: 图像路径列表
            top_k: 返回前k个预测结果
        
        Returns:
            预测结果列表
        """
        all_results = []
        
        for image_path in image_paths:
            try:
                results, _ = self.predict(image_path, top_k)
                all_results.append(results)
            except Exception as e:
                print(f"预测图像 {image_path} 时出错: {e}")
                all_results.append({
                    'image_path': image_path,
                    'error': str(e)
                })
        
        return all_results
    
    def visualize_prediction(self, image, results, save_path=None):
        """
        可视化预测结果
        
        Args:
            image: PIL Image对象
            results: 预测结果
            save_path: 保存路径
        """
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 显示图像
        ax1.imshow(image)
        ax1.axis('off')
        ax1.set_title('Input Image')
        
        # 显示预测概率
        classes = [p['class'] for p in results['predictions']]
        probabilities = [p['probability'] for p in results['predictions']]
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(classes)))
        
        bars = ax2.barh(classes, probabilities, color=colors)
        ax2.set_xlim(0, 1)
        ax2.set_xlabel('Probability')
        ax2.set_title('Prediction Results')
        
        # 在条形图上添加概率值
        for bar, prob in zip(bars, probabilities):
            width = bar.get_width()
            ax2.text(
                width + 0.01,
                bar.get_y() + bar.get_height() / 2,
                f"{prob * 100:.2f}%",
                va='center'
            )
        
        # 添加最可能的预测标题
        top_pred = results['top_prediction']
        fig.suptitle(
            f"Top Prediction: {top_pred['class']} ({top_pred['percentage']})",
            fontsize=14,
            fontweight='bold'
        )
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"可视化结果已保存到: {save_path}")
        else:
            plt.show()
        
        plt.close()

def load_model(checkpoint_path, device):
    """
    加载训练好的模型
    
    Args:
        checkpoint_path: 检查点路径
        device: 设备
    
    Returns:
        模型、配置和类别名称
    """
    print(f"加载模型检查点: {checkpoint_path}")
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    # 获取配置
    if 'config' in checkpoint:
        config = checkpoint['config']
    else:
        config = Config
    
    # 优先使用检查点中保存的类别名称
    class_names = checkpoint.get('class_names', None)
    
    if class_names is None:
        # 如果检查点中没有保存类别名称，则使用配置中的类别
        if hasattr(config, 'CLASSES'):
            class_names = config.CLASSES
        else:
            class_names = ['建筑物', '农田', '水体', '林地', '草地', '道路', '裸地']
        print(f"警告: 检查点中未保存类别名称，使用默认类别: {class_names}")
    else:
        print(f"从检查点加载类别名称: {class_names}")
    
    # 构建模型
    model = build_model(
        num_classes=len(class_names),
        pretrained=False,
        freeze_backbone=False,
        dropout_rate=config.DROPOUT_RATE if hasattr(config, 'DROPOUT_RATE') else 0.5,
        num_channels=config.NUM_CHANNELS if hasattr(config, 'NUM_CHANNELS') else 3
    )
    
    # 加载权重
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()
    
    print(f"模型加载成功！")
    
    return model, config, class_names

def get_image_paths(input_path):
    """
    获取图像路径列表
    
    Args:
        input_path: 输入路径（可以是文件或目录）
    
    Returns:
        图像路径列表
    """
    image_extensions = ('.png', '.jpg', '.jpeg', '.tif', '.tiff', '.bmp')
    
    if os.path.isfile(input_path):
        # 单个文件
        if input_path.lower().endswith(image_extensions):
            return [input_path]
        else:
            raise ValueError(f"不支持的文件格式: {input_path}")
    elif os.path.isdir(input_path):
        # 目录
        image_paths = []
        for filename in os.listdir(input_path):
            if filename.lower().endswith(image_extensions):
                image_paths.append(os.path.join(input_path, filename))
        
        if len(image_paths) == 0:
            raise ValueError(f"目录中没有找到图像文件: {input_path}")
        
        return sorted(image_paths)
    else:
        raise ValueError(f"路径不存在: {input_path}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='使用训练好的模型进行图像预测')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--input', type=str, required=True, help='输入图像路径或目录')
    parser.add_argument('--output', type=str, default=None, help='输出结果目录')
    parser.add_argument('--top_k', type=int, default=5, help='返回前k个预测结果')
    parser.add_argument('--visualize', action='store_true', help='是否可视化预测结果')
    parser.add_argument('--gpu', type=int, default=0, help='GPU设备ID')
    args = parser.parse_args()
    
    # 设置设备
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        print(f"使用GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    
    # 加载模型
    model, config, class_names = load_model(args.checkpoint, device)
    
    # 获取图像路径
    image_paths = get_image_paths(args.input)
    print(f"\n找到 {len(image_paths)} 张图像")
    
    # 准备图像变换
    transform = get_transform(
        image_size=config.IMAGE_SIZE if hasattr(config, 'IMAGE_SIZE') else 224,
        is_train=False,
        use_augmentation=False,
        use_albumentations=False
    )
    
    # 创建预测器
    predictor = ImagePredictor(
        model=model,
        device=device,
        class_names=class_names,
        transform=transform
    )
    
    # 设置输出目录
    if args.output:
        os.makedirs(args.output, exist_ok=True)
    
    # 执行预测
    print("\n开始预测...")
    all_results = []
    
    for i, image_path in enumerate(image_paths):
        print(f"[{i+1}/{len(image_paths)}] 预测: {image_path}")
        
        try:
            results, image = predictor.predict(image_path, top_k=args.top_k)
            all_results.append(results)
            
            # 打印结果
            top_pred = results['top_prediction']
            print(f"  预测结果: {top_pred['class']} ({top_pred['percentage']})")
            
            # 可视化
            if args.visualize:
                if args.output:
                    save_name = os.path.splitext(os.path.basename(image_path))[0] + '_pred.png'
                    save_path = os.path.join(args.output, save_name)
                    predictor.visualize_prediction(image, results, save_path=save_path)
                else:
                    predictor.visualize_prediction(image, results)
        
        except Exception as e:
            print(f"  错误: {e}")
            all_results.append({
                'image_path': image_path,
                'error': str(e)
            })
    
    # 保存结果
    if args.output:
        results_path = os.path.join(args.output, 'prediction_results.json')
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=4)
        print(f"\n预测结果已保存到: {results_path}")
    
    print("\n预测完成！")
    
    # 打印统计信息
    successful = [r for r in all_results if 'error' not in r]
    print(f"成功预测: {len(successful)}/{len(all_results)} 张图像")
    
    if len(successful) > 0:
        # 统计每个类别的预测数量
        from collections import Counter
        class_counts = Counter([r['top_prediction']['class'] for r in successful])
        print("\n预测类别分布:")
        for class_name, count in class_counts.most_common():
            print(f"  {class_name}: {count} 张")

if __name__ == "__main__":
    main()
