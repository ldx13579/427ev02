import os
import sys
import argparse
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import numpy as np
from tqdm import tqdm
import matplotlib.pyplot as plt
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    cohen_kappa_score
)
import seaborn as sns
import json

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import Config
from data.dataset import RemoteSensingDataset, get_data_loader
from data.transforms import get_transform
from models.resnet import build_model

class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, model, test_loader, device, class_names):
        """
        初始化评估器
        
        Args:
            model: 模型
            test_loader: 测试数据加载器
            device: 设备
            class_names: 类别名称列表
        """
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.class_names = class_names
        
        # 存储预测结果
        self.all_preds = []
        self.all_labels = []
        self.all_probs = []
    
    def evaluate(self):
        """
        执行评估
        
        Returns:
            评估结果字典
        """
        self.model.eval()
        
        print("开始评估...")
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="评估进度"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                outputs = self.model(images)
                
                # 获取概率
                probs = torch.softmax(outputs, dim=1)
                
                # 获取预测
                _, preds = outputs.max(1)
                
                # 保存结果
                self.all_preds.extend(preds.cpu().numpy())
                self.all_labels.extend(labels.cpu().numpy())
                self.all_probs.extend(probs.cpu().numpy())
        
        # 转换为numpy数组
        self.all_preds = np.array(self.all_preds)
        self.all_labels = np.array(self.all_labels)
        self.all_probs = np.array(self.all_probs)
        
        # 计算评估指标
        metrics = self._calculate_metrics()
        
        return metrics
    
    def _calculate_metrics(self):
        """
        计算评估指标
        
        Returns:
            指标字典
        """
        metrics = {}
        
        # 整体指标
        metrics['accuracy'] = accuracy_score(self.all_labels, self.all_preds)
        metrics['precision_macro'] = precision_score(self.all_labels, self.all_preds, average='macro')
        metrics['recall_macro'] = recall_score(self.all_labels, self.all_preds, average='macro')
        metrics['f1_macro'] = f1_score(self.all_labels, self.all_preds, average='macro')
        metrics['kappa'] = cohen_kappa_score(self.all_labels, self.all_preds)
        
        # 加权指标
        metrics['precision_weighted'] = precision_score(self.all_labels, self.all_preds, average='weighted')
        metrics['recall_weighted'] = recall_score(self.all_labels, self.all_preds, average='weighted')
        metrics['f1_weighted'] = f1_score(self.all_labels, self.all_preds, average='weighted')
        
        # 每个类别的指标
        class_report = classification_report(
            self.all_labels, 
            self.all_preds, 
            target_names=self.class_names,
            output_dict=True
        )
        metrics['class_report'] = class_report
        
        # 混淆矩阵
        metrics['confusion_matrix'] = confusion_matrix(self.all_labels, self.all_preds)
        
        return metrics
    
    def print_metrics(self, metrics):
        """
        打印评估指标
        
        Args:
            metrics: 指标字典
        """
        print("\n" + "=" * 50)
        print("评估结果")
        print("=" * 50)
        
        print("\n整体指标:")
        print(f"准确率 (Accuracy): {metrics['accuracy']:.4f} ({metrics['accuracy']*100:.2f}%)")
        print(f"精确率 (Precision - Macro): {metrics['precision_macro']:.4f}")
        print(f"召回率 (Recall - Macro): {metrics['recall_macro']:.4f}")
        print(f"F1分数 (F1-Score - Macro): {metrics['f1_macro']:.4f}")
        print(f"Kappa系数: {metrics['kappa']:.4f}")
        
        print("\n加权指标:")
        print(f"精确率 (Precision - Weighted): {metrics['precision_weighted']:.4f}")
        print(f"召回率 (Recall - Weighted): {metrics['recall_weighted']:.4f}")
        print(f"F1分数 (F1-Score - Weighted): {metrics['f1_weighted']:.4f}")
        
        print("\n每个类别的详细指标:")
        print("-" * 50)
        for class_name, class_metrics in metrics['class_report'].items():
            if class_name not in ['accuracy', 'macro avg', 'weighted avg']:
                print(f"\n类别: {class_name}")
                print(f"  精确率: {class_metrics['precision']:.4f}")
                print(f"  召回率: {class_metrics['recall']:.4f}")
                print(f"  F1分数: {class_metrics['f1-score']:.4f}")
                print(f"  样本数量: {class_metrics['support']}")
        
        print("\n混淆矩阵:")
        print(metrics['confusion_matrix'])
        print("=" * 50)
    
    def plot_confusion_matrix(self, save_path=None, normalize=True, show_plot=False):
        """
        绘制混淆矩阵
        
        Args:
            save_path: 保存路径
            normalize: 是否归一化
            show_plot: 是否显示弹窗（默认False，禁止弹窗）
        """
        cm = confusion_matrix(self.all_labels, self.all_preds)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2f'
            title = 'Normalized Confusion Matrix'
        else:
            fmt = 'd'
            title = 'Confusion Matrix'
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(
            cm, 
            annot=True, 
            fmt=fmt, 
            cmap='Blues',
            xticklabels=self.class_names,
            yticklabels=self.class_names
        )
        plt.title(title)
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"混淆矩阵已保存到: {save_path}")
        
        # 只有当 show_plot 为 True 时才显示弹窗
        if show_plot:
            plt.show()
        
        plt.close()
    
    def save_results(self, metrics, save_dir):
        """
        保存评估结果
        
        Args:
            metrics: 指标字典
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        # 保存JSON格式的指标
        # 转换numpy类型为Python原生类型
        def convert_to_native(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.generic):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_to_native(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_native(item) for item in obj]
            return obj
        
        metrics_serializable = convert_to_native(metrics)
        
        metrics_path = os.path.join(save_dir, 'evaluation_metrics.json')
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_serializable, f, ensure_ascii=False, indent=4)
        print(f"评估指标已保存到: {metrics_path}")
        
        # 只保存一次归一化版本的混淆矩阵
        cm_path = os.path.join(save_dir, 'confusion_matrix.png')
        self.plot_confusion_matrix(save_path=cm_path, normalize=True, show_plot=False)
        
        # 保存预测结果
        results_path = os.path.join(save_dir, 'prediction_results.npz')
        np.savez(
            results_path,
            labels=self.all_labels,
            predictions=self.all_preds,
            probabilities=self.all_probs
        )
        print(f"预测结果已保存到: {results_path}")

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
    
    print(f"模型加载成功！最佳验证准确率: {checkpoint.get('best_val_acc', 'N/A')}")
    
    return model, config, class_names

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='评估训练好的模型')
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--test_dir', type=str, default=None, help='测试数据目录')
    parser.add_argument('--save_dir', type=str, default=None, help='结果保存目录')
    parser.add_argument('--gpu', type=int, default=0, help='GPU设备ID')
    parser.add_argument('--batch_size', type=int, default=32, help='批次大小')
    args = parser.parse_args()
    
    # 设置设备
    if torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        print(f"使用GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    
    # 加载模型（优先使用检查点中保存的类别名称）
    model, config, class_names_from_checkpoint = load_model(args.checkpoint, device)
    
    # 设置测试数据目录
    if args.test_dir is None:
        test_dir = config.TEST_DIR
    else:
        test_dir = args.test_dir
    
    if not os.path.exists(test_dir):
        raise ValueError(f"测试数据目录不存在: {test_dir}")
    
    # 设置保存目录
    if args.save_dir is None:
        save_dir = os.path.join(config.SAVE_DIR, 'evaluation')
    else:
        save_dir = args.save_dir
    
    # 准备测试数据
    print(f"\n准备测试数据: {test_dir}")
    
    test_transform = get_transform(
        image_size=config.IMAGE_SIZE if hasattr(config, 'IMAGE_SIZE') else 224,
        is_train=False,
        use_augmentation=False,
        use_albumentations=False
    )
    
    test_dataset = RemoteSensingDataset(
        root_dir=test_dir,
        transform=test_transform,
        is_train=False,
        num_channels=config.NUM_CHANNELS if hasattr(config, 'NUM_CHANNELS') else 3
    )
    
    test_loader = get_data_loader(
        test_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 优先使用从检查点加载的类别名称
    class_names = class_names_from_checkpoint
    print(f"使用的类别名称: {class_names}")
    
    # 创建评估器
    evaluator = ModelEvaluator(
        model=model,
        test_loader=test_loader,
        device=device,
        class_names=class_names
    )
    
    # 执行评估
    metrics = evaluator.evaluate()
    
    # 打印结果
    evaluator.print_metrics(metrics)
    
    # 保存结果
    evaluator.save_results(metrics, save_dir)
    
    print(f"\n评估完成！结果已保存到: {save_dir}")

if __name__ == "__main__":
    main()
