import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
import numpy as np
from tqdm import tqdm
import time
import json
import csv
from datetime import datetime
from collections import defaultdict
from torch.utils.data import DataLoader, Subset
import random

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import (
    Config, 
    DynamicConfig, 
    SpectralConfig,
    MODEL_CONFIGS
)
from data.dataset import RemoteSensingDataset, get_data_loader
from data.transforms import get_transform
from models.resnet import build_model
from models.dynamic_resnet import build_dynamic_model


def set_seed(seed):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def create_few_shot_dataset(dataset, shots_per_class=5, seed=42):
    """
    创建少样本数据集
    
    Args:
        dataset: 原始数据集
        shots_per_class: 每类样本数
        seed: 随机种子
    
    Returns:
        少样本子集
    """
    set_seed(seed)
    
    # 按类别分组
    class_indices = defaultdict(list)
    for idx, label in enumerate(dataset.labels):
        class_indices[label].append(idx)
    
    # 每类随机选择 shots_per_class 个样本
    selected_indices = []
    for label, indices in class_indices.items():
        if len(indices) >= shots_per_class:
            selected = random.sample(indices, shots_per_class)
        else:
            # 如果样本不足，使用全部
            selected = indices
        selected_indices.extend(selected)
    
    print(f"少样本设置: 每类 {shots_per_class} 个样本")
    print(f"总样本数: {len(selected_indices)} (原始: {len(dataset)})")
    
    return Subset(dataset, selected_indices)


class ModelEvaluator:
    """模型评估器"""
    
    def __init__(self, model, test_loader, device, model_type='baseline'):
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.model_type = model_type
        
        # 统计信息
        self.all_preds = []
        self.all_labels = []
        self.inference_time = 0.0
        
        # 动态模型特定统计
        self.skip_rates = []
    
    def evaluate(self, hard=True):
        """执行评估"""
        self.model.eval()
        self.all_preds = []
        self.all_labels = []
        
        # 重置动态统计
        if hasattr(self.model, 'reset_dynamic_stats'):
            self.model.reset_dynamic_stats()
        
        start_time = time.time()
        
        with torch.no_grad():
            for images, labels in tqdm(self.test_loader, desc="评估"):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                if self.model_type in ['dynamic', 'dynamic_spectral']:
                    outputs = self.model(images, hard=hard)
                else:
                    outputs = self.model(images)
                
                _, preds = outputs.max(1)
                
                self.all_preds.extend(preds.cpu().numpy())
                self.all_labels.extend(labels.cpu().numpy())
        
        self.inference_time = time.time() - start_time
        
        # 计算跳过率
        if hasattr(self.model, 'get_dynamic_stats'):
            stats = self.model.get_dynamic_stats()
            if stats:
                total_skip = sum(s['skip_count'] for s in stats)
                total_exec = sum(s['total_count'] for s in stats)
                if total_exec > 0:
                    self.skip_rates = [total_skip / total_exec]
        
        return self._calculate_metrics()
    
    def _calculate_metrics(self):
        """计算指标"""
        from sklearn.metrics import (
            accuracy_score,
            precision_score,
            recall_score,
            f1_score,
            cohen_kappa_score
        )
        
        y_true = np.array(self.all_labels)
        y_pred = np.array(self.all_preds)
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision_macro': precision_score(y_true, y_pred, average='macro', zero_division=0),
            'recall_macro': recall_score(y_true, y_pred, average='macro', zero_division=0),
            'f1_macro': f1_score(y_true, y_pred, average='macro', zero_division=0),
            'precision_weighted': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall_weighted': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_weighted': f1_score(y_true, y_pred, average='weighted', zero_division=0),
            'kappa': cohen_kappa_score(y_true, y_pred),
            'inference_time': self.inference_time,
            'num_samples': len(y_true)
        }
        
        # 动态模型特定指标
        if self.skip_rates:
            metrics['avg_skip_rate'] = np.mean(self.skip_rates)
        
        return metrics


def count_model_parameters(model):
    """统计模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    # 分类统计
    backbone_params = 0
    classifier_params = 0
    dynamic_params = 0  # 路由网络和谱注意力
    
    for name, param in model.named_parameters():
        if 'classifier' in name or 'fc' in name:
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


def train_model(
    model_type,
    train_loader,
    val_loader,
    num_classes,
    num_channels,
    config,
    device,
    num_epochs=50,
    patience=10,
    verbose=True
):
    """
    训练单个模型
    
    Args:
        model_type: 模型类型
        train_loader: 训练数据加载器
        val_loader: 验证数据加载器
        num_classes: 类别数
        num_channels: 输入通道数
        config: 配置
        device: 设备
        num_epochs: 训练轮数
        patience: 早停容忍度
        verbose: 是否打印详细信息
    
    Returns:
        训练好的模型、训练历史、最佳验证准确率
    """
    # 创建模型
    if verbose:
        print(f"\n{'='*50}")
        print(f"训练模型: {model_type}")
        print(f"{'='*50}")
    
    if model_type == 'baseline':
        model = build_model(
            num_classes=num_classes,
            pretrained=config.USE_PRETRAINED,
            freeze_backbone=config.FREEZE_BACKBONE,
            dropout_rate=config.DROPOUT_RATE,
            num_channels=num_channels
        )
    else:
        model_config = MODEL_CONFIGS.get(model_type, MODEL_CONFIGS['dynamic'])
        model = build_dynamic_model(
            num_classes=num_classes,
            pretrained=config.USE_PRETRAINED,
            freeze_backbone=config.FREEZE_BACKBONE,
            dropout_rate=config.DROPOUT_RATE,
            num_channels=num_channels,
            use_dynamic_depth=model_config['use_dynamic_depth'],
            use_spectral_attention=model_config['use_spectral_attention'],
            spectral_attention_on_input=getattr(config, 'SPECTRAL_ATTENTION_ON_INPUT', True)
        )
    
    model = model.to(device)
    
    # 统计参数量
    param_stats = count_model_parameters(model)
    if verbose:
        print(f"参数量统计:")
        for key, value in param_stats.items():
            print(f"  {key}: {value:,}")
    
    # 优化器
    if hasattr(model, 'get_param_groups'):
        # 动态模型有特殊的参数分组
        param_groups = model.get_param_groups(
            lr_backbone=getattr(config, 'LR_BACKBONE', 1e-5),
            lr_classifier=getattr(config, 'LR_CLASSIFIER', 1e-4),
            lr_dynamic=getattr(config, 'LR_DYNAMIC', 1e-4)
        )
    else:
        # 普通模型：手动分离骨干网络和分类头参数，包成列表
        backbone_params = []
        classifier_params = []
        
        for name, param in model.named_parameters():
            if 'classifier' in name or 'fc' in name:
                classifier_params.append(param)
            else:
                backbone_params.append(param)
        
        # 创建参数组列表，确保调度器能正确获取学习率
        param_groups = []
        
        if backbone_params:
            param_groups.append({
                'params': backbone_params,
                'lr': getattr(config, 'LR_BACKBONE', config.LEARNING_RATE * 0.1)
            })
        
        if classifier_params:
            param_groups.append({
                'params': classifier_params,
                'lr': getattr(config, 'LR_CLASSIFIER', config.LEARNING_RATE)
            })
        
        # 如果没有找到明显的分组，使用全部参数
        if not param_groups:
            param_groups = [{'params': list(model.parameters()), 'lr': config.LEARNING_RATE}]
        
        if verbose:
            print(f"普通模型参数分组: 骨干网络 {len(backbone_params)} 个参数组, 分类头 {len(classifier_params)} 个参数组")
    
    optimizer = optim.AdamW(
        param_groups,
        lr=config.LEARNING_RATE,
        weight_decay=config.L2_REGULARIZATION
    )
    
    # 损失函数
    criterion = nn.CrossEntropyLoss()
    
    # 学习率调度器
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode='max',
        factor=0.5,
        patience=5,
        verbose=verbose,
        min_lr=1e-7
    )
    
    # 训练历史
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }
    
    best_val_acc = 0.0
    best_model_state = None
    epochs_no_improve = 0
    
    # 温度调度器（动态模型）
    temp_scheduler = None
    if model_type in ['dynamic', 'dynamic_spectral']:
        from train_dynamic import TemperatureScheduler
        temp_scheduler = TemperatureScheduler(
            init_temp=getattr(config, 'GUMBEL_TEMPERATURE', 1.0),
            min_temp=getattr(config, 'GUMBEL_MIN_TEMPERATURE', 0.3),
            decay_rate=getattr(config, 'TEMPERATURE_ANNEAL_RATE', 0.95)
        )
    
    # 训练循环
    for epoch in range(num_epochs):
        # 更新温度
        if temp_scheduler is not None:
            current_temp = temp_scheduler.step()
        
        # 训练
        model.train()
        train_loss = 0.0
        train_correct = 0
        train_total = 0
        
        if hasattr(model, 'reset_dynamic_stats'):
            model.reset_dynamic_stats()
        
        pbar = tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}", disable=not verbose)
        
        for images, labels in pbar:
            images = images.to(device)
            labels = labels.to(device)
            
            optimizer.zero_grad()
            
            # 前向传播
            if model_type in ['dynamic', 'dynamic_spectral']:
                outputs = model(images, hard=True)
            else:
                outputs = model(images)
            
            loss = criterion(outputs, labels)
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            train_loss += loss.item()
            _, predicted = outputs.max(1)
            train_total += labels.size(0)
            train_correct += predicted.eq(labels).sum().item()
            
            if verbose:
                pbar.set_postfix({
                    'loss': f'{train_loss/(pbar.n+1):.4f}',
                    'acc': f'{100.*train_correct/train_total:.2f}%'
                })
        
        # 计算平均训练指标
        avg_train_loss = train_loss / len(train_loader)
        avg_train_acc = 100. * train_correct / train_total
        
        # 验证
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.to(device)
                
                if model_type in ['dynamic', 'dynamic_spectral']:
                    outputs = model(images, hard=True)
                else:
                    outputs = model(images)
                
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                
                _, predicted = outputs.max(1)
                val_total += labels.size(0)
                val_correct += predicted.eq(labels).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        avg_val_acc = 100. * val_correct / val_total
        
        # 记录历史
        history['train_loss'].append(avg_train_loss)
        history['train_acc'].append(avg_train_acc)
        history['val_loss'].append(avg_val_loss)
        history['val_acc'].append(avg_val_acc)
        
        # 更新学习率
        scheduler.step(avg_val_acc)
        
        # 检查是否是最佳模型
        if avg_val_acc > best_val_acc:
            best_val_acc = avg_val_acc
            best_model_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
            
            if verbose:
                print(f"\n新的最佳验证准确率: {best_val_acc:.2f}%")
        else:
            epochs_no_improve += 1
        
        # 打印
        if verbose:
            print(f"\nEpoch {epoch+1}/{num_epochs}")
            print(f"训练 - 损失: {avg_train_loss:.4f}, 准确率: {avg_train_acc:.2f}%")
            print(f"验证 - 损失: {avg_val_loss:.4f}, 准确率: {avg_val_acc:.2f}%")
            print(f"最佳验证准确率: {best_val_acc:.2f}%")
            print("-" * 50)
        
        # 早停
        if epochs_no_improve >= patience:
            if verbose:
                print(f"早停触发，已连续 {patience} 个epoch没有改善")
            break
    
    # 加载最佳模型
    if best_model_state is not None:
        model.load_state_dict(best_model_state)
    
    return model, history, best_val_acc, param_stats


def run_comparison_experiment(
    shots_list=[1, 5, 10, 20],
    model_types=['baseline', 'dynamic', 'spectral', 'dynamic_spectral'],
    num_runs=3,
    save_dir='./comparison_results'
):
    """
    运行对比实验
    
    Args:
        shots_list: 每类样本数列表
        model_types: 模型类型列表
        num_runs: 每种设置的运行次数
        save_dir: 结果保存目录
    """
    set_seed(Config.SEED)
    
    # 设置设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")
    
    # 创建保存目录
    os.makedirs(save_dir, exist_ok=True)
    
    # 准备数据
    print("\n准备数据...")
    
    train_transform = get_transform(
        image_size=Config.IMAGE_SIZE,
        is_train=True,
        use_augmentation=Config.USE_DATA_AUGMENTATION
    )
    
    val_transform = get_transform(
        image_size=Config.IMAGE_SIZE,
        is_train=False,
        use_augmentation=False
    )
    
    # 完整训练集和验证集
    full_train_dataset = RemoteSensingDataset(
        root_dir=Config.TRAIN_DIR,
        transform=train_transform,
        is_train=True,
        num_channels=Config.NUM_CHANNELS
    )
    
    val_dataset = RemoteSensingDataset(
        root_dir=Config.VAL_DIR,
        transform=val_transform,
        is_train=False,
        num_channels=Config.NUM_CHANNELS
    )
    
    test_dataset = RemoteSensingDataset(
        root_dir=Config.TEST_DIR,
        transform=val_transform,
        is_train=False,
        num_channels=Config.NUM_CHANNELS
    )
    
    class_names = full_train_dataset.get_class_names()
    num_classes = len(class_names)
    num_channels = Config.NUM_CHANNELS
    
    print(f"类别数: {num_classes}")
    print(f"类别: {class_names}")
    print(f"输入通道数: {num_channels}")
    
    # 验证集和测试集数据加载器
    val_loader = get_data_loader(val_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    test_loader = get_data_loader(test_dataset, batch_size=Config.BATCH_SIZE, shuffle=False)
    
    # 实验结果
    all_results = defaultdict(lambda: defaultdict(list))
    
    # 遍历每种少样本设置
    for shots in shots_list:
        print(f"\n{'#'*60}")
        print(f"少样本设置: 每类 {shots} 个样本")
        print(f"{'#'*60}")
        
        # 多次运行取平均
        for run in range(num_runs):
            print(f"\n--- 第 {run+1}/{num_runs} 次运行 ---")
            
            # 创建少样本训练集
            few_shot_train = create_few_shot_dataset(
                full_train_dataset,
                shots_per_class=shots,
                seed=Config.SEED + run
            )
            
            train_loader = get_data_loader(
                few_shot_train,
                batch_size=min(Config.BATCH_SIZE, len(few_shot_train)),
                shuffle=True
            )
            
            # 训练每种模型
            for model_type in model_types:
                print(f"\n训练模型: {model_type}")
                
                try:
                    # 训练
                    model, history, best_val_acc, param_stats = train_model(
                        model_type=model_type,
                        train_loader=train_loader,
                        val_loader=val_loader,
                        num_classes=num_classes,
                        num_channels=num_channels,
                        config=Config,
                        device=device,
                        num_epochs=Config.NUM_EPOCHS,
                        patience=Config.EARLY_STOPPING_PATIENCE,
                        verbose=True
                    )
                    
                    # 在测试集上评估
                    print(f"\n在测试集上评估...")
                    evaluator = ModelEvaluator(
                        model=model,
                        test_loader=test_loader,
                        device=device,
                        model_type=model_type
                    )
                    test_metrics = evaluator.evaluate()
                    
                    # 记录结果
                    result = {
                        'shots': shots,
                        'run': run,
                        'model_type': model_type,
                        'best_val_acc': best_val_acc,
                        'test_metrics': test_metrics,
                        'param_stats': param_stats,
                        'history': history
                    }
                    
                    all_results[shots][model_type].append(result)
                    
                    # 打印结果
                    print(f"\n测试集结果:")
                    print(f"  准确率: {test_metrics['accuracy']*100:.2f}%")
                    print(f"  F1分数 (Macro): {test_metrics['f1_macro']:.4f}")
                    
                    if 'avg_skip_rate' in test_metrics:
                        print(f"  平均跳过率: {test_metrics['avg_skip_rate']:.4f}")
                    
                    print(f"  参数量: {param_stats['total']:,}")
                    
                except Exception as e:
                    print(f"训练 {model_type} 时出错: {e}")
                    import traceback
                    traceback.print_exc()
                    continue
    
    # 汇总结果
    print(f"\n{'='*60}")
    print("实验完成，汇总结果...")
    print(f"{'='*60}")
    
    summary = []
    
    for shots in shots_list:
        for model_type in model_types:
            results = all_results[shots][model_type]
            
            if not results:
                continue
            
            # 计算平均指标
            accuracies = [r['test_metrics']['accuracy'] for r in results]
            f1_scores = [r['test_metrics']['f1_macro'] for r in results]
            params = results[0]['param_stats']['total']
            
            avg_acc = np.mean(accuracies)
            std_acc = np.std(accuracies)
            avg_f1 = np.mean(f1_scores)
            std_f1 = np.std(f1_scores)
            
            # 动态模型特定指标
            skip_rates = []
            for r in results:
                if 'avg_skip_rate' in r['test_metrics']:
                    skip_rates.append(r['test_metrics']['avg_skip_rate'])
            
            avg_skip_rate = np.mean(skip_rates) if skip_rates else None
            
            summary_entry = {
                'shots': shots,
                'model_type': model_type,
                'num_runs': len(results),
                'avg_accuracy': float(avg_acc),
                'std_accuracy': float(std_acc),
                'avg_f1': float(avg_f1),
                'std_f1': float(std_f1),
                'total_params': params,
                'description': MODEL_CONFIGS.get(model_type, {}).get('description', model_type)
            }
            
            if avg_skip_rate is not None:
                summary_entry['avg_skip_rate'] = float(avg_skip_rate)
            
            summary.append(summary_entry)
            
            # 打印
            print(f"\n少样本设置: {shots} shots, 模型: {model_type}")
            print(f"  平均准确率: {avg_acc*100:.2f}% ± {std_acc*100:.2f}%")
            print(f"  平均F1分数: {avg_f1:.4f} ± {std_f1:.4f}")
            print(f"  参数量: {params:,}")
            
            if avg_skip_rate is not None:
                print(f"  平均跳过率: {avg_skip_rate:.4f}")
    
    # 保存完整结果
    results_path = os.path.join(save_dir, 'full_results.json')
    with open(results_path, 'w', encoding='utf-8') as f:
        # 转换为可序列化格式
        def convert_to_serializable(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.generic):
                return obj.item()
            elif isinstance(obj, dict):
                return {k: convert_to_serializable(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_to_serializable(item) for item in obj]
            return obj
        
        serializable_results = convert_to_serializable(dict(all_results))
        json.dump(serializable_results, f, ensure_ascii=False, indent=4)
    
    print(f"\n完整结果已保存到: {results_path}")
    
    # 保存汇总结果
    summary_path = os.path.join(save_dir, 'summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=4)
    
    print(f"汇总结果已保存到: {summary_path}")
    
    # 保存CSV格式的汇总
    csv_path = os.path.join(save_dir, 'summary.csv')
    with open(csv_path, 'w', newline='', encoding='utf-8') as f:
        fieldnames = [
            'shots', 'model_type', 'num_runs',
            'avg_accuracy', 'std_accuracy',
            'avg_f1', 'std_f1',
            'total_params', 'avg_skip_rate',
            'description'
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        
        for entry in summary:
            row = {
                'shots': entry['shots'],
                'model_type': entry['model_type'],
                'num_runs': entry['num_runs'],
                'avg_accuracy': f"{entry['avg_accuracy']*100:.2f}%",
                'std_accuracy': f"{entry['std_accuracy']*100:.2f}%",
                'avg_f1': f"{entry['avg_f1']:.4f}",
                'std_f1': f"{entry['std_f1']:.4f}",
                'total_params': entry['total_params'],
                'avg_skip_rate': entry.get('avg_skip_rate', 'N/A'),
                'description': entry['description']
            }
            writer.writerow(row)
    
    print(f"CSV汇总已保存到: {csv_path}")
    
    # 打印最终对比表格
    print(f"\n{'='*80}")
    print("最终对比结果")
    print(f"{'='*80}")
    
    # 按shots分组打印
    for shots in shots_list:
        print(f"\n[ {shots} shots per class ]")
        print(f"{'模型类型':<25} {'准确率':<20} {'F1分数':<20} {'参数量':<15} {'跳过率':<10}")
        print("-" * 80)
        
        for entry in summary:
            if entry['shots'] == shots:
                acc_str = f"{entry['avg_accuracy']*100:.2f}% ± {entry['std_accuracy']*100:.2f}%"
                f1_str = f"{entry['avg_f1']:.4f} ± {entry['std_f1']:.4f}"
                params_str = f"{entry['total_params']:,}"
                skip_str = f"{entry.get('avg_skip_rate', 'N/A'):.4f}" if 'avg_skip_rate' in entry else 'N/A'
                
                print(f"{entry['model_type']:<25} {acc_str:<20} {f1_str:<20} {params_str:<15} {skip_str:<10}")
    
    return summary


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='少样本对比实验')
    parser.add_argument('--shots', type=str, default='1,5,10,20',
                        help='每类样本数列表，用逗号分隔')
    parser.add_argument('--models', type=str, default='baseline,dynamic,spectral,dynamic_spectral',
                        help='模型类型列表，用逗号分隔')
    parser.add_argument('--num_runs', type=int, default=3,
                        help='每种设置的运行次数')
    parser.add_argument('--save_dir', type=str, default='./comparison_results',
                        help='结果保存目录')
    parser.add_argument('--gpu', type=int, default=0,
                        help='GPU设备ID')
    args = parser.parse_args()
    
    # 解析参数
    shots_list = [int(s) for s in args.shots.split(',')]
    model_types = args.models.split(',')
    
    # 设置GPU
    if torch.cuda.is_available():
        torch.cuda.set_device(args.gpu)
    
    # 运行实验
    run_comparison_experiment(
        shots_list=shots_list,
        model_types=model_types,
        num_runs=args.num_runs,
        save_dir=args.save_dir
    )


if __name__ == "__main__":
    main()
