import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional
import argparse

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import Config, GNNConfig, FiveShotConfig, MoCoConfig
from data.dataset import RemoteSensingDataset
from data.transforms import get_transform
from models.gnn_classifier import GNNRemoteSensingClassifier
from models.dynamic_resnet import build_dynamic_model, MODEL_CONFIGS as DYNAMIC_CONFIGS
from models.resnet import build_model as build_baseline_model


class LabelSmoothingLoss(nn.Module):
    """标签平滑损失函数"""
    
    def __init__(self, num_classes: int, smoothing: float = 0.1):
        super().__init__()
        self.num_classes = num_classes
        self.smoothing = smoothing
        self.confidence = 1.0 - smoothing
        self.criterion = nn.KLDivLoss(reduction='batchmean')
    
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            pred: 预测logits [B, C]
            target: 真实标签 [B]
        
        Returns:
            loss: 损失值
        """
        pred = F.log_softmax(pred, dim=-1)
        
        # 创建平滑标签
        one_hot = torch.full_like(pred, self.smoothing / (self.num_classes - 1))
        one_hot.scatter_(1, target.unsqueeze(1), self.confidence)
        
        return self.criterion(pred, one_hot)


class FewShotTrainer:
    """
    少样本学习训练器
    支持5-shot设置
    """
    
    def __init__(
        self,
        model: nn.Module,
        train_dataset: RemoteSensingDataset,
        val_dataset: Optional[RemoteSensingDataset] = None,
        test_dataset: Optional[RemoteSensingDataset] = None,
        shots_per_class: int = 5,
        device: Optional[torch.device] = None,
        config: Optional[Dict] = None
    ):
        """
        初始化少样本训练器
        
        Args:
            model: 模型
            train_dataset: 训练数据集
            val_dataset: 验证数据集
            test_dataset: 测试数据集
            shots_per_class: 每类样本数
            device: 设备
            config: 配置字典
        """
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.shots_per_class = shots_per_class
        self.device = device if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.config = config if config is not None else {}
        
        # 创建少样本子集
        self.few_shot_indices = self._create_few_shot_subset()
        print(f"创建少样本数据集: 每类 {shots_per_class} 个样本")
        print(f"总样本数: {len(self.few_shot_indices)}")
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        self.best_val_acc = 0.0
        self.best_model_state = None
        
        # 早停相关
        self.early_stopping_patience = self.config.get('early_stopping_patience', 20)
        self.epochs_no_improve = 0
    
    def _create_few_shot_subset(self) -> List[int]:
        """
        创建少样本子集索引
        
        Returns:
            indices: 样本索引列表
        """
        from collections import defaultdict
        
        # 按类别分组
        class_indices = defaultdict(list)
        for idx, label in enumerate(self.train_dataset.labels):
            class_indices[label].append(idx)
        
        # 为每个类别选择指定数量的样本
        few_shot_indices = []
        for label, indices in class_indices.items():
            # 随机打乱并选择前shots_per_class个
            np.random.shuffle(indices)
            selected = indices[:self.shots_per_class]
            few_shot_indices.extend(selected)
        
        # 打乱整体顺序
        np.random.shuffle(few_shot_indices)
        
        return few_shot_indices
    
    def get_data_loaders(
        self,
        batch_size: int = 8,
        num_workers: int = 4
    ) -> Tuple[DataLoader, Optional[DataLoader], Optional[DataLoader]]:
        """
        获取数据加载器
        
        Args:
            batch_size: 批次大小
            num_workers: 工作进程数
        
        Returns:
            train_loader, val_loader, test_loader
        """
        # 创建少样本训练集
        few_shot_train = Subset(self.train_dataset, self.few_shot_indices)
        
        train_loader = DataLoader(
            few_shot_train,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        val_loader = None
        if self.val_dataset is not None:
            val_loader = DataLoader(
                self.val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        
        test_loader = None
        if self.test_dataset is not None:
            test_loader = DataLoader(
                self.test_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        
        return train_loader, val_loader, test_loader
    
    def setup_optimizer(
        self,
        lr: float = 1e-4,
        lr_backbone: float = 1e-5,
        weight_decay: float = 1e-4,
        fine_tune_mode: str = 'linear_probe'
    ) -> Tuple[optim.Optimizer, optim.lr_scheduler._LRScheduler]:
        """
        设置优化器和学习率调度器
        
        Args:
            lr: 学习率
            lr_backbone: 骨干网络学习率
            weight_decay: 权重衰减
            fine_tune_mode: 微调模式
        
        Returns:
            optimizer, scheduler
        """
        # 根据微调模式设置参数组
        if hasattr(self.model, 'get_param_groups'):
            # GNN模型支持参数分组
            param_groups = self.model.get_param_groups(
                lr_backbone=lr_backbone,
                lr_gnn=lr,
                lr_classifier=lr
            )
        else:
            # 其他模型
            param_groups = [
                {'params': self.model.parameters(), 'lr': lr}
            ]
        
        # 根据微调模式冻结某些层
        if fine_tune_mode == 'linear_probe':
            # 仅训练分类头
            for name, param in self.model.named_parameters():
                if 'classifier' not in name and 'fc' not in name:
                    param.requires_grad = False
        elif fine_tune_mode == 'layerwise':
            # 逐层解冻（这里简化处理，使用分层学习率）
            pass
        # full_fine_tune: 训练所有层
        
        optimizer = optim.AdamW(param_groups, weight_decay=weight_decay)
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode='max',
            factor=0.5,
            patience=10,
            verbose=True,
            min_lr=1e-7
        )
        
        return optimizer, scheduler
    
    def train_epoch(
        self,
        train_loader: DataLoader,
        optimizer: optim.Optimizer,
        criterion: nn.Module
    ) -> Tuple[float, float]:
        """
        训练一个epoch
        
        Args:
            train_loader: 训练数据加载器
            optimizer: 优化器
            criterion: 损失函数
        
        Returns:
            avg_loss, avg_acc
        """
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(train_loader, desc="训练", leave=False)
        
        for images, labels in pbar:
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            optimizer.zero_grad()
            
            # 前向传播
            outputs = self.model(images)
            
            # 计算损失
            loss = criterion(outputs, labels)
            
            # 反向传播
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            pbar.set_postfix({
                'loss': f'{total_loss/(pbar.n+1):.4f}',
                'acc': f'{100.*correct/total:.2f}%'
            })
        
        avg_loss = total_loss / len(train_loader)
        avg_acc = 100. * correct / total
        
        return avg_loss, avg_acc
    
    def validate(
        self,
        val_loader: DataLoader,
        criterion: nn.Module
    ) -> Tuple[float, float, np.ndarray, np.ndarray]:
        """
        验证
        
        Args:
            val_loader: 验证数据加载器
            criterion: 损失函数
        
        Returns:
            avg_loss, avg_acc, all_preds, all_labels
        """
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for images, labels in tqdm(val_loader, desc="验证", leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                all_preds.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        avg_acc = 100. * correct / total
        
        return avg_loss, avg_acc, np.array(all_preds), np.array(all_labels)
    
    def train(
        self,
        num_epochs: int = 100,
        batch_size: int = 8,
        lr: float = 1e-4,
        lr_backbone: float = 1e-5,
        weight_decay: float = 1e-4,
        fine_tune_mode: str = 'linear_probe',
        use_label_smoothing: bool = True,
        label_smoothing_eps: float = 0.1,
        save_dir: Optional[str] = None,
        verbose: bool = True
    ) -> Dict:
        """
        训练模型
        
        Args:
            num_epochs: 训练轮数
            batch_size: 批次大小
            lr: 学习率
            lr_backbone: 骨干网络学习率
            weight_decay: 权重衰减
            fine_tune_mode: 微调模式
            use_label_smoothing: 是否使用标签平滑
            label_smoothing_eps: 标签平滑系数
            save_dir: 保存目录
            verbose: 是否打印详细信息
        
        Returns:
            history: 训练历史
        """
        # 获取数据加载器
        train_loader, val_loader, test_loader = self.get_data_loaders(batch_size)
        
        # 设置优化器和调度器
        optimizer, scheduler = self.setup_optimizer(
            lr=lr,
            lr_backbone=lr_backbone,
            weight_decay=weight_decay,
            fine_tune_mode=fine_tune_mode
        )
        
        # 设置损失函数
        num_classes = len(self.train_dataset.get_class_names())
        if use_label_smoothing:
            criterion = LabelSmoothingLoss(num_classes, label_smoothing_eps)
        else:
            criterion = nn.CrossEntropyLoss()
        
        # 移动模型到设备
        self.model = self.model.to(self.device)
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"开始少样本训练 (5-shot)")
            print(f"{'='*60}")
            print(f"训练样本数: {len(self.few_shot_indices)}")
            print(f"每类样本数: {self.shots_per_class}")
            print(f"微调模式: {fine_tune_mode}")
            print(f"学习率: {lr}")
            print(f"设备: {self.device}")
            print(f"{'='*60}\n")
        
        # 训练循环
        for epoch in range(num_epochs):
            # 训练
            train_loss, train_acc = self.train_epoch(train_loader, optimizer, criterion)
            
            # 验证
            val_loss, val_acc = 0.0, 0.0
            if val_loader is not None:
                val_loss, val_acc, _, _ = self.validate(val_loader, criterion)
            
            # 更新学习率
            if val_loader is not None:
                scheduler.step(val_acc)
            else:
                scheduler.step(train_acc)
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # 检查最佳模型
            if val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                self.epochs_no_improve = 0
                
                if verbose:
                    print(f"\nEpoch {epoch+1}/{num_epochs} - 新的最佳验证准确率: {val_acc:.2f}%")
            else:
                self.epochs_no_improve += 1
            
            # 打印
            if verbose:
                print(f"Epoch {epoch+1}/{num_epochs}")
                print(f"  训练 - 损失: {train_loss:.4f}, 准确率: {train_acc:.2f}%")
                if val_loader is not None:
                    print(f"  验证 - 损失: {val_loss:.4f}, 准确率: {val_acc:.2f}%")
                print(f"  最佳验证准确率: {self.best_val_acc:.2f}%")
                print("-" * 50)
            
            # 早停
            if self.epochs_no_improve >= self.early_stopping_patience:
                if verbose:
                    print(f"\n早停触发，已连续 {self.early_stopping_patience} 个epoch没有改善")
                break
        
        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        # 测试
        test_acc = 0.0
        if test_loader is not None:
            print("\n在测试集上评估...")
            _, test_acc, test_preds, test_labels = self.validate(test_loader, criterion)
            print(f"测试准确率: {test_acc:.2f}%")
        
        # 保存
        if save_dir is not None:
            self.save_checkpoint(save_dir, test_acc)
        
        return self.history
    
    def save_checkpoint(self, save_dir: str, test_acc: float = 0.0):
        """
        保存检查点
        
        Args:
            save_dir: 保存目录
            test_acc: 测试准确率
        """
        os.makedirs(save_dir, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.best_model_state if self.best_model_state is not None else self.model.state_dict(),
            'best_val_acc': self.best_val_acc,
            'test_acc': test_acc,
            'history': self.history,
            'shots_per_class': self.shots_per_class,
            'class_names': self.train_dataset.get_class_names()
        }
        
        save_path = os.path.join(save_dir, f'few_shot_{self.shots_per_class}shot_best.pth')
        torch.save(checkpoint, save_path)
        print(f"检查点已保存到: {save_path}")


def load_pretrained_weights(model: nn.Module, pretrained_path: str, is_gnn: bool = False):
    """
    加载预训练权重
    
    Args:
        model: 模型
        pretrained_path: 预训练权重路径
        is_gnn: 是否是GNN模型
    """
    if not os.path.exists(pretrained_path):
        print(f"警告: 预训练权重路径不存在: {pretrained_path}")
        return
    
    print(f"加载预训练权重: {pretrained_path}")
    checkpoint = torch.load(pretrained_path, map_location='cpu')
    
    # 处理MoCo预训练权重
    if 'encoder_q' in checkpoint:
        # MoCo格式
        state_dict = checkpoint['encoder_q']
        # 移除'module.'前缀（如果是多GPU训练）
        state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
    elif 'model_state_dict' in checkpoint:
        # 标准格式
        state_dict = checkpoint['model_state_dict']
    else:
        state_dict = checkpoint
    
    # 加载权重
    try:
        model.load_state_dict(state_dict, strict=False)
        print("预训练权重加载成功")
    except Exception as e:
        print(f"加载预训练权重时出错: {e}")
        print("尝试部分加载...")
        
        # 部分加载
        model_dict = model.state_dict()
        # 过滤掉不匹配的键
        pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
        model_dict.update(pretrained_dict)
        model.load_state_dict(model_dict)
        
        print(f"成功加载 {len(pretrained_dict)}/{len(state_dict)} 个参数")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='少样本学习训练 (5-shot)')
    
    # 数据配置
    parser.add_argument('--train_dir', type=str, default=None, help='训练数据目录')
    parser.add_argument('--val_dir', type=str, default=None, help='验证数据目录')
    parser.add_argument('--test_dir', type=str, default=None, help='测试数据目录')
    
    # 模型配置
    parser.add_argument('--model_type', type=str, default='gnn_baseline',
                        choices=['baseline', 'dynamic', 'gnn_baseline', 'gnn_gat', 'gnn_spectral'],
                        help='模型类型')
    parser.add_argument('--num_channels', type=int, default=3, help='输入通道数')
    parser.add_argument('--use_pretrained', action='store_true', help='使用预训练权重')
    parser.add_argument('--pretrained_path', type=str, default=None, help='预训练权重路径')
    
    # 少样本配置
    parser.add_argument('--shots_per_class', type=int, default=5, help='每类样本数')
    
    # 训练配置
    parser.add_argument('--num_epochs', type=int, default=100, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-4, help='学习率')
    parser.add_argument('--lr_backbone', type=float, default=1e-5, help='骨干网络学习率')
    parser.add_argument('--weight_decay', type=float, default=1e-4, help='权重衰减')
    parser.add_argument('--fine_tune_mode', type=str, default='linear_probe',
                        choices=['linear_probe', 'full_fine_tune', 'layerwise'],
                        help='微调模式')
    
    # 其他配置
    parser.add_argument('--use_label_smoothing', action='store_true', default=True, help='使用标签平滑')
    parser.add_argument('--save_dir', type=str, default='./results/few_shot', help='保存目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 获取配置
    config = Config()
    
    # 数据目录
    train_dir = args.train_dir if args.train_dir else config.TRAIN_DIR
    val_dir = args.val_dir if args.val_dir else config.VAL_DIR
    test_dir = args.test_dir if args.test_dir else config.TEST_DIR
    
    # 数据变换
    train_transform = get_transform(
        image_size=config.IMAGE_SIZE,
        is_train=True,
        use_augmentation=config.USE_DATA_AUGMENTATION
    )
    
    val_transform = get_transform(
        image_size=config.IMAGE_SIZE,
        is_train=False,
        use_augmentation=False
    )
    
    # 加载数据集
    print("加载数据集...")
    train_dataset = RemoteSensingDataset(
        root_dir=train_dir,
        transform=train_transform,
        is_train=True,
        num_channels=args.num_channels
    )
    
    val_dataset = None
    if os.path.exists(val_dir):
        val_dataset = RemoteSensingDataset(
            root_dir=val_dir,
            transform=val_transform,
            is_train=False,
            num_channels=args.num_channels
        )
    
    test_dataset = None
    if os.path.exists(test_dir):
        test_dataset = RemoteSensingDataset(
            root_dir=test_dir,
            transform=val_transform,
            is_train=False,
            num_channels=args.num_channels
        )
    
    class_names = train_dataset.get_class_names()
    num_classes = len(class_names)
    
    print(f"类别数: {num_classes}")
    print(f"类别: {class_names}")
    print(f"训练集大小: {len(train_dataset)}")
    if val_dataset:
        print(f"验证集大小: {len(val_dataset)}")
    if test_dataset:
        print(f"测试集大小: {len(test_dataset)}")
    
    # 创建模型
    print(f"\n创建模型: {args.model_type}")
    
    is_gnn = args.model_type.startswith('gnn')
    
    if is_gnn:
        # GNN模型
        gnn_config = GNNConfig()
        
        # 映射模型类型
        conv_type_map = {
            'gnn_baseline': 'gcn',
            'gnn_gat': 'gat',
            'gnn_spectral': 'spectral'
        }
        conv_type = conv_type_map.get(args.model_type, 'gcn')
        
        model = GNNRemoteSensingClassifier(
            num_classes=num_classes,
            num_channels=args.num_channels,
            n_segments=gnn_config.SLIC_N_SEGMENTS,
            compactness=gnn_config.SLIC_COMPACTNESS,
            adjacency_type=gnn_config.ADJACENCY_TYPE,
            edge_weight_type=gnn_config.EDGE_WEIGHT_TYPE,
            gnn_hidden_channels=gnn_config.GNN_HIDDEN_CHANNELS,
            gnn_out_channels=gnn_config.GNN_OUT_CHANNELS,
            gnn_conv_type=conv_type,
            gnn_heads=gnn_config.GNN_HEADS,
            gnn_dropout=gnn_config.GNN_DROPOUT,
            use_batch_norm=gnn_config.USE_BATCH_NORM,
            use_residual=gnn_config.USE_RESIDUAL,
            classifier_hidden=gnn_config.CLASSIFIER_HIDDEN,
            classifier_dropout=gnn_config.CLASSIFIER_DROPOUT,
            use_cnn_features=gnn_config.USE_CNN_FEATURES,
            cnn_feature_dim=gnn_config.CNN_FEATURE_DIM
        )
    else:
        # 传统CNN模型
        if args.model_type == 'baseline':
            model = build_baseline_model(
                num_classes=num_classes,
                pretrained=args.use_pretrained,
                num_channels=args.num_channels
            )
        elif args.model_type == 'dynamic':
            model_config = DYNAMIC_CONFIGS.get('dynamic', DYNAMIC_CONFIGS['dynamic'])
            model = build_dynamic_model(
                num_classes=num_classes,
                pretrained=args.use_pretrained,
                num_channels=args.num_channels,
                use_dynamic_depth=model_config['use_dynamic_depth'],
                use_spectral_attention=model_config['use_spectral_attention']
            )
        else:
            model = build_baseline_model(
                num_classes=num_classes,
                pretrained=args.use_pretrained,
                num_channels=args.num_channels
            )
    
    # 加载预训练权重（MoCo等）
    if args.pretrained_path and os.path.exists(args.pretrained_path):
        load_pretrained_weights(model, args.pretrained_path, is_gnn=is_gnn)
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 创建训练器
    trainer = FewShotTrainer(
        model=model,
        train_dataset=train_dataset,
        val_dataset=val_dataset,
        test_dataset=test_dataset,
        shots_per_class=args.shots_per_class,
        config={'early_stopping_patience': 20}
    )
    
    # 训练
    history = trainer.train(
        num_epochs=args.num_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        lr_backbone=args.lr_backbone,
        weight_decay=args.weight_decay,
        fine_tune_mode=args.fine_tune_mode,
        use_label_smoothing=args.use_label_smoothing,
        save_dir=args.save_dir,
        verbose=True
    )
    
    print("\n训练完成!")
    print(f"最佳验证准确率: {trainer.best_val_acc:.2f}%")


if __name__ == "__main__":
    main()
