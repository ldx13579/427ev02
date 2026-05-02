import os
import sys
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset
import numpy as np
from tqdm import tqdm
from typing import Dict, List, Tuple, Optional, Callable
import argparse
from collections import defaultdict

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import Config, GNNConfig, CrossDomainConfig, FiveShotConfig
from data.dataset import RemoteSensingDataset
from data.transforms import get_transform
from models.gnn_classifier import GNNRemoteSensingClassifier
from models.dynamic_resnet import build_dynamic_model, MODEL_CONFIGS as DYNAMIC_CONFIGS
from models.resnet import build_model as build_baseline_model


class DomainDiscriminator(nn.Module):
    """
    域判别器
    用于域对抗训练
    """
    
    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        num_domains: int = 2
    ):
        """
        初始化域判别器
        
        Args:
            input_dim: 输入特征维度
            hidden_dim: 隐藏层维度
            num_domains: 域数量
        """
        super().__init__()
        
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(hidden_dim // 2, num_domains)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x: 特征 [B, D]
        
        Returns:
            logits: 域分类logits [B, num_domains]
        """
        return self.classifier(x)


class GradientReversalLayer(torch.autograd.Function):
    """
    梯度反转层
    用于域对抗训练
    """
    
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)
    
    @staticmethod
    def backward(ctx, grad_output):
        output = grad_output.neg() * ctx.alpha
        return output, None


def grad_reverse(x, alpha=1.0):
    """梯度反转便捷函数"""
    return GradientReversalLayer.apply(x, alpha)


class CrossDomainTransfer:
    """
    跨区域迁移学习
    支持多种迁移策略
    """
    
    def __init__(
        self,
        model: nn.Module,
        source_dataset: RemoteSensingDataset,
        target_dataset: RemoteSensingDataset,
        source_val_dataset: Optional[RemoteSensingDataset] = None,
        target_val_dataset: Optional[RemoteSensingDataset] = None,
        device: Optional[torch.device] = None,
        config: Optional[Dict] = None
    ):
        """
        初始化跨区域迁移学习
        
        Args:
            model: 模型
            source_dataset: 源域数据集
            target_dataset: 目标域数据集
            source_val_dataset: 源域验证集
            target_val_dataset: 目标域验证集
            device: 设备
            config: 配置字典
        """
        self.model = model
        self.source_dataset = source_dataset
        self.target_dataset = target_dataset
        self.source_val_dataset = source_val_dataset
        self.target_val_dataset = target_val_dataset
        self.device = device if device is not None else torch.device(
            'cuda' if torch.cuda.is_available() else 'cpu'
        )
        self.config = config if config is not None else {}
        
        # 迁移模式
        self.transfer_mode = self.config.get('transfer_mode', 'fine_tune')
        
        # 训练历史
        self.history = {
            'source_loss': [],
            'source_acc': [],
            'target_loss': [],
            'target_acc': [],
            'domain_loss': []
        }
        
        self.best_target_acc = 0.0
        self.best_model_state = None
    
    def create_few_shot_target_subset(
        self,
        shots_per_class: int = 5
    ) -> Tuple[List[int], List[int]]:
        """
        创建目标域少样本子集
        
        Args:
            shots_per_class: 每类样本数
        
        Returns:
            support_indices: 支持集索引
            query_indices: 查询集索引
        """
        from collections import defaultdict
        
        # 按类别分组
        class_indices = defaultdict(list)
        for idx, label in enumerate(self.target_dataset.labels):
            class_indices[label].append(idx)
        
        support_indices = []
        query_indices = []
        
        for label, indices in class_indices.items():
            np.random.shuffle(indices)
            
            # 前shots_per_class个作为支持集
            support = indices[:shots_per_class]
            support_indices.extend(support)
            
            # 剩下的作为查询集
            if len(indices) > shots_per_class:
                query = indices[shots_per_class:]
                query_indices.extend(query)
        
        # 打乱顺序
        np.random.shuffle(support_indices)
        np.random.shuffle(query_indices)
        
        return support_indices, query_indices
    
    def get_data_loaders(
        self,
        batch_size: int = 8,
        shots_per_class: int = 5,
        use_few_shot: bool = True,
        num_workers: int = 4
    ) -> Tuple[DataLoader, Optional[DataLoader], DataLoader, Optional[DataLoader]]:
        """
        获取数据加载器
        
        Args:
            batch_size: 批次大小
            shots_per_class: 每类样本数
            use_few_shot: 是否使用少样本设置
            num_workers: 工作进程数
        
        Returns:
            source_loader, source_val_loader, target_support_loader, target_query_loader
        """
        # 源域数据
        source_loader = DataLoader(
            self.source_dataset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=True
        )
        
        # 源域验证集
        source_val_loader = None
        if self.source_val_dataset is not None:
            source_val_loader = DataLoader(
                self.source_val_dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
        
        # 目标域数据
        if use_few_shot:
            # 少样本设置：分割为支持集和查询集
            support_indices, query_indices = self.create_few_shot_target_subset(shots_per_class)
            
            from torch.utils.data import Subset
            target_support = Subset(self.target_dataset, support_indices)
            target_query = Subset(self.target_dataset, query_indices)
            
            target_support_loader = DataLoader(
                target_support,
                batch_size=min(batch_size, len(support_indices)),
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True
            )
            
            target_query_loader = DataLoader(
                target_query,
                batch_size=batch_size,
                shuffle=False,
                num_workers=num_workers,
                pin_memory=True
            )
            
            print(f"目标域支持集大小: {len(support_indices)} (每类 {shots_per_class} 个样本)")
            print(f"目标域查询集大小: {len(query_indices)}")
        else:
            # 全样本设置
            target_support_loader = DataLoader(
                self.target_dataset,
                batch_size=batch_size,
                shuffle=True,
                num_workers=num_workers,
                pin_memory=True
            )
            target_query_loader = None
        
        return source_loader, source_val_loader, target_support_loader, target_query_loader
    
    def compute_mmd(
        self,
        x_source: torch.Tensor,
        x_target: torch.Tensor,
        kernel_type: str = 'rbf',
        kernel_mul: float = 2.0,
        kernel_num: int = 5
    ) -> torch.Tensor:
        """
        计算最大均值差异（MMD）
        
        Args:
            x_source: 源域特征 [B1, D]
            x_target: 目标域特征 [B2, D]
            kernel_type: 核类型
            kernel_mul: 核乘数
            kernel_num: 核数量
        
        Returns:
            mmd_loss: MMD损失
        """
        # 计算核宽度
        n_samples = int(x_source.size(0) + x_target.size(0))
        total = torch.cat([x_source, x_target], dim=0)
        
        # 计算高斯核
        if kernel_type == 'rbf':
            # 计算距离矩阵
            L2_distance = torch.sum(total ** 2, dim=1, keepdim=True) + \
                          torch.sum(total ** 2, dim=1, keepdim=True).t() - \
                          2 * torch.matmul(total, total.t())
            
            # 多尺度高斯核
            bandwidth = torch.sum(L2_distance.data) / (n_samples ** 2 - n_samples)
            bandwidth /= kernel_mul ** (kernel_num // 2)
            
            kernels = []
            for i in range(kernel_num):
                bandwidth_i = bandwidth * (kernel_mul ** i)
                kernel_val = torch.exp(-L2_distance / bandwidth_i)
                kernels.append(kernel_val)
            
            # 合并核
            kernel = sum(kernels) / len(kernels)
        else:
            # 线性核
            kernel = torch.matmul(total, total.t())
        
        # 计算MMD
        n_source = x_source.size(0)
        n_target = x_target.size(0)
        
        # 核矩阵分区
        XX = kernel[:n_source, :n_source]
        YY = kernel[n_source:, n_source:]
        XY = kernel[:n_source, n_source:]
        
        # MMD计算
        mmd = (torch.sum(XX) / (n_source * n_source) +
               torch.sum(YY) / (n_target * n_target) -
               2 * torch.sum(XY) / (n_source * n_target))
        
        return mmd
    
    def train_domain_adversarial(
        self,
        source_loader: DataLoader,
        target_support_loader: DataLoader,
        target_query_loader: Optional[DataLoader],
        source_val_loader: Optional[DataLoader],
        num_epochs: int = 50,
        lr: float = 1e-5,
        domain_lambda: float = 1.0,
        save_dir: Optional[str] = None,
        verbose: bool = True
    ) -> Dict:
        """
        域对抗训练
        
        Args:
            source_loader: 源域数据加载器
            target_support_loader: 目标域支持集加载器
            target_query_loader: 目标域查询集加载器
            source_val_loader: 源域验证集加载器
            num_epochs: 训练轮数
            lr: 学习率
            domain_lambda: 域损失权重
            save_dir: 保存目录
            verbose: 是否打印详细信息
        
        Returns:
            history: 训练历史
        """
        # 移动模型到设备
        self.model = self.model.to(self.device)
        
        # 创建域判别器
        # 获取特征维度
        with torch.no_grad():
            sample_images, _ = next(iter(source_loader))
            sample_images = sample_images.to(self.device)
            
            # 前向传播获取特征
            if hasattr(self.model, 'forward'):
                # 检查是否返回embeddings
                try:
                    output = self.model(sample_images[:1], return_embeddings=True)
                    if isinstance(output, tuple) and len(output) >= 2:
                        _, sample_emb = output
                        feature_dim = sample_emb.size(1)
                    else:
                        feature_dim = output.size(1)
                except Exception:
                    # 使用默认维度
                    feature_dim = 512
            else:
                feature_dim = 512
        
        domain_discriminator = DomainDiscriminator(feature_dim, num_domains=2).to(self.device)
        
        # 优化器
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        domain_optimizer = optim.AdamW(domain_discriminator.parameters(), lr=lr * 0.1, weight_decay=1e-4)
        
        # 学习率调度器
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        # 损失函数
        class_criterion = nn.CrossEntropyLoss()
        domain_criterion = nn.CrossEntropyLoss()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"开始域对抗迁移学习")
            print(f"{'='*60}")
            print(f"源域训练集大小: {len(self.source_dataset)}")
            print(f"域损失权重: {domain_lambda}")
            print(f"学习率: {lr}")
            print(f"{'='*60}\n")
        
        # 训练循环
        for epoch in range(num_epochs):
            self.model.train()
            domain_discriminator.train()
            
            total_class_loss = 0.0
            total_domain_loss = 0.0
            correct = 0
            total = 0
            
            # 创建数据迭代器
            source_iter = iter(source_loader)
            target_iter = iter(target_support_loader)
            
            n_batches = min(len(source_loader), len(target_support_loader))
            
            pbar = tqdm(range(n_batches), desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
            
            for batch_idx in pbar:
                # 获取源域数据
                try:
                    source_images, source_labels = next(source_iter)
                except StopIteration:
                    source_iter = iter(source_loader)
                    source_images, source_labels = next(source_iter)
                
                # 获取目标域数据
                try:
                    target_images, target_labels = next(target_iter)
                except StopIteration:
                    target_iter = iter(target_support_loader)
                    target_images, target_labels = next(target_iter)
                
                # 移动到设备
                source_images = source_images.to(self.device)
                source_labels = source_labels.to(self.device)
                target_images = target_images.to(self.device)
                
                # 合并数据
                batch_size_source = source_images.size(0)
                batch_size_target = target_images.size(0)
                
                # 前向传播
                optimizer.zero_grad()
                domain_optimizer.zero_grad()
                
                # 源域分类
                source_output = self.model(source_images, return_embeddings=True)
                if isinstance(source_output, tuple):
                    source_logits, source_emb = source_output
                else:
                    source_logits = source_output
                    source_emb = source_logits
                
                # 目标域特征
                target_output = self.model(target_images, return_embeddings=True)
                if isinstance(target_output, tuple):
                    target_logits, target_emb = target_output
                else:
                    target_logits = target_output
                    target_emb = target_logits
                
                # 分类损失（仅源域有标签）
                class_loss = class_criterion(source_logits, source_labels)
                
                # 域判别损失
                # 合并特征
                combined_emb = torch.cat([source_emb, target_emb], dim=0)
                
                # 创建域标签：0=源域, 1=目标域
                domain_labels = torch.cat([
                    torch.zeros(batch_size_source, dtype=torch.long, device=self.device),
                    torch.ones(batch_size_target, dtype=torch.long, device=self.device)
                ], dim=0)
                
                # 梯度反转
                reversed_emb = grad_reverse(combined_emb, alpha=domain_lambda)
                
                # 域判别
                domain_logits = domain_discriminator(reversed_emb)
                domain_loss = domain_criterion(domain_logits, domain_labels)
                
                # 总损失
                total_loss = class_loss + domain_lambda * domain_loss
                
                # 反向传播
                total_loss.backward()
                
                # 梯度裁剪
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                torch.nn.utils.clip_grad_norm_(domain_discriminator.parameters(), max_norm=1.0)
                
                optimizer.step()
                domain_optimizer.step()
                
                # 统计
                total_class_loss += class_loss.item()
                total_domain_loss += domain_loss.item()
                _, predicted = source_logits.max(1)
                total += source_labels.size(0)
                correct += predicted.eq(source_labels).sum().item()
                
                pbar.set_postfix({
                    'class_loss': f'{total_class_loss/(batch_idx+1):.4f}',
                    'domain_loss': f'{total_domain_loss/(batch_idx+1):.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
            
            # 更新学习率
            scheduler.step()
            
            # 记录历史
            avg_class_loss = total_class_loss / n_batches
            avg_domain_loss = total_domain_loss / n_batches
            train_acc = 100. * correct / total
            
            self.history['source_loss'].append(avg_class_loss)
            self.history['source_acc'].append(train_acc)
            self.history['domain_loss'].append(avg_domain_loss)
            
            # 验证
            val_acc = 0.0
            if target_query_loader is not None:
                val_acc = self.evaluate(target_query_loader, desc="目标域查询集")
                self.history['target_acc'].append(val_acc)
                
                # 检查最佳模型
                if val_acc > self.best_target_acc:
                    self.best_target_acc = val_acc
                    self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            
            # 打印
            if verbose:
                print(f"\nEpoch {epoch+1}/{num_epochs}")
                print(f"  训练 - 分类损失: {avg_class_loss:.4f}, 域损失: {avg_domain_loss:.4f}, 准确率: {train_acc:.2f}%")
                if target_query_loader is not None:
                    print(f"  目标域查询集准确率: {val_acc:.2f}%")
                    print(f"  最佳目标域准确率: {self.best_target_acc:.2f}%")
                print("-" * 50)
        
        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        # 保存
        if save_dir is not None:
            self.save_checkpoint(save_dir)
        
        return self.history
    
    def train_fine_tune(
        self,
        target_support_loader: DataLoader,
        target_query_loader: Optional[DataLoader],
        num_epochs: int = 50,
        lr: float = 1e-5,
        lr_backbone: float = 1e-6,
        save_dir: Optional[str] = None,
        verbose: bool = True
    ) -> Dict:
        """
        微调训练
        
        Args:
            target_support_loader: 目标域支持集加载器
            target_query_loader: 目标域查询集加载器
            num_epochs: 训练轮数
            lr: 学习率
            lr_backbone: 骨干网络学习率
            save_dir: 保存目录
            verbose: 是否打印详细信息
        
        Returns:
            history: 训练历史
        """
        # 移动模型到设备
        self.model = self.model.to(self.device)
        
        # 设置优化器（参数分组）
        if hasattr(self.model, 'get_param_groups'):
            param_groups = self.model.get_param_groups(
                lr_backbone=lr_backbone,
                lr_gnn=lr,
                lr_classifier=lr
            )
        else:
            # 分离骨干和分类头
            backbone_params = []
            classifier_params = []
            
            for name, param in self.model.named_parameters():
                if 'classifier' in name or 'fc' in name:
                    classifier_params.append(param)
                else:
                    backbone_params.append(param)
            
            param_groups = [
                {'params': backbone_params, 'lr': lr_backbone},
                {'params': classifier_params, 'lr': lr}
            ]
        
        optimizer = optim.AdamW(param_groups, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
        
        criterion = nn.CrossEntropyLoss()
        
        if verbose:
            print(f"\n{'='*60}")
            print(f"开始微调训练 (目标域5-shot)")
            print(f"{'='*60}")
            print(f"目标域支持集大小: {len(target_support_loader.dataset)}")
            print(f"学习率 (骨干): {lr_backbone}")
            print(f"学习率 (分类头): {lr}")
            print(f"{'='*60}\n")
        
        # 训练循环
        for epoch in range(num_epochs):
            self.model.train()
            
            total_loss = 0.0
            correct = 0
            total = 0
            
            pbar = tqdm(target_support_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
            
            for images, labels in pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                loss.backward()
                
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                
                optimizer.step()
                
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                pbar.set_postfix({
                    'loss': f'{total_loss/(pbar.n+1):.4f}',
                    'acc': f'{100.*correct/total:.2f}%'
                })
            
            scheduler.step()
            
            # 记录历史
            avg_loss = total_loss / len(target_support_loader)
            train_acc = 100. * correct / total
            
            self.history['target_loss'].append(avg_loss)
            self.history['target_acc'].append(train_acc)
            
            # 验证
            val_acc = 0.0
            if target_query_loader is not None:
                val_acc = self.evaluate(target_query_loader, desc="目标域查询集")
                
                # 检查最佳模型
                if val_acc > self.best_target_acc:
                    self.best_target_acc = val_acc
                    self.best_model_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
            
            # 打印
            if verbose:
                print(f"\nEpoch {epoch+1}/{num_epochs}")
                print(f"  训练 - 损失: {avg_loss:.4f}, 准确率: {train_acc:.2f}%")
                if target_query_loader is not None:
                    print(f"  目标域查询集准确率: {val_acc:.2f}%")
                    print(f"  最佳目标域准确率: {self.best_target_acc:.2f}%")
                print("-" * 50)
        
        # 加载最佳模型
        if self.best_model_state is not None:
            self.model.load_state_dict(self.best_model_state)
        
        # 保存
        if save_dir is not None:
            self.save_checkpoint(save_dir)
        
        return self.history
    
    def evaluate(
        self,
        data_loader: DataLoader,
        desc: str = "评估"
    ) -> float:
        """
        评估模型
        
        Args:
            data_loader: 数据加载器
            desc: 描述
        
        Returns:
            accuracy: 准确率
        """
        self.model.eval()
        
        correct = 0
        total = 0
        
        with torch.no_grad():
            for images, labels in tqdm(data_loader, desc=desc, leave=False):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                outputs = self.model(images)
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
        
        accuracy = 100. * correct / total
        
        return accuracy
    
    def save_checkpoint(self, save_dir: str):
        """
        保存检查点
        
        Args:
            save_dir: 保存目录
        """
        os.makedirs(save_dir, exist_ok=True)
        
        checkpoint = {
            'model_state_dict': self.best_model_state if self.best_model_state is not None else self.model.state_dict(),
            'best_target_acc': self.best_target_acc,
            'history': self.history,
            'transfer_mode': self.transfer_mode,
            'source_domain': self.config.get('source_domain', 'unknown'),
            'target_domain': self.config.get('target_domain', 'unknown')
        }
        
        save_path = os.path.join(save_dir, 'cross_domain_transfer_best.pth')
        torch.save(checkpoint, save_path)
        print(f"跨区域迁移模型已保存到: {save_path}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='跨区域迁移学习评估')
    
    # 数据配置
    parser.add_argument('--source_dir', type=str, default=None, help='源域数据目录')
    parser.add_argument('--target_dir', type=str, default=None, help='目标域数据目录')
    parser.add_argument('--source_val_dir', type=str, default=None, help='源域验证数据目录')
    
    # 模型配置
    parser.add_argument('--model_type', type=str, default='gnn_baseline',
                        choices=['baseline', 'dynamic', 'gnn_baseline', 'gnn_gat', 'gnn_spectral'],
                        help='模型类型')
    parser.add_argument('--num_channels', type=int, default=3, help='输入通道数')
    parser.add_argument('--pretrained_path', type=str, default=None, help='预训练权重路径')
    
    # 迁移配置
    parser.add_argument('--transfer_mode', type=str, default='fine_tune',
                        choices=['fine_tune', 'domain_adversarial', 'mmd'],
                        help='迁移模式')
    parser.add_argument('--shots_per_class', type=int, default=5, help='每类样本数')
    parser.add_argument('--use_few_shot', action='store_true', default=True, help='使用少样本设置')
    
    # 训练配置
    parser.add_argument('--num_epochs', type=int, default=50, help='训练轮数')
    parser.add_argument('--batch_size', type=int, default=8, help='批次大小')
    parser.add_argument('--lr', type=float, default=1e-5, help='学习率')
    parser.add_argument('--lr_backbone', type=float, default=1e-6, help='骨干网络学习率')
    parser.add_argument('--domain_lambda', type=float, default=1.0, help='域损失权重')
    
    # 其他配置
    parser.add_argument('--save_dir', type=str, default='./results/cross_domain', help='保存目录')
    parser.add_argument('--seed', type=int, default=42, help='随机种子')
    
    args = parser.parse_args()
    
    # 设置随机种子
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # 获取配置
    config = Config()
    gnn_config = GNNConfig()
    cross_domain_config = CrossDomainConfig()
    
    # 数据目录
    source_dir = args.source_dir if args.source_dir else config.TRAIN_DIR
    target_dir = args.target_dir if args.target_dir else os.path.join(config.DATA_DIR, 'target')
    source_val_dir = args.source_val_dir if args.source_val_dir else config.VAL_DIR
    
    # 检查目标域目录
    if not os.path.exists(target_dir):
        print(f"警告: 目标域目录不存在: {target_dir}")
        print("将使用源域的测试集作为目标域...")
        target_dir = config.TEST_DIR
    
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
    print(f"源域目录: {source_dir}")
    print(f"目标域目录: {target_dir}")
    
    # 源域数据集
    source_dataset = RemoteSensingDataset(
        root_dir=source_dir,
        transform=train_transform,
        is_train=True,
        num_channels=args.num_channels
    )
    
    source_val_dataset = None
    if os.path.exists(source_val_dir):
        source_val_dataset = RemoteSensingDataset(
            root_dir=source_val_dir,
            transform=val_transform,
            is_train=False,
            num_channels=args.num_channels
        )
    
    # 目标域数据集
    target_dataset = RemoteSensingDataset(
        root_dir=target_dir,
        transform=train_transform,
        is_train=True,
        num_channels=args.num_channels
    )
    
    class_names = source_dataset.get_class_names()
    num_classes = len(class_names)
    
    print(f"类别数: {num_classes}")
    print(f"类别: {class_names}")
    print(f"源域训练集大小: {len(source_dataset)}")
    print(f"目标域数据集大小: {len(target_dataset)}")
    
    # 创建模型
    print(f"\n创建模型: {args.model_type}")
    
    is_gnn = args.model_type.startswith('gnn')
    
    if is_gnn:
        # GNN模型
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
                pretrained=True,
                num_channels=args.num_channels
            )
        elif args.model_type == 'dynamic':
            model_config = DYNAMIC_CONFIGS.get('dynamic', DYNAMIC_CONFIGS['dynamic'])
            model = build_dynamic_model(
                num_classes=num_classes,
                pretrained=True,
                num_channels=args.num_channels,
                use_dynamic_depth=model_config['use_dynamic_depth'],
                use_spectral_attention=model_config['use_spectral_attention']
            )
        else:
            model = build_baseline_model(
                num_classes=num_classes,
                pretrained=True,
                num_channels=args.num_channels
            )
    
    # 加载预训练权重
    if args.pretrained_path and os.path.exists(args.pretrained_path):
        print(f"加载预训练权重: {args.pretrained_path}")
        checkpoint = torch.load(args.pretrained_path, map_location='cpu')
        
        if 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
        else:
            state_dict = checkpoint
        
        # 处理MoCo格式
        if 'encoder_q' in state_dict:
            state_dict = state_dict['encoder_q']
            state_dict = {k.replace('module.', ''): v for k, v in state_dict.items()}
        
        try:
            model.load_state_dict(state_dict, strict=False)
            print("预训练权重加载成功")
        except Exception as e:
            print(f"加载预训练权重时出错: {e}")
            print("尝试部分加载...")
            model_dict = model.state_dict()
            pretrained_dict = {k: v for k, v in state_dict.items() if k in model_dict and model_dict[k].shape == v.shape}
            model_dict.update(pretrained_dict)
            model.load_state_dict(model_dict)
            print(f"成功加载 {len(pretrained_dict)}/{len(state_dict)} 个参数")
    
    # 统计参数量
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"总参数量: {total_params:,}")
    print(f"可训练参数量: {trainable_params:,}")
    
    # 创建迁移学习器
    transfer = CrossDomainTransfer(
        model=model,
        source_dataset=source_dataset,
        target_dataset=target_dataset,
        source_val_dataset=source_val_dataset,
        config={
            'transfer_mode': args.transfer_mode,
            'source_domain': args.source_dir if args.source_dir else 'source',
            'target_domain': args.target_dir if args.target_dir else 'target'
        }
    )
    
    # 获取数据加载器
    source_loader, source_val_loader, target_support_loader, target_query_loader = transfer.get_data_loaders(
        batch_size=args.batch_size,
        shots_per_class=args.shots_per_class,
        use_few_shot=args.use_few_shot
    )
    
    # 根据迁移模式选择训练方法
    if args.transfer_mode == 'fine_tune':
        # 微调模式
        history = transfer.train_fine_tune(
            target_support_loader=target_support_loader,
            target_query_loader=target_query_loader,
            num_epochs=args.num_epochs,
            lr=args.lr,
            lr_backbone=args.lr_backbone,
            save_dir=args.save_dir,
            verbose=True
        )
    elif args.transfer_mode == 'domain_adversarial':
        # 域对抗模式
        history = transfer.train_domain_adversarial(
            source_loader=source_loader,
            target_support_loader=target_support_loader,
            target_query_loader=target_query_loader,
            source_val_loader=source_val_loader,
            num_epochs=args.num_epochs,
            lr=args.lr,
            domain_lambda=args.domain_lambda,
            save_dir=args.save_dir,
            verbose=True
        )
    else:
        # 默认使用微调
        history = transfer.train_fine_tune(
            target_support_loader=target_support_loader,
            target_query_loader=target_query_loader,
            num_epochs=args.num_epochs,
            lr=args.lr,
            lr_backbone=args.lr_backbone,
            save_dir=args.save_dir,
            verbose=True
        )
    
    print("\n跨区域迁移学习完成!")
    print(f"最佳目标域准确率: {transfer.best_target_acc:.2f}%")


if __name__ == "__main__":
    main()
