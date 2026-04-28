import os
import sys
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau, CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from tqdm import tqdm
import time
import csv
import json
from datetime import datetime
from collections import defaultdict

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import (
    Config, 
    DynamicConfig, 
    SpectralConfig, 
    FewShotConfig,
    MODEL_CONFIGS
)
from data.dataset import RemoteSensingDataset, get_data_loader
from data.transforms import get_transform
from models.resnet import build_model
from models.dynamic_resnet import build_dynamic_model, DynamicResNet50


def set_seed(seed):
    """设置随机种子"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class EarlyStopping:
    """早停机制"""
    
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        
        if mode == 'max':
            self.is_better = lambda score, best: score > best + min_delta
        else:
            self.is_better = lambda score, best: score < best - min_delta
    
    def __call__(self, score):
        if self.best_score is None:
            self.best_score = score
            return False
        
        if self.is_better(score, self.best_score):
            self.best_score = score
            self.counter = 0
            return False
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
                return True
            return False


class TemperatureScheduler:
    """Gumbel-Softmax 温度调度器"""
    
    def __init__(self, init_temp=1.0, min_temp=0.3, decay_rate=0.95, anneal_every=1):
        """
        初始化温度调度器
        
        Args:
            init_temp: 初始温度
            min_temp: 最小温度
            decay_rate: 衰减率
            anneal_every: 每隔多少个epoch衰减一次
        """
        self.init_temp = init_temp
        self.min_temp = min_temp
        self.decay_rate = decay_rate
        self.anneal_every = anneal_every
        self.current_temp = init_temp
        self.epoch_count = 0
    
    def step(self, epoch=None):
        """更新温度"""
        if epoch is not None:
            self.epoch_count = epoch
        else:
            self.epoch_count += 1
        
        if self.epoch_count % self.anneal_every == 0:
            self.current_temp = max(
                self.min_temp,
                self.init_temp * (self.decay_rate ** self.epoch_count)
            )
        
        return self.current_temp
    
    def get_temp(self):
        """获取当前温度"""
        return self.current_temp
    
    def set_model_temperature(self, model):
        """设置模型中所有路由网络的温度"""
        for name, module in model.named_modules():
            if hasattr(module, 'temperature') and hasattr(module, 'router'):
                module.router.temperature = self.current_temp
            elif hasattr(module, 'log_temp'):
                # 可学习温度参数不需要手动设置
                pass


class DynamicTrainer:
    """动态模型训练器"""
    
    def __init__(
        self,
        config,
        train_loader,
        val_loader,
        model,
        device,
        model_type='dynamic',
        class_names=None
    ):
        """
        初始化训练器
        
        Args:
            config: 配置对象
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            model: 模型
            device: 设备
            model_type: 模型类型
            class_names: 类别名称
        """
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model
        self.device = device
        self.model_type = model_type
        self.class_names = class_names
        
        # 创建保存目录
        os.makedirs(config.SAVE_DIR, exist_ok=True)
        
        # 初始化TensorBoard
        self.writer = SummaryWriter(os.path.join(config.SAVE_DIR, 'tensorboard'))
        
        # 初始化早停机制
        self.early_stopping = EarlyStopping(
            patience=config.EARLY_STOPPING_PATIENCE,
            min_delta=0.001,
            mode='max'
        )
        
        # 温度调度器（仅用于动态模型）
        if model_type in ['dynamic', 'dynamic_spectral']:
            self.temp_scheduler = TemperatureScheduler(
                init_temp=getattr(config, 'GUMBEL_TEMPERATURE', 1.0),
                min_temp=getattr(config, 'GUMBEL_MIN_TEMPERATURE', 0.3),
                decay_rate=getattr(config, 'TEMPERATURE_ANNEAL_RATE', 0.95)
            )
        else:
            self.temp_scheduler = None
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': [],
            'temperature': [],
            'skip_rate': []
        }
        
        # 最佳验证准确率
        self.best_val_acc = 0.0
        
        # 当前epoch
        self.current_epoch = 0
        
        # 模型统计
        self.model_stats = model.count_parameters() if hasattr(model, 'count_parameters') else {}
    
    def _setup_optimizer(self):
        """设置优化器"""
        config = self.config
        
        # 根据模型类型设置参数组
        if hasattr(self.model, 'get_param_groups'):
            # 动态模型有特殊的参数分组
            param_groups = self.model.get_param_groups(
                lr_backbone=getattr(config, 'LR_BACKBONE', 1e-5),
                lr_classifier=getattr(config, 'LR_CLASSIFIER', 1e-4),
                lr_dynamic=getattr(config, 'LR_DYNAMIC', 1e-4)
            )
        else:
            # 普通模型：手动分离骨干网络和分类头参数，包成列表
            backbone_params = []
            classifier_params = []
            
            for name, param in self.model.named_parameters():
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
                param_groups = [{'params': list(self.model.parameters()), 'lr': config.LEARNING_RATE}]
            
            print(f"普通模型参数分组: 骨干网络 {len(backbone_params)} 个参数组, 分类头 {len(classifier_params)} 个参数组")
        
        # 使用AdamW优化器
        self.optimizer = optim.AdamW(
            param_groups,
            lr=config.LEARNING_RATE,
            weight_decay=config.L2_REGULARIZATION
        )
        
        # 损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 学习率调度器
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-7
        )
    
    def train_epoch(self, hard=True):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # 重置动态统计
        if hasattr(self.model, 'reset_dynamic_stats'):
            self.model.reset_dynamic_stats()
        
        pbar = tqdm(self.train_loader, desc=f"训练 Epoch {self.current_epoch+1}/{self.config.NUM_EPOCHS}")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            if self.model_type in ['dynamic', 'dynamic_spectral'] and hasattr(self.model, 'forward'):
                # 动态模型需要传递 hard 参数
                outputs = self.model(images, hard=hard)
            else:
                outputs = self.model(images)
            
            loss = self.criterion(outputs, labels)
            
            # 反向传播
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            # 统计
            total_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
            # 更新进度条
            avg_loss = total_loss / (batch_idx + 1)
            avg_acc = 100. * correct / total
            
            postfix = {
                '损失': f'{avg_loss:.4f}',
                '准确率': f'{avg_acc:.2f}%'
            }
            
            # 添加温度信息
            if self.temp_scheduler is not None:
                postfix['温度'] = f'{self.temp_scheduler.get_temp():.3f}'
            
            pbar.set_postfix(postfix)
        
        # 计算平均损失和准确率
        train_loss = total_loss / len(self.train_loader)
        train_acc = 100. * correct / total
        
        # 获取跳过率
        skip_rate = 0.0
        if hasattr(self.model, 'get_dynamic_stats'):
            stats = self.model.get_dynamic_stats()
            if stats:
                total_skip = sum(s['skip_count'] for s in stats)
                total_exec = sum(s['total_count'] for s in stats)
                if total_exec > 0:
                    skip_rate = total_skip / total_exec
        
        return train_loss, train_acc, skip_rate
    
    def validate(self, hard=True):
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        # 重置动态统计
        if hasattr(self.model, 'reset_dynamic_stats'):
            self.model.reset_dynamic_stats()
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="验证")
            
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
                if self.model_type in ['dynamic', 'dynamic_spectral'] and hasattr(self.model, 'forward'):
                    outputs = self.model(images, hard=hard)
                else:
                    outputs = self.model(images)
                
                loss = self.criterion(outputs, labels)
                
                # 统计
                total_loss += loss.item()
                _, predicted = outputs.max(1)
                total += labels.size(0)
                correct += predicted.eq(labels).sum().item()
                
                # 更新进度条
                avg_loss = total_loss / (batch_idx + 1)
                avg_acc = 100. * correct / total
                pbar.set_postfix({
                    '损失': f'{avg_loss:.4f}',
                    '准确率': f'{avg_acc:.2f}%'
                })
        
        # 计算平均损失和准确率
        val_loss = total_loss / len(self.val_loader)
        val_acc = 100. * correct / total
        
        return val_loss, val_acc
    
    def save_checkpoint(self, epoch, val_acc, is_best=False):
        """保存模型检查点"""
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'scheduler_type': type(self.scheduler).__name__,
            'val_acc': val_acc,
            'best_val_acc': self.best_val_acc,
            'history': self.history,
            'config': self.config,
            'class_names': self.class_names,
            'model_type': self.model_type,
            'model_stats': self.model_stats
        }
        
        # 保存温度调度器状态（如果有）
        if self.temp_scheduler is not None:
            checkpoint['temperature'] = self.temp_scheduler.get_temp()
            checkpoint['temp_epoch'] = self.temp_scheduler.epoch_count
        
        # 保存最新模型
        latest_path = os.path.join(self.config.SAVE_DIR, 'latest_checkpoint.pth')
        torch.save(checkpoint, latest_path)
        
        # 保存最佳模型
        if is_best:
            best_path = os.path.join(self.config.SAVE_DIR, 'best_model.pth')
            torch.save(checkpoint, best_path)
            print(f"最佳模型已保存到: {best_path}")
        
        print(f"检查点已保存到: {latest_path}")
    
    def load_checkpoint(self, checkpoint_path):
        """加载模型检查点"""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载模型权重
        try:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("模型权重加载成功")
        except Exception as e:
            print(f"警告: 加载模型权重时出错: {e}")
            print("将继续使用当前模型初始化权重")
        
        # 加载优化器状态
        try:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("优化器状态加载成功")
        except Exception as e:
            print(f"警告: 加载优化器状态时出错: {e}")
            print("将继续使用当前优化器初始化状态")
        
        # 检查并加载scheduler状态（失败只记警告，不影响整体加载）
        current_scheduler_type = type(self.scheduler).__name__
        saved_scheduler_type = checkpoint.get('scheduler_type', None)
        
        scheduler_loaded = False
        
        if saved_scheduler_type is not None and saved_scheduler_type != current_scheduler_type:
            print(f"警告: 保存的scheduler类型 '{saved_scheduler_type}' 与当前配置的scheduler类型 '{current_scheduler_type}' 不一致")
            print("将按新配置重新生成scheduler，不加载保存的scheduler状态")
        else:
            # 类型一致，尝试加载scheduler状态
            try:
                if 'scheduler_state_dict' in checkpoint:
                    self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
                    scheduler_loaded = True
                    print("学习率调度器状态加载成功")
                else:
                    print("警告: 检查点中未找到scheduler状态")
            except Exception as e:
                print(f"警告: 加载scheduler状态时出错: {e}")
                print("将继续使用当前新实例的scheduler，不影响训练恢复")
        
        # 加载其他状态（这些是关键信息，尽量加载）
        try:
            self.current_epoch = checkpoint['epoch'] + 1  # 从下一个epoch开始
        except Exception as e:
            print(f"警告: 加载epoch信息时出错: {e}，使用默认值 0")
            self.current_epoch = 0
        
        try:
            self.best_val_acc = checkpoint['best_val_acc']
        except Exception as e:
            print(f"警告: 加载最佳验证准确率时出错: {e}，使用默认值 0.0")
            self.best_val_acc = 0.0
        
        try:
            self.history = checkpoint['history']
        except Exception as e:
            print(f"警告: 加载训练历史时出错: {e}，使用空历史")
            self.history = {
                'train_loss': [], 'train_acc': [],
                'val_loss': [], 'val_acc': [],
                'learning_rate': [], 'temperature': [], 'skip_rate': []
            }
        
        # 恢复温度调度器（动态模型专用）
        if self.temp_scheduler is not None:
            try:
                if 'temperature' in checkpoint:
                    self.temp_scheduler.current_temp = checkpoint['temperature']
                if 'temp_epoch' in checkpoint:
                    self.temp_scheduler.epoch_count = checkpoint['temp_epoch']
                print("温度调度器状态恢复成功")
            except Exception as e:
                print(f"警告: 恢复温度调度器时出错: {e}，将使用默认温度设置")
        
        print(f"\n检查点加载完成")
        print(f"当前epoch: {self.current_epoch}")
        print(f"最佳验证准确率: {self.best_val_acc:.2f}%")
        if scheduler_loaded:
            print("学习率调度器状态已恢复")
        else:
            print("学习率调度器使用新配置（未恢复历史状态）")
    
    def save_training_history(self):
        """保存训练历史"""
        csv_path = os.path.join(self.config.SAVE_DIR, 'training_history.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 表头
            header = ['Epoch', 'Train Loss', 'Train Accuracy (%)', 
                      'Validation Loss', 'Validation Accuracy (%)', 
                      'Learning Rate']
            
            if self.model_type in ['dynamic', 'dynamic_spectral']:
                header.extend(['Temperature', 'Skip Rate'])
            
            writer.writerow(header)
            
            # 数据
            for epoch in range(len(self.history['train_loss'])):
                row = [
                    epoch + 1,
                    f"{self.history['train_loss'][epoch]:.4f}",
                    f"{self.history['train_acc'][epoch]:.2f}",
                    f"{self.history['val_loss'][epoch]:.4f}",
                    f"{self.history['val_acc'][epoch]:.2f}",
                    f"{self.history['learning_rate'][epoch]:.2e}"
                ]
                
                if self.model_type in ['dynamic', 'dynamic_spectral']:
                    if epoch < len(self.history['temperature']):
                        row.append(f"{self.history['temperature'][epoch]:.3f}")
                    else:
                        row.append('N/A')
                    
                    if epoch < len(self.history['skip_rate']):
                        row.append(f"{self.history['skip_rate'][epoch]:.4f}")
                    else:
                        row.append('N/A')
                
                writer.writerow(row)
        
        print(f"训练历史已保存到: {csv_path}")
    
    def train(self, resume_checkpoint=None):
        """训练模型"""
        # 设置优化器和损失函数
        self._setup_optimizer()
        
        # 恢复训练
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            self.load_checkpoint(resume_checkpoint)
        
        # 打印模型统计
        print(f"\n模型类型: {self.model_type}")
        print(f"模型统计:")
        for key, value in self.model_stats.items():
            print(f"  {key}: {value:,}")
        
        print(f"\n开始训练，共 {self.config.NUM_EPOCHS} 个epoch")
        print(f"使用设备: {self.device}")
        print("-" * 50)
        
        start_time = time.time()
        
        for epoch in range(self.current_epoch, self.config.NUM_EPOCHS):
            self.current_epoch = epoch
            
            # 更新温度
            current_temp = 1.0
            if self.temp_scheduler is not None:
                current_temp = self.temp_scheduler.step()
            
            # 训练
            train_loss, train_acc, skip_rate = self.train_epoch(
                hard=getattr(DynamicConfig, 'HARD_TRAINING', True)
            )
            
            # 验证
            val_loss, val_acc = self.validate(
                hard=getattr(DynamicConfig, 'HARD_INFERENCE', True)
            )
            
            # 获取当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            if self.model_type in ['dynamic', 'dynamic_spectral']:
                self.history['temperature'].append(current_temp)
                self.history['skip_rate'].append(skip_rate)
            
            # 记录到TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Validation', val_acc, epoch)
            self.writer.add_scalar('Learning Rate', current_lr, epoch)
            
            if self.model_type in ['dynamic', 'dynamic_spectral']:
                self.writer.add_scalar('Temperature', current_temp, epoch)
                self.writer.add_scalar('Skip Rate', skip_rate, epoch)
            
            # 打印结果
            print(f"\nEpoch {epoch+1}/{self.config.NUM_EPOCHS}")
            print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}%")
            print(f"验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.2f}%")
            print(f"学习率: {current_lr:.2e}")
            
            if self.model_type in ['dynamic', 'dynamic_spectral']:
                print(f"温度: {current_temp:.3f} | 跳过率: {skip_rate:.4f}")
            
            print("-" * 50)
            
            # 更新学习率调度器
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(val_acc)
            else:
                self.scheduler.step()
            
            # 检查是否是最佳模型
            is_best = val_acc > self.best_val_acc
            if is_best:
                self.best_val_acc = val_acc
                print(f"新的最佳验证准确率: {self.best_val_acc:.2f}%")
            
            # 保存检查点
            self.save_checkpoint(epoch, val_acc, is_best)
            
            # 检查早停
            if self.early_stopping(val_acc):
                print(f"早停触发，已连续 {self.config.EARLY_STOPPING_PATIENCE} 个epoch没有改善")
                print(f"最佳验证准确率: {self.best_val_acc:.2f}%")
                break
        
        # 训练结束
        total_time = time.time() - start_time
        print(f"\n训练完成！")
        print(f"总训练时间: {total_time/3600:.2f} 小时")
        print(f"最佳验证准确率: {self.best_val_acc:.2f}%")
        
        # 保存训练历史
        self.save_training_history()
        
        # 关闭TensorBoard writer
        self.writer.close()
        
        return self.history


def create_model(model_type, config, num_classes, num_channels=3, pretrained=True):
    """
    根据模型类型创建模型
    
    Args:
        model_type: 模型类型
        config: 配置
        num_classes: 类别数
        num_channels: 输入通道数
        pretrained: 是否使用预训练
    
    Returns:
        模型实例
    """
    if model_type == 'baseline':
        # 原始 ResNet-50
        model = build_model(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=config.FREEZE_BACKBONE,
            dropout_rate=config.DROPOUT_RATE,
            num_channels=num_channels
        )
    else:
        # 动态模型
        model_config = MODEL_CONFIGS.get(model_type, MODEL_CONFIGS['dynamic'])
        
        model = build_dynamic_model(
            num_classes=num_classes,
            pretrained=pretrained,
            freeze_backbone=config.FREEZE_BACKBONE,
            dropout_rate=config.DROPOUT_RATE,
            num_channels=num_channels,
            use_dynamic_depth=model_config['use_dynamic_depth'],
            use_spectral_attention=model_config['use_spectral_attention'],
            spectral_attention_on_input=getattr(config, 'SPECTRAL_ATTENTION_ON_INPUT', True),
            reduction_ratio=getattr(config, 'DYNAMIC_REDUCTION_RATIO', 16),
            temperature=getattr(config, 'GUMBEL_TEMPERATURE', 1.0)
        )
    
    return model


def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='动态深度ResNet训练')
    parser.add_argument('--model_type', type=str, default='dynamic_spectral',
                        choices=['baseline', 'dynamic', 'spectral', 'dynamic_spectral'],
                        help='模型类型')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    parser.add_argument('--gpu', type=int, default=0, help='GPU设备ID')
    parser.add_argument('--save_dir', type=str, default=None, help='保存目录')
    args = parser.parse_args()
    
    # 设置随机种子
    set_seed(Config.SEED)
    
    # 设置设备
    if Config.DEVICE == 'cuda' and torch.cuda.is_available():
        device = torch.device(f'cuda:{args.gpu}')
        print(f"使用GPU: {torch.cuda.get_device_name(args.gpu)}")
    else:
        device = torch.device('cpu')
        print("使用CPU")
    
    # 修改保存目录（根据模型类型）
    if args.save_dir:
        Config.SAVE_DIR = args.save_dir
    else:
        Config.SAVE_DIR = os.path.join(Config.ROOT_DIR, 'results', args.model_type)
    
    print(f"模型类型: {args.model_type}")
    print(f"保存目录: {Config.SAVE_DIR}")
    
    # 准备数据
    print("\n准备数据...")
    
    # 训练数据
    train_transform = get_transform(
        image_size=Config.IMAGE_SIZE,
        is_train=True,
        use_augmentation=Config.USE_DATA_AUGMENTATION,
        use_albumentations=False
    )
    
    train_dataset = RemoteSensingDataset(
        root_dir=Config.TRAIN_DIR,
        transform=train_transform,
        is_train=True,
        num_channels=Config.NUM_CHANNELS
    )
    
    # 验证数据
    val_transform = get_transform(
        image_size=Config.IMAGE_SIZE,
        is_train=False,
        use_augmentation=False,
        use_albumentations=False
    )
    
    val_dataset = RemoteSensingDataset(
        root_dir=Config.VAL_DIR,
        transform=val_transform,
        is_train=False,
        num_channels=Config.NUM_CHANNELS
    )
    
    # 创建数据加载器
    train_loader = get_data_loader(
        train_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=True,
        num_workers=4,
        pin_memory=True
    )
    
    val_loader = get_data_loader(
        val_dataset,
        batch_size=Config.BATCH_SIZE,
        shuffle=False,
        num_workers=4,
        pin_memory=True
    )
    
    # 获取类别名称
    class_names = train_dataset.get_class_names()
    print(f"训练数据类别名称: {class_names}")
    
    # 构建模型
    print("\n构建模型...")
    model = create_model(
        model_type=args.model_type,
        config=Config,
        num_classes=Config.NUM_CLASSES,
        num_channels=Config.NUM_CHANNELS,
        pretrained=Config.USE_PRETRAINED
    )
    
    model = model.to(device)
    
    # 打印模型信息
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 创建训练器
    trainer = DynamicTrainer(
        config=Config,
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        device=device,
        model_type=args.model_type,
        class_names=class_names
    )
    
    # 开始训练
    history = trainer.train(resume_checkpoint=args.resume)
    
    print("\n训练完成！")
    print(f"最佳验证准确率: {trainer.best_val_acc:.2f}%")


if __name__ == "__main__":
    main()
