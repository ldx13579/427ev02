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
from datetime import datetime

# 添加项目根目录到路径
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import Config, AugmentationConfig
from data.dataset import RemoteSensingDataset, get_data_loader
from data.transforms import get_transform
from models.resnet import build_model

def set_seed(seed):
    """设置随机种子，确保可复现性"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class EarlyStopping:
    """早停机制，防止过拟合"""
    
    def __init__(self, patience=10, min_delta=0.001, mode='max'):
        """
        初始化早停机制
        
        Args:
            patience: 容忍多少个epoch没有改善
            min_delta: 最小改善阈值
            mode: 'max' 表示指标越大越好（如准确率），'min' 表示越小越好（如损失）
        """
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
        """
        检查是否需要早停
        
        Args:
            score: 当前epoch的指标值
        
        Returns:
            是否需要早停
        """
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
    
    def should_save(self, score):
        """
        检查是否应该保存模型
        
        Args:
            score: 当前epoch的指标值
        
        Returns:
            是否应该保存模型
        """
        if self.best_score is None:
            return True
        
        if self.is_better(score, self.best_score):
            return True
        return False

class Trainer:
    """模型训练器"""
    
    def __init__(self, config, train_loader, val_loader, model, device, class_names=None):
        """
        初始化训练器
        
        Args:
            config: 配置对象
            train_loader: 训练数据加载器
            val_loader: 验证数据加载器
            model: 模型
            device: 设备
            class_names: 类别名称列表
        """
        self.config = config
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.model = model
        self.device = device
        self.class_names = class_names if class_names is not None else getattr(config, 'CLASSES', None)
        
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
        
        # 训练历史
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': [],
            'learning_rate': []
        }
        
        # 最佳验证准确率
        self.best_val_acc = 0.0
        
        # 当前epoch
        self.current_epoch = 0
    
    def _setup_optimizer(self):
        """设置优化器"""
        config = self.config
        
        # 为骨干网络和分类头设置不同的学习率
        param_groups = self.model.get_param_groups(
            lr_backbone=config.LEARNING_RATE * 0.1,
            lr_classifier=config.LEARNING_RATE
        )
        
        # 使用AdamW优化器，包含权重衰减
        self.optimizer = optim.AdamW(
            param_groups,
            lr=config.LEARNING_RATE,
            weight_decay=config.L2_REGULARIZATION
        )
        
        # 使用交叉熵损失函数
        self.criterion = nn.CrossEntropyLoss()
        
        # 设置学习率调度器
        # 方案1: ReduceLROnPlateau - 当验证指标不再改善时降低学习率
        self.scheduler = ReduceLROnPlateau(
            self.optimizer,
            mode='max',
            factor=0.5,
            patience=5,
            verbose=True,
            min_lr=1e-7
        )
        
        # 方案2: CosineAnnealingLR - 余弦退火学习率调度
        # self.scheduler = CosineAnnealingLR(
        #     self.optimizer,
        #     T_max=config.NUM_EPOCHS,
        #     eta_min=1e-7
        # )
    
    def train_epoch(self):
        """训练一个epoch"""
        self.model.train()
        total_loss = 0.0
        correct = 0
        total = 0
        
        pbar = tqdm(self.train_loader, desc=f"训练 Epoch {self.current_epoch+1}/{self.config.NUM_EPOCHS}")
        
        for batch_idx, (images, labels) in enumerate(pbar):
            images = images.to(self.device)
            labels = labels.to(self.device)
            
            # 前向传播
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)
            
            # 反向传播和优化
            self.optimizer.zero_grad()
            loss.backward()
            
            # 梯度裁剪，防止梯度爆炸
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
            pbar.set_postfix({
                '损失': f'{avg_loss:.4f}',
                '准确率': f'{avg_acc:.2f}%'
            })
        
        # 计算平均损失和准确率
        train_loss = total_loss / len(self.train_loader)
        train_acc = 100. * correct / total
        
        return train_loss, train_acc
    
    def validate(self):
        """验证模型"""
        self.model.eval()
        total_loss = 0.0
        correct = 0
        total = 0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="验证")
            
            for batch_idx, (images, labels) in enumerate(pbar):
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # 前向传播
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
    
    def save_checkpoint(self, epoch, val_acc, is_best=False, class_names=None):
        """
        保存模型检查点
        
        Args:
            epoch: 当前epoch
            val_acc: 验证准确率
            is_best: 是否是最佳模型
            class_names: 类别名称列表
        """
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
            'class_names': class_names if class_names is not None else getattr(self.config, 'CLASSES', None)
        }
        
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
        """
        加载模型检查点
        
        Args:
            checkpoint_path: 检查点路径
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        # 加载模型权重（失败只记警告，不中断）
        try:
            self.model.load_state_dict(checkpoint['model_state_dict'])
            print("模型权重加载成功")
        except Exception as e:
            print(f"警告: 加载模型权重时出错: {e}")
            print("将继续使用当前模型初始化权重")
        
        # 加载优化器状态（失败只记警告，不中断）
        try:
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            print("优化器状态加载成功")
        except Exception as e:
            print(f"警告: 加载优化器状态时出错: {e}")
            print("将继续使用当前优化器初始化状态")
        
        # 检查scheduler类型是否一致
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
        
        # 加载其他状态（尽量加载，失败使用默认值）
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
                'learning_rate': []
            }
        
        # 打印保存的类别名称
        saved_class_names = checkpoint.get('class_names', None)
        if saved_class_names is not None:
            print(f"检查点中保存的类别名称: {saved_class_names}")
        
        print(f"\n检查点加载完成")
        print(f"当前epoch: {self.current_epoch}")
        print(f"最佳验证准确率: {self.best_val_acc:.2f}%")
        if scheduler_loaded:
            print("学习率调度器状态已恢复")
        else:
            print("学习率调度器使用新配置（未恢复历史状态）")
    
    def save_training_history(self):
        """保存训练历史到CSV文件"""
        csv_path = os.path.join(self.config.SAVE_DIR, 'training_history.csv')
        
        with open(csv_path, 'w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f)
            
            # 写入表头
            header = ['Epoch', 'Train Loss', 'Train Accuracy (%)', 
                      'Validation Loss', 'Validation Accuracy (%)', 'Learning Rate']
            writer.writerow(header)
            
            # 写入数据
            for epoch in range(len(self.history['train_loss'])):
                row = [
                    epoch + 1,
                    f"{self.history['train_loss'][epoch]:.4f}",
                    f"{self.history['train_acc'][epoch]:.2f}",
                    f"{self.history['val_loss'][epoch]:.4f}",
                    f"{self.history['val_acc'][epoch]:.2f}",
                    f"{self.history['learning_rate'][epoch]:.2e}"
                ]
                writer.writerow(row)
        
        print(f"训练历史已保存到: {csv_path}")
    
    def train(self, resume_checkpoint=None):
        """
        训练模型
        
        Args:
            resume_checkpoint: 恢复训练的检查点路径
        """
        # 设置优化器和损失函数
        self._setup_optimizer()
        
        # 恢复训练
        if resume_checkpoint and os.path.exists(resume_checkpoint):
            self.load_checkpoint(resume_checkpoint)
        
        # 迁移学习策略：先冻结骨干网络训练分类头，再解冻微调
        if self.config.FREEZE_EPOCHS > 0 and self.current_epoch < self.config.FREEZE_EPOCHS:
            print(f"前 {self.config.FREEZE_EPOCHS} 个epoch冻结骨干网络，只训练分类头")
            self.model._freeze_backbone()
        
        print(f"开始训练，共 {self.config.NUM_EPOCHS} 个epoch")
        print(f"使用设备: {self.device}")
        print(f"学习率: {self.config.LEARNING_RATE}")
        print(f"批量大小: {self.config.BATCH_SIZE}")
        print("-" * 50)
        
        start_time = time.time()
        
        for epoch in range(self.current_epoch, self.config.NUM_EPOCHS):
            self.current_epoch = epoch
            
            # 解冻骨干网络（如果需要）
            if self.config.FREEZE_EPOCHS > 0 and epoch == self.config.FREEZE_EPOCHS:
                print(f"Epoch {epoch+1}: 解冻骨干网络，开始微调")
                self.model.unfreeze_backbone()
            
            # 训练
            train_loss, train_acc = self.train_epoch()
            
            # 验证
            val_loss, val_acc = self.validate()
            
            # 获取当前学习率
            current_lr = self.optimizer.param_groups[0]['lr']
            
            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            self.history['learning_rate'].append(current_lr)
            
            # 记录到TensorBoard
            self.writer.add_scalar('Loss/Train', train_loss, epoch)
            self.writer.add_scalar('Loss/Validation', val_loss, epoch)
            self.writer.add_scalar('Accuracy/Train', train_acc, epoch)
            self.writer.add_scalar('Accuracy/Validation', val_acc, epoch)
            self.writer.add_scalar('Learning Rate', current_lr, epoch)
            
            # 打印结果
            print(f"\nEpoch {epoch+1}/{self.config.NUM_EPOCHS}")
            print(f"训练损失: {train_loss:.4f} | 训练准确率: {train_acc:.2f}%")
            print(f"验证损失: {val_loss:.4f} | 验证准确率: {val_acc:.2f}%")
            print(f"学习率: {current_lr:.2e}")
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
            self.save_checkpoint(epoch, val_acc, is_best, class_names=self.class_names)
            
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

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='基于ResNet的遥感图像地物分类训练')
    parser.add_argument('--config', type=str, default=None, help='配置文件路径')
    parser.add_argument('--resume', type=str, default=None, help='恢复训练的检查点路径')
    parser.add_argument('--gpu', type=int, default=0, help='GPU设备ID')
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
    
    # 构建模型
    print("\n构建模型...")
    model = build_model(
        num_classes=Config.NUM_CLASSES,
        pretrained=Config.USE_PRETRAINED,
        freeze_backbone=Config.FREEZE_BACKBONE,
        dropout_rate=Config.DROPOUT_RATE,
        num_channels=Config.NUM_CHANNELS
    )
    
    model = model.to(device)
    
    # 打印模型信息
    print(f"模型参数数量: {sum(p.numel() for p in model.parameters()):,}")
    print(f"可训练参数数量: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    
    # 获取类别名称
    class_names = train_dataset.get_class_names()
    print(f"训练数据类别名称: {class_names}")
    
    # 创建训练器
    trainer = Trainer(
        config=Config,
        train_loader=train_loader,
        val_loader=val_loader,
        model=model,
        device=device,
        class_names=class_names
    )
    
    # 开始训练
    history = trainer.train(resume_checkpoint=args.resume)
    
    print("\n训练完成！")
    print(f"最佳验证准确率: {trainer.best_val_acc:.2f}%")

if __name__ == "__main__":
    main()
