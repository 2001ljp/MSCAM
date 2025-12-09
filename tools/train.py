import argparse
import copy
import os
import os.path as osp
import time
import sys
sys.path.insert(0, os.path.abspath('.'))

import mmcv
import torch
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from pathlib import Path  # 添加Path导入，用于文件路径操作
import json
import matplotlib.pyplot as plt
import numpy as np
import cv2
from datetime import datetime
import re

# 从 mmengine 导入必要的模块
from mmengine.config import Config, DictAction
from mmengine.dist import init_dist, get_dist_info
from mmengine.logging import MMLogger
from mmengine.runner import Runner, set_random_seed
from mmengine.utils import get_git_hash
from mmengine.optim import build_optim_wrapper, OptimWrapper
from mmengine.hooks import Hook  # 需要导入Hook基类
from mmseg.evaluation.custom_metrics import SegmentationMetrics
from mmcv.cnn import get_model_complexity_info
from mmseg.core.evaluation import mean_iou, mean_dice

# 为新版 mmsegmentation 导入正确的模块
try:
    # 尝试旧版导入方式
    from mmseg.datasets import build_dataset
except ImportError:
    # 使用新版导入方式
    from mmseg.registry import DATASETS
    from mmengine.registry import build_from_cfg
    
    # 定义兼容性函数
    def build_dataset(cfg, default_args=None):
        """构建数据集的兼容性函数"""
        return build_from_cfg(cfg, DATASETS, default_args)

from mmseg import __version__
from mmseg.utils import collect_env
from mmseg.models import build_segmentor
# 在 train.py 开头添加 ↓
from mmseg.models.backbones import mit_b0  # 关键导入，注册 mit_b0


# 在所有导入之后，main()之前
from mmengine.registry import METRICS

# 避免重复注册导致的告警，只在缺失时注册
try:
    from mmseg.evaluation import IoUMetric
    if 'IoUMetric' not in METRICS.module_dict:
        METRICS.register_module(name='IoUMetric', module=IoUMetric)
except Exception as e:
    print(f"兼容性注册失败: {e}")


# 将TensorboardHook类定义放在main()函数外部:
class TensorboardHook(Hook):
    """使用TensorBoard记录训练过程并显示进度条"""
    
    def __init__(self, log_dir):
        self.writer = SummaryWriter(log_dir)
        self.step = 0
        self.iter_interval = 50  # 完全按照50次迭代间隔处理
        self.pbar = None
        # 添加速度监控变量
        self.last_time = time.time()
        self.epoch = 0
        
    def before_run(self, runner):
        """训练开始前准备工作"""
        # 获取数据集大小
        if hasattr(runner, 'train_dataloader') and hasattr(runner.train_dataloader, 'dataset'):
            self.dataset_size = len(runner.train_dataloader.dataset)
        else:
            self.dataset_size = 0
        
        # 获取批次大小
        if hasattr(runner.train_dataloader, 'batch_size'):
            self.batch_size = runner.train_dataloader.batch_size
        else:
            self.batch_size = 2
        
        # 计算正确的迭代次数
        if self.dataset_size > 0 and self.batch_size > 0:
            # 计算每个epoch的实际迭代次数
            iters_per_epoch = self.dataset_size // self.batch_size
            self.total_epochs = runner.train_loop.max_iters // iters_per_epoch
            
            # 创建进度条时使用正确的格式
            total_iters = runner.train_loop.max_iters
            self.pbar = tqdm(total=total_iters, 
                            desc="Training", 
                            bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]',
                            mininterval=5.0)  # 至少5秒更新一次
            
            print(f"训练开始: 共{total_iters}次迭代，约{self.total_epochs}个epochs")
            print(f"数据集大小: {self.dataset_size}, 批次大小: {self.batch_size}")
            print(f"每个epoch迭代次数: {iters_per_epoch}")
        else:
            self.pbar = tqdm(total=runner.train_loop.max_iters, desc="Training")
        
        self.start_time = time.time()
        self.current_epoch = 0
        self.last_epoch_iter = 0
    
    def after_train_iter(self, runner, batch_idx=None, data_batch=None, outputs=None):
        """优化的迭代记录函数，提供清晰格式"""
        self.step += 1
        
        # 计算当前epoch - 基于正确的iters_per_epoch
        if hasattr(self, 'dataset_size') and self.dataset_size > 0:
            iters_per_epoch = self.dataset_size // self.batch_size
            current_epoch = self.step // iters_per_epoch
            current_epoch_iter = self.step % iters_per_epoch
            if current_epoch_iter == 0:
                current_epoch_iter = iters_per_epoch
            
            # 检测epoch变化
            if current_epoch > self.current_epoch:
                self.current_epoch = current_epoch
                self.last_epoch_iter = 0
                print(f"\n开始Epoch {current_epoch+1}")
        
        # 仅在指定间隔执行操作
        if self.step % self.iter_interval == 0:
            # 收集主要指标
            loss = None
            if outputs is not None and isinstance(outputs, dict):
                for name, value in outputs.items():
                    if name == 'loss' and isinstance(value, (float, int, torch.Tensor)):
                        if isinstance(value, torch.Tensor):
                            loss = value.item()
                        else:
                            loss = value
                        # 记录到TensorBoard
                        self.writer.add_scalar('train/loss', loss, self.step)
                        break
            
            # 在这里添加速度监控代码
            if self.step % self.iter_interval == 0:
                # 计算FPS
                current_time = time.time()
                batch_time = current_time - self.last_time
                fps = self.batch_size / batch_time if batch_time > 0 else 0
                
                # 记录到TensorBoard
                self.writer.add_scalar('train/fps', fps, self.step)
                
                self.last_time = current_time
            
            # 更新进度条并显示
            if self.pbar is not None:
                self.pbar.update(self.iter_interval)
                
                # 为显示构建简洁清晰的格式
                if hasattr(self, 'dataset_size') and self.dataset_size > 0:
                    iters_per_epoch = self.dataset_size // self.batch_size
                    epoch = self.step // iters_per_epoch + 1
                    epoch_iter = self.step % iters_per_epoch
                    if epoch_iter == 0:
                        epoch_iter = iters_per_epoch
                    
                    # 构建显示格式 "Epoch: 1/200 [50/796] loss: 0.1234"
                    if self.total_epochs > 0:
                        display_str = f"Epoch: {epoch}/{self.total_epochs} [{epoch_iter}/{iters_per_epoch}]"
                    else:
                        display_str = f"Epoch: {epoch} [{epoch_iter}/{iters_per_epoch}]"
                    
                    if loss is not None:
                        display_str += f" loss: {loss:.4f}"
                    
                    # 添加ETA
                    if self.step > self.iter_interval:  # 确保有足够数据估算
                        progress = self.step / runner.train_loop.max_iters
                        elapsed = time.time() - self.start_time
                        if progress > 0:
                            eta_seconds = elapsed / progress - elapsed
                            hours = int(eta_seconds // 3600)
                            minutes = int((eta_seconds % 3600) // 60)
                            display_str += f" ETA: {hours}h{minutes}m"
                    
                    self.pbar.set_description(display_str)
                else:
                    # 简单格式
                    if loss is not None:
                        self.pbar.set_postfix_str(f"loss: {loss:.4f}")
    
    def after_train_epoch(self, runner, metrics=None):
        cur_epoch = getattr(runner, 'epoch', 0) + 1  # mmengine里epoch从0开始
        self.writer.add_scalar('train/epoch', cur_epoch, self.step)
    
    def after_val_epoch(self, runner, metrics=None):
        """验证后记录指标"""
        if hasattr(runner, 'metrics') and runner.metrics:
            for name, value in runner.metrics.items():
                self.writer.add_scalar(f'val/{name}', value, self.step)
    
    def after_run(self, runner):
        """训练结束后清理"""
        total_time = time.time() - self.start_time
        hours = int(total_time // 3600)
        minutes = int((total_time % 3600) // 60)
        seconds = int(total_time % 60)
        
        print(f"\nTraining completed in {hours}h {minutes}m {seconds}s")
        print(f"Results saved to {self.writer.log_dir}")
        
        if self.pbar is not None:
            self.pbar.close()
        self.writer.close()


class EarlyStoppingHook(Hook):
    """早停钩子：每10个epoch检查验证指标，效果降低时停止训练"""
    
    def __init__(self, monitor='val/mIoU', patience=10, min_delta=0.001, mode='max'):
        """
        Args:
            monitor: 监控的指标名称，默认监控验证集mIoU
            patience: 容忍多少个epoch指标不提升，默认10
            min_delta: 最小提升阈值，默认0.001
            mode: 'max'表示指标越大越好，'min'表示越小越好
        """
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        
        # 初始化状态变量
        self.best_score = None
        self.counter = 0
        self.epoch_history = []  # 记录每个epoch的指标值
        self.should_stop = False  # 早停标志
        
    def before_run(self, runner):
        """训练开始前初始化"""
        self.best_score = None
        self.counter = 0
        self.epoch_history = []
        self.should_stop = False
        print(f"早停监控已启动: 监控指标={self.monitor}, 容忍epoch数={self.patience}, 最小提升={self.min_delta}")
    
    def after_val_epoch(self, runner, metrics=None):
        """验证后检查是否需要早停"""
        if self.should_stop:
            return
            
        # 获取当前epoch
        current_epoch = getattr(runner, 'epoch', 0) + 1
        
        # 调试信息：打印所有可用的指标
        print(f"\n🔍 早停钩子调试信息 - Epoch {current_epoch}:")
        if metrics:
            print(f"   传入的metrics: {metrics}")
        else:
            print("   metrics为None，尝试从runner.log_buffer获取")
            if hasattr(runner, 'log_buffer') and hasattr(runner.log_buffer, 'output'):
                metrics = runner.log_buffer.output
                print(f"   从log_buffer获取的metrics: {metrics}")
        
        # 查找监控的指标
        current_score = None
        if metrics:
            # 首先尝试精确匹配
            monitor_key = self.monitor.split('/')[-1]  # 去掉'val/'前缀
            for key, value in metrics.items():
                if key == monitor_key:
                    current_score = float(value)
                    print(f"   ✅ 找到监控指标 {key}: {current_score}")
                    break
            
            # 如果没找到，尝试其他可能的键名
            if current_score is None:
                for key, value in metrics.items():
                    if 'mIoU' in key or 'IoU' in key:
                        current_score = float(value)
                        print(f"   ✅ 找到替代指标 {key}: {current_score}")
                        break
        
        if current_score is None:
            print(f"   ❌ 警告: 在验证指标中未找到监控指标 {self.monitor}")
            print(f"   可用指标: {list(metrics.keys()) if metrics else 'None'}")
            return
        
        # 记录当前epoch的指标
        self.epoch_history.append((current_epoch, current_score))
        
        # 检查是否需要早停
        if self.best_score is None:
            # 第一次验证，记录最佳分数
            self.best_score = current_score
            print(f"Epoch {current_epoch}: 首次验证，{self.monitor} = {current_score:.4f}")
        else:
            # 检查是否有提升
            if self.mode == 'max':
                improved = current_score > (self.best_score + self.min_delta)
            else:
                improved = current_score < (self.best_score - self.min_delta)
            
            if improved:
                # 有提升，重置计数器
                self.best_score = current_score
                self.counter = 0
                print(f"Epoch {current_epoch}: {self.monitor} 提升到 {current_score:.4f} (最佳)")
            else:
                # 没有提升，增加计数器
                self.counter += 1
                print(f"Epoch {current_epoch}: {self.monitor} = {current_score:.4f} (无提升, {self.counter}/{self.patience})")
                
                # 检查是否达到早停条件
                if self.counter >= self.patience:
                    print(f"\n🚨 早停触发! {self.patience}个epoch内{self.monitor}无提升")
                    print(f"最佳{self.monitor}: {self.best_score:.4f}")
                    print(f"当前{self.monitor}: {current_score:.4f}")
                    print("训练将在当前epoch结束后停止")
                    
                    # 设置早停标志
                    self.should_stop = True
                    
                    # 尝试设置训练循环的最大epoch
                    if hasattr(runner, 'train_loop'):
                        try:
                            # 尝试设置max_epochs并标记 stop_training
                            if hasattr(runner.train_loop, '_max_epochs'):
                                runner.train_loop._max_epochs = current_epoch
                            if hasattr(runner.train_loop, 'stop_training'):
                                runner.train_loop.stop_training = True
                            print(f"已设置最大训练epoch为 {current_epoch}")
                        except Exception as err:
                            print(f"无法设置max_epochs，将通过其他方式停止训练: {err}")
    
    def after_train_epoch(self, runner):
        """每个训练epoch后检查是否需要停止"""
        if self.should_stop:
            if hasattr(runner, 'train_loop') and hasattr(runner.train_loop, 'stop_training'):
                runner.train_loop.stop_training = True
            print("🛑 早停标志已设置，训练将在当前epoch结束后停止")
    
    def after_run(self, runner):
        """训练结束后输出早停统计"""
        if self.epoch_history:
            print(f"\n📊 早停统计:")
            print(f"监控指标: {self.monitor}")
            print(f"最佳分数: {self.best_score:.4f}")
            print(f"训练轮数: {len(self.epoch_history)}")
            
            # 显示指标变化趋势
            if len(self.epoch_history) > 1:
                print("指标变化趋势:")
                for epoch, score in self.epoch_history[-10:]:  # 显示最后10个epoch
                    print(f"  Epoch {epoch}: {score:.4f}")


class LogValMetricsHook(Hook):
    def after_val_epoch(self, runner, metrics=None):
        m = metrics or getattr(runner, 'metrics', {})
        if m:
            # 直接写到当前 .log 文件（与 MMLogger 使用同一日志器实例）
            MMLogger.get_current_instance().info(
                'val metrics: ' + ', '.join(f'{k}: {v:.4f}' if isinstance(v, (int, float)) else f'{k}: {v}'
                                            for k, v in m.items())
            )


class TrainingTimeHook(Hook):
    """训练时间记录Hook：记录训练开始和结束时间"""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
    
    def before_run(self, runner):
        """训练开始前记录开始时间"""
        self.start_time = time.time()
        start_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.start_time))
        print(f"🚀 训练开始时间: {start_time_str}")
        
        # 记录到日志文件
        MMLogger.get_current_instance().info(f"Training started at: {start_time_str}")
    
    def after_run(self, runner):
        """训练结束后记录结束时间和总耗时"""
        self.end_time = time.time()
        end_time_str = time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(self.end_time))
        
        if self.start_time:
            total_time = self.end_time - self.start_time
            hours = int(total_time // 3600)
            minutes = int((total_time % 3600) // 60)
            seconds = int(total_time % 60)
            
            print(f"🏁 训练结束时间: {end_time_str}")
            print(f"⏱️  训练总耗时: {hours}小时 {minutes}分钟 {seconds}秒")
            
            # 记录到日志文件
            MMLogger.get_current_instance().info(f"Training ended at: {end_time_str}")
            MMLogger.get_current_instance().info(f"Total training time: {hours}h {minutes}m {seconds}s")
        else:
            print(f"🏁 训练结束时间: {end_time_str}")
            MMLogger.get_current_instance().info(f"Training ended at: {end_time_str}")


def parse_args():
    parser = argparse.ArgumentParser(description='Train a segmentor')
    parser.add_argument('config', nargs='?', help='train config file path')
    parser.add_argument('--work-dir', help='the dir to save logs and models')
    parser.add_argument(
        '--load-from', help='the checkpoint file to load weights from')
    parser.add_argument(
        '--resume-from', help='the checkpoint file to resume from')
    parser.add_argument(
        '--no-validate',
        action='store_true',
        help='whether not to evaluate the checkpoint during training')
    parser.add_argument(
        '--dataset',
        choices=['rice', 'voc', 'drive', 'hrf', 'stare'],
        default=None,
        help='选择训练用的数据集预设；不指定则按配置文件原值')
    group_gpus = parser.add_mutually_exclusive_group()
    group_gpus.add_argument(
        '--gpus',
        type=int,
        help='number of gpus to use '
        '(only applicable to non-distributed training)')
    group_gpus.add_argument(
        '--gpu-ids',
        type=int,
        nargs='+',
        help='ids of gpus to use '
        '(only applicable to non-distributed training)')
    parser.add_argument('--seed', type=int, default=None, help='random seed')
    parser.add_argument(
        '--deterministic',
        action='store_true',
        help='whether to set deterministic options for CUDNN backend.')
    parser.add_argument(
        '--options', nargs='+', action=DictAction, help='custom options')
    parser.add_argument(
        '--launcher',
        choices=['none', 'pytorch', 'slurm', 'mpi'],
        default='none',
        help='job launcher')
    parser.add_argument('--local_rank', type=int, default=0)
    
    # ===== 平滑训练相关参数 (从 train_smooth.py 整合) =====
    parser.add_argument('--smooth-training', 
                       action='store_true',
                       help='启用平滑训练模式，使用平滑学习率策略和增强数据增强')
    parser.add_argument('--auto-smooth-config', 
                       action='store_true',
                       help='自动检测并使用平滑训练配置文件')
    parser.add_argument('--smooth-config-path',
                       default='local_configs/segformer/B1/segformer.b1.512x512.ade.160k_smooth.py',
                       help='平滑训练配置文件路径')
    # ===== 原有参数保持不变 =====
    
    args = parser.parse_args()
    if 'LOCAL_RANK' not in os.environ:
        os.environ['LOCAL_RANK'] = str(args.local_rank)

    return args


def main():
    args = parse_args()
    
    # 限制PyTorch内部线程数
    torch.set_num_threads(4)  # 调整为合适的线程数
    os.environ['OMP_NUM_THREADS'] = '4'
    os.environ['MKL_NUM_THREADS'] = '4'

    # ===== 平滑训练配置处理 (从 train_smooth.py 整合) =====
    # 如果没有提供config参数但提供了smooth-config-path，使用smooth-config-path作为config
    if not args.config and args.smooth_config_path:
        args.config = args.smooth_config_path
        print(f"🔄 使用平滑配置路径作为配置文件: {args.config}")
    
    # 检查是否需要使用平滑训练配置
    if args.smooth_training or args.auto_smooth_config:
        # 自动检测平滑配置文件
        if args.auto_smooth_config:
            # 尝试从当前配置文件路径推断平滑配置文件路径
            config_name = osp.basename(args.config)
            if 'smooth' not in config_name:
                # 如果当前配置不是平滑配置，尝试找到对应的平滑配置
                smooth_config_name = config_name.replace('.py', '_smooth.py')
                smooth_config_path = osp.join(osp.dirname(args.config), smooth_config_name)
                
                if osp.exists(smooth_config_path):
                    print(f"🔄 自动检测到平滑配置文件: {smooth_config_path}")
                    args.config = smooth_config_path
                elif osp.exists(args.smooth_config_path):
                    print(f"🔄 使用默认平滑配置文件: {args.smooth_config_path}")
                    args.config = args.smooth_config_path
                else:
                    print(f"⚠️  未找到平滑配置文件，使用原始配置: {args.config}")
            else:
                print(f"✅ 当前已是平滑配置文件: {args.config}")
        
        # 如果明确指定了平滑训练，但配置文件不是平滑的，则使用指定的平滑配置路径
        elif args.smooth_training and 'smooth' not in osp.basename(args.config):
            if osp.exists(args.smooth_config_path):
                print(f"🔄 切换到平滑训练配置: {args.smooth_config_path}")
                args.config = args.smooth_config_path
            else:
                print(f"⚠️  平滑配置文件不存在: {args.smooth_config_path}")
                print(f"   继续使用原始配置: {args.config}")
    
    # ===== 原有配置加载逻辑保持不变 =====
    cfg = Config.fromfile(args.config)
    if args.options is not None:
        cfg.merge_from_dict(args.options)
    
    # 设置 cudnn_benchmark
    if cfg.get('cudnn_benchmark', False):
        torch.backends.cudnn.benchmark = True

    # 工作目录优先级：CLI参数 > 配置文件中的设置 > 配置文件名
    if args.work_dir is not None:
        cfg.work_dir = args.work_dir
    elif cfg.get('work_dir', None) is None:
        cfg.work_dir = osp.join('./work_dirs',
                                osp.splitext(osp.basename(args.config))[0])
    
    if args.load_from is not None:
        cfg.load_from = args.load_from
    if args.resume_from is not None:
        cfg.resume_from = args.resume_from
    
    if args.gpu_ids is not None:
        cfg.gpu_ids = args.gpu_ids
    else:
        cfg.gpu_ids = range(1) if args.gpus is None else range(args.gpus)

    # 初始化分布式环境
    if args.launcher == 'none':
        distributed = False
        cfg.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    else:
        distributed = True
        init_dist(args.launcher, **cfg.dist_params)
        # 重新设置gpu_ids，适应分布式训练
        cfg.gpu_ids = range(torch.cuda.device_count())
        cfg.device = 'cuda'

    # ===== 数据集预设选择与覆盖（在保存配置与构建模型/数据集之前）=====
    if args.dataset is not None:
        presets = {
            'rice': dict(
                data_root=r'D:/LJP_works/Image segmentation/AISOA118/Rice-Leaf-Disease-Segmentation-Dataset-Code-master/RICE/data',
                img_dir='images',
                ann_dir='masks',
                train_split='train.txt',
                val_split='val.txt',
                img_suffix='.jpg',
                seg_suffix='.png',
                classes=('background', 'lesion'),
                palette=[(0, 0, 0), (0, 255, 0)],
                num_classes=2
            ),
            'voc': dict(
                data_root=r'D:/LJP_works/Image segmentation/AISOA118/Rice-Leaf-Disease-Segmentation-Dataset-Code-master/RICE/VOC2012',
                img_dir='JPEGImages',
                ann_dir='SegmentationClass',
                train_split='ImageSets/Segmentation/train.txt',
                val_split='ImageSets/Segmentation/val.txt',
                img_suffix='.jpg',
                seg_suffix='.png',
                classes=('background', 'lesion'),
                palette=[(0, 0, 0), (0, 255, 0)],
                num_classes=2
            ),
            'drive': dict(
                data_root='data/DRIVE',
                img_dir='images/training',
                ann_dir='annotations/training',
                train_split=None,
                val_split=None,
                img_suffix='.png',
                seg_suffix='.png',
                classes=('background', 'vessel'),
                palette=[(0, 0, 0), (255, 0, 0)],
                num_classes=2
            ),
            'hrf': dict(
                data_root='data/HRF',
                img_dir='images/training',
                ann_dir='annotations/training',
                train_split=None,
                val_split=None,
                img_suffix='.png',
                seg_suffix='.png',
                classes=('background', 'vessel'),
                palette=[(0, 0, 0), (255, 0, 0)],
                num_classes=2
            ),
            'stare': dict(
                data_root='data/STARE',
                img_dir='images/training',
                ann_dir='annotations/training',
                train_split=None,
                val_split=None,
                img_suffix='.png',
                seg_suffix='.png',
                classes=('background', 'vessel'),
                palette=[(0, 0, 0), (255, 0, 0)],
                num_classes=2
            )
        }
        if args.dataset in presets:
            p = presets[args.dataset]
            def apply_to(ds_dict, split_key):
                if ds_dict is None:
                    return
                ds_dict['data_root'] = p['data_root']
                ds_dict['img_dir'] = p['img_dir']
                ds_dict['ann_dir'] = p['ann_dir']
                if p[split_key] is not None:
                    ds_dict['split'] = p[split_key]
                ds_dict['img_suffix'] = p['img_suffix']
                ds_dict['seg_map_suffix'] = p['seg_suffix']
                ds_dict['classes'] = p['classes']
                ds_dict['palette'] = p['palette']
            if hasattr(cfg, 'data'):
                apply_to(cfg.data.get('train', None), 'train_split')
                apply_to(cfg.data.get('val', None), 'val_split')
                apply_to(cfg.data.get('test', None), 'val_split')
            # 同步模型头类别数
            if 'model' in cfg:
                if 'decode_head' in cfg.model:
                    cfg.model['decode_head']['num_classes'] = p['num_classes']
                if 'auxiliary_head' in cfg.model:
                    cfg.model['auxiliary_head']['num_classes'] = p['num_classes']
        else:
            print(f"⚠️ 未知的数据集预设: {args.dataset}，将忽略并使用配置文件原值。")

    # ===== 强制统一数据管道为旧范式（DefaultFormatBundle + Collect）以保持与旧数据集一致 =====
    # 说明：
    # - 有些配置可能使用了新范式的 PackSegInputs / data_preprocessor，这里在运行时做一次兼容性规范化，
    #   把末端打包步骤统一替换为旧范式，避免与当前老式 dataloader / 训练入口不匹配导致无法运行。
    # - 被替换的旧逻辑保留为注释，不删除。
    def _ensure_old_style_pipeline(pipeline):
        """将 pipeline 末尾统一为 DefaultFormatBundle + Collect(['img','gt_semantic_seg'])。
        如果是测试/推理管道，则使用 ImageToTensor(['img']) + Collect(['img'])。
        """
        if not isinstance(pipeline, list):
            return pipeline
        # 复制，避免原地修改带来副作用
        new_pipeline = []
        for step in pipeline:
            if isinstance(step, dict) and step.get('type') == 'MultiScaleFlipAug':
                # 递归处理 transforms
                msa = step.copy()
                transforms = msa.get('transforms', [])
                # 保留原 transforms 为注释（仅通过代码注释说明；实际字典无法存注释）
                # 原 transforms 可能包含 PackSegInputs；统一替换为 ImageToTensor + Collect
                new_transforms = []
                for t in transforms:
                    # 跳过新范式打包器
                    if isinstance(t, dict) and t.get('type') in ('PackSegInputs', ):
                        # 被替换：PackSegInputs -> ImageToTensor + Collect（测试）
                        # 保留说明：原 t 已跳过
                        continue
                    new_transforms.append(t)
                # 末尾补齐旧范式测试打包
                # --- 替换开始：新增旧范式测试打包 ---
                new_transforms.append(dict(type='ImageToTensor', keys=['img']))
                new_transforms.append(dict(type='Collect', keys=['img']))
                # --- 替换结束 ---
                msa['transforms'] = new_transforms
                new_pipeline.append(msa)
            else:
                # 跳过新范式打包器
                if isinstance(step, dict) and step.get('type') in ('PackSegInputs', ):
                    # 被替换：PackSegInputs -> DefaultFormatBundle + Collect（训练/验证）
                    # 保留说明：原 step 已跳过
                    continue
                new_pipeline.append(step)
        # 判断是否为测试管道（出现 MultiScaleFlipAug 或没有 LoadAnnotations 的多为测试）
        is_test_like = any(isinstance(s, dict) and s.get('type') == 'MultiScaleFlipAug' for s in new_pipeline)
        if is_test_like:
            return new_pipeline
        # 训练/验证：统一末尾为 DefaultFormatBundle + Collect(['img','gt_semantic_seg'])
        # 去除末尾可能已有的 Collect/DefaultFormatBundle，防止重复
        trimmed = []
        for s in new_pipeline:
            if isinstance(s, dict) and s.get('type') in ('Collect', 'DefaultFormatBundle'):
                # 被替换的旧尾部步骤将被统一替换，原始存在的此处不再保留
                continue
            trimmed.append(s)
        # --- 替换开始：新增旧范式训练/验证打包 ---
        trimmed.append(dict(type='DefaultFormatBundle'))
        trimmed.append(dict(type='Collect', keys=['img', 'gt_semantic_seg']))
        # --- 替换结束 ---
        return trimmed

    def _normalize_data_cfg_to_old_style(data_cfg):
        if not isinstance(data_cfg, dict):
            return
        # train
        train_cfg = data_cfg.get('train', None)
        if isinstance(train_cfg, dict) and 'pipeline' in train_cfg:
            # 原：使用原 pipeline（可能包含 PackSegInputs）
            # 现：强制替换为旧范式尾部
            train_cfg['pipeline'] = _ensure_old_style_pipeline(train_cfg['pipeline'])
        # val
        val_cfg = data_cfg.get('val', None)
        if isinstance(val_cfg, dict) and 'pipeline' in val_cfg:
            val_cfg['pipeline'] = _ensure_old_style_pipeline(val_cfg['pipeline'])
        # test
        test_cfg = data_cfg.get('test', None)
        if isinstance(test_cfg, dict) and 'pipeline' in test_cfg:
            test_cfg['pipeline'] = _ensure_old_style_pipeline(test_cfg['pipeline'])

    # 原：直接使用配置中的 pipeline，可能是新老范式混用，导致不兼容
    # 现：统一规范为旧范式，确保与当前训练脚本兼容可跑
    if hasattr(cfg, 'data'):
        _normalize_data_cfg_to_old_style(cfg.data)

    # 创建工作目录
    os.makedirs(osp.abspath(cfg.work_dir), exist_ok=True)
    
    # 保存配置文件
    cfg.dump(osp.join(cfg.work_dir, osp.basename(args.config)))
    
    # 初始化日志
    timestamp = time.strftime('%Y%m%d_%H%M%S', time.localtime())
    # 注意：MMEngine的Runner会自动创建以时间戳命名的子目录
    # 所以日志文件路径应该是：work_dir/timestamp/timestamp.log
    log_file = osp.join(cfg.work_dir, timestamp, f'{timestamp}.log')
    
    # 确保日志文件目录存在
    os.makedirs(osp.dirname(log_file), exist_ok=True)
    
    # 使用 MMLogger
    logger = MMLogger.get_instance(
        name='mmseg', log_file=log_file, log_level=cfg.log_level)
    
    # 打印日志文件位置信息
    print(f"📝 日志文件将保存到: {log_file}")
    print(f"📁 工作目录: {cfg.work_dir}")
    print(f"🕐 时间戳: {timestamp}")

    # 记录元信息
    meta = dict()
    
    # 记录环境信息
    env_info_dict = collect_env()
    env_info = '\n'.join([f'{k}: {v}' for k, v in env_info_dict.items()])
    dash_line = '-' * 60 + '\n'
    logger.info('Environment info:\n' + dash_line + env_info + '\n' +
                dash_line)
    meta['env_info'] = env_info

    # 记录基本信息
    logger.info(f'Distributed training: {distributed}')
    logger.info(f'Config:\n{cfg.pretty_text}')

    # 设置随机种子
    if args.seed is not None:
        logger.info(f'Set random seed to {args.seed}, deterministic: '
                    f'{args.deterministic}')
        set_random_seed(args.seed, deterministic=args.deterministic)
    cfg.seed = args.seed
    meta['seed'] = args.seed
    meta['exp_name'] = osp.basename(args.config)

    # 构建模型
    base_model = build_segmentor(
        cfg.model,
        train_cfg=cfg.get('train_cfg'),
        test_cfg=cfg.get('test_cfg'))

    # 使用包装器包装模型
    from mmseg.models.wrapper import ModelWrapper
    model = ModelWrapper(base_model)

    # 在这里添加模型复杂度评估代码
    def count_parameters(model):
        """计算模型参数量"""
        total_params = sum(p.numel() for p in model.parameters())  # 所有参数
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)  # 可训练参数
        non_trainable_params = sum(p.numel() for p in model.parameters() if not p.requires_grad)  # 不可训练参数
        
        return {
            'total': total_params,
            'trainable': trainable_params,
            'non_trainable': non_trainable_params
        }

    # 在模型构建后调用
    params_info = count_parameters(model)
    logger.info(f'Total parameters: {params_info["total"]:,}')
    logger.info(f'Trainable parameters: {params_info["trainable"]:,}')
    logger.info(f'Non-trainable parameters: {params_info["non_trainable"]:,}')
    
    # 添加模型大小和轻量化分析
    total_mb = params_info["total"] * 4 / (1024 * 1024)  # 假设float32，4字节/参数
    trainable_mb = params_info["trainable"] * 4 / (1024 * 1024)
    
    logger.info(f'Model size: {total_mb:.2f} MB')
    logger.info(f'Trainable model size: {trainable_mb:.2f} MB')
    
    # 轻量化程度分析
    if total_mb < 50:
        logger.info('轻量化模型: 模型大小 < 50MB')
    elif total_mb < 100:
        logger.info('中等模型: 模型大小 50-100MB')
    else:
        logger.info('大型模型: 模型大小 > 100MB')
    
    # 计算参数效率
    logger.info(f'参数效率: {params_info["trainable"]/1e6:.2f}M 可训练参数')
    
    # 分析模型组件参数量
    def analyze_model_components(model):
        """分析模型各组件的参数量"""
        components = {}
        for name, module in model.named_modules():
            if len(list(module.children())) == 0:  # 叶子模块
                param_count = sum(p.numel() for p in module.parameters())
                if param_count > 0:
                    components[name] = param_count
        
        # 按参数量排序
        sorted_components = sorted(components.items(), key=lambda x: x[1], reverse=True)
        return sorted_components
    
    components = analyze_model_components(model)
    logger.info('模型组件参数量排名 (Top 10):')
    for i, (name, count) in enumerate(components[:10]):
        logger.info(f'  {i+1}. {name}: {count:,} 参数 ({count/params_info["total"]*100:.1f}%)')

    # 注释掉 FLOPs 计算
    # flops, params = count_flops(model)
    # if flops is not None:
    #     logger.info(f'FLOPs: {flops/1e9:.2f}G, Params: {params/1e6:.2f}M')

    logger.info(model)

    # 构建数据集
    train_dataset = build_dataset(cfg.data.train)
    datasets = [train_dataset]

    if len(cfg.workflow) == 2:
        val_dataset = copy.deepcopy(cfg.data.val)
        val_dataset.pipeline = cfg.data.train.pipeline
        datasets.append(build_dataset(val_dataset))
    
    # 配置checkpoint保存信息（兼容新旧格式）
    # 原始checkpoint_config配置（保留作为注释）
    # if cfg.checkpoint_config is not None:
    #     cfg.checkpoint_config.meta = dict(
    #         mmseg_version=f'{__version__}+{get_git_hash()[:7]}',
    #         config=cfg.pretty_text,
    #         CLASSES=train_dataset.CLASSES,
    #         PALETTE=train_dataset.PALETTE)
    
    # 注释掉手动设置meta的代码，因为新版本mmengine会自动处理
    # 新的default_hooks.checkpoint配置
    # if hasattr(cfg, 'default_hooks') and 'checkpoint' in cfg.default_hooks:
    #     # 确保checkpoint配置包含meta信息
    #     if 'meta' not in cfg.default_hooks.checkpoint:
    #         cfg.default_hooks.checkpoint.meta = dict(
    #             mmseg_version=f'{__version__}+{get_git_hash()[:7]}',
    #             config=cfg.pretty_text,
    #             CLASSES=train_dataset.CLASSES,
    #             PALETTE=train_dataset.PALETTE)
    # elif hasattr(cfg, 'checkpoint_config') and cfg.checkpoint_config is not None:
    #     # 兼容旧格式
    #     cfg.checkpoint_config.meta = dict(
    #         mmseg_version=f'{__version__}+{get_git_hash()[:7]}',
    #         config=cfg.pretty_text,
    #         CLASSES=train_dataset.CLASSES,
    #         PALETTE=train_dataset.PALETTE)
    
    # 为可视化方便添加模型属性
    model.CLASSES = train_dataset.CLASSES
    
    # 创建数据加载器
    from mmseg.datasets import build_dataloader

    # 确保datasets是一个数据集对象，而不是列表
    if isinstance(datasets, list) and len(datasets) == 1:
        dataset = datasets[0]
    else:
        dataset = datasets

    cfg.data.samples_per_gpu = 8
    cfg.data.workers_per_gpu = 4  # 减少数据加载线程
    train_dataloader = build_dataloader(
        dataset,  # 使用单个数据集对象
        batch_size=cfg.data.samples_per_gpu,
        num_workers=cfg.data.workers_per_gpu,
        num_gpus=len(cfg.gpu_ids),
        dist=distributed,
        seed=cfg.seed)

    # 计算每个epoch的迭代次数
    dataset_size = len(dataset)
    _, world_size = get_dist_info()  # 获取世界大小
    batch_size = cfg.data.samples_per_gpu * (1 if not distributed else world_size)
    iters_per_epoch = dataset_size // batch_size
    logger.info(f'Dataset size: {dataset_size}, Batch size: {batch_size}, Iterations per epoch: {iters_per_epoch}')

    val_dataloader = None
    if not args.no_validate:
        # 仅当配置里提供了 val_evaluator 时，才启用验证流程
        cfg_val_evaluator = cfg.get('val_evaluator', None)
        if cfg_val_evaluator is not None:
            val_dataset = build_dataset(cfg.data.val, dict(test_mode=True))
            val_dataloader = build_dataloader(
                val_dataset,
                batch_size=1,
                num_workers=cfg.data.workers_per_gpu,
                num_gpus=len(cfg.gpu_ids),
                dist=distributed)
            logger.info(f'Val dataset size: {len(val_dataset)}')
        else:
            val_dataloader = None
    
    # 配置优化器包装器（兼容新旧格式）
    # 原始optimizer配置（保留作为注释）
    # optim_wrapper_cfg = dict(
    #     type='OptimWrapper',
    #     optimizer=cfg.optimizer,
    #     clip_grad=None
    # )
    
    # 新的optim_wrapper配置
    if hasattr(cfg, 'optim_wrapper') and cfg.optim_wrapper is not None:
        # 使用新的optim_wrapper配置
        optim_wrapper_cfg = cfg.optim_wrapper
    elif hasattr(cfg, 'optimizer') and cfg.optimizer is not None:
        # 兼容旧格式，从optimizer构建optim_wrapper
        optim_wrapper_cfg = dict(
            type='OptimWrapper',
            optimizer=cfg.optimizer,
            clip_grad=None
        )
    else:
        # 如果都没有，使用默认配置
        optim_wrapper_cfg = dict(
            type='OptimWrapper',
            optimizer=dict(type='AdamW', lr=0.0001, weight_decay=0.01),
            clip_grad=None
        )

    # 替换 452-467 处的 train_cfg 构造为按 epoch
    train_cfg = dict(
        type='EpochBasedTrainLoop',
        max_epochs=200,        # 按你的需求
        val_interval=1
    )

    # 创建参数调度器（兼容新旧格式）
    # 原始lr_config配置（保留作为注释）
    # param_scheduler = []
    # if hasattr(cfg, 'lr_config'):
    #     # 将旧的lr_config转换为新的param_scheduler格式
    #     if cfg.lr_config.policy == 'poly':
    #         param_scheduler.append(dict(
    #             type='PolyLR',
    #             eta_min=cfg.lr_config.min_lr,
    #             power=cfg.lr_config.power,
    #             begin=0,
    #             end=train_cfg.get('max_iters', 160000),
    #             by_epoch=cfg.lr_config.by_epoch
    #         ))
    #     elif cfg.lr_config.policy == 'step':
    #         param_scheduler.append(dict(
    #             type='MultiStepLR',
    #             begin=0,
    #             end=train_cfg.get('max_iters', 160000),
    #             by_epoch=cfg.lr_config.by_epoch,
    #             milestones=cfg.lr_config.step,
    #             gamma=cfg.lr_config.gamma
    #         ))
    
    # 新的param_scheduler配置
    if hasattr(cfg, 'param_scheduler') and cfg.param_scheduler is not None:
        # 使用新的param_scheduler配置
        param_scheduler = cfg.param_scheduler
    elif hasattr(cfg, 'lr_config'):
        # 兼容旧格式，从lr_config构建param_scheduler
        param_scheduler = []
        if cfg.lr_config.policy == 'poly':
            param_scheduler.append(dict(
                type='PolyLR',
                eta_min=cfg.lr_config.min_lr,
                power=cfg.lr_config.power,
                begin=0,
                end=train_cfg.get('max_iters', 160000),
                by_epoch=cfg.lr_config.by_epoch
            ))
        elif cfg.lr_config.policy == 'step':
            param_scheduler.append(dict(
                type='MultiStepLR',
                begin=0,
                end=train_cfg.get('max_iters', 160000),
                by_epoch=cfg.lr_config.by_epoch,
                milestones=cfg.lr_config.step,
                gamma=cfg.lr_config.gamma
            ))
    else:
        # 如果都没有，使用默认配置
        param_scheduler = []

    # 创建评估器
    if not args.no_validate:
        cfg_val_evaluator = cfg.get('val_evaluator', None)
        if cfg_val_evaluator is not None:
            val_evaluator = cfg_val_evaluator
            val_cfg = dict(type='ValLoop')
        else:
            val_evaluator = None
            val_cfg = None
    else:
        val_evaluator = None
        val_cfg = None

    # 若使用 EpochBasedTrainLoop，请删除或注释这块
    # 确保train_cfg中设置了正确的最大迭代数
    # if hasattr(cfg, 'runner') and cfg.runner.get('type') == 'IterBasedRunner':
    #     max_iters = cfg.runner.max_iters
    #     train_cfg['max_iters'] = max_iters  # 确保设置了最大迭代数

    # 确保默认钩子配置正确设置
    if not hasattr(cfg, 'default_hooks'):
        cfg.default_hooks = dict()
    cfg.default_hooks['logger'] = dict(type='LoggerHook', interval=50, log_metric_by_epoch=False)

    # 完全禁用MMEngine的LoggerHook
    # if 'logger' in cfg.default_hooks:
        # 完全移除LoggerHook而不是配置它
        # cfg.default_hooks.pop('logger')

    # 禁用其他可能输出日志的钩子
    for hook_name in ['runtime_info', 'iter_timer', 'memory', 'checkpoint']:
        if hook_name in cfg.default_hooks:
            # 将checkpoint保留但设置为极低优先级和极低频率
            if hook_name == 'checkpoint':
                cfg.default_hooks[hook_name]['interval'] = 4000
            else:
                # 尝试移除其他钩子
                cfg.default_hooks.pop(hook_name)

    # 创建训练数据加载器后，添加TensorBoard钩子设置
    log_dir = os.path.join(cfg.work_dir, 'tensorboard')
    os.makedirs(log_dir, exist_ok=True)
    
    # 创建TensorBoard钩子
    tb_hook = TensorboardHook(log_dir=log_dir)
    tb_hook.iter_interval = 50  # 确保设置为50
    
    # 添加到自定义钩子列表
    custom_hooks = []
    if hasattr(cfg, 'custom_hooks') and cfg.custom_hooks:
        if isinstance(cfg.custom_hooks, list):
            custom_hooks.extend(cfg.custom_hooks)
    custom_hooks.append(tb_hook)
    custom_hooks.append(LogValMetricsHook())  # 新增：把验证指标写入 .log
    custom_hooks.append(TrainingTimeHook())  # 新增：记录训练时间
    
    # 添加早停钩子，配置为更宽松的早停条件以延长训练时间
    early_stopping_hook = EarlyStoppingHook(
        monitor='val/mIoU',  # 监控验证集mIoU
        patience=10,         # 容忍25个epoch无提升（从10增加到25）
        min_delta=0.0005,   # 降低最小提升阈值（从0.001降到0.0005）
        mode='max'           # mIoU越大越好
    )
    custom_hooks.append(early_stopping_hook)
    
    # 在runner创建前添加
    for hook_name in ['runtime_info', 'iter_timer', 'memory']:
        if hook_name in cfg.default_hooks:
            cfg.default_hooks[hook_name]['priority'] = 'VERY_LOW'
            cfg.default_hooks[hook_name]['interval'] = 50
    
    # ===== 平滑训练特殊设置 (从 train_smooth.py 整合) =====
    if args.smooth_training or args.auto_smooth_config or 'smooth' in osp.basename(args.config):
        print("启用平滑训练模式...")
        print(f"工作目录: {cfg.work_dir}")
        print(f"配置文件: {args.config}")
        print(f"学习率策略: 平滑余弦退火 + 延长预热")
        print(f"数据增强: 增强版（旋转、仿射、颜色、噪声等）")
        print(f"正则化: Dropout + 梯度裁剪 + 辅助损失")
        
        # 设置随机种子，确保可重复性 (平滑训练特性)
        if args.seed is None:
            cfg.seed = 42
        torch.manual_seed(cfg.seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(cfg.seed)
            torch.cuda.manual_seed_all(cfg.seed)
        
        # 平滑训练的特殊Hook设置
        if 'smooth' in osp.basename(args.config):
            print("检测到平滑配置文件，应用平滑训练策略")
    else:
        print("使用标准训练模式")
    # ===== 原有Runner创建逻辑保持不变 =====
    
    # 创建Runner实例
    runner = Runner(
        model=model,
        work_dir=cfg.work_dir,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        test_dataloader=None,
        train_cfg=train_cfg,
        val_cfg=val_cfg,
        test_cfg=cfg.get('test_cfg', None),
        launcher=args.launcher,
        optim_wrapper=optim_wrapper_cfg,
        param_scheduler=param_scheduler if param_scheduler else None,
        default_hooks=cfg.default_hooks,
        custom_hooks=custom_hooks,
        resume=cfg.resume_from is not None,
        load_from=cfg.load_from,
        val_evaluator=val_evaluator
    )
    
    # ===== 平滑训练开始前处理 (从 train_smooth.py 整合) =====
    if args.smooth_training or args.auto_smooth_config or 'smooth' in osp.basename(args.config):
        if args.resume_from:
            print(f"从检查点恢复平滑训练: {args.resume_from}")
            runner.resume(args.resume_from)
        elif args.load_from:
            print(f"加载预训练模型进行平滑训练: {args.load_from}")
            runner.load_checkpoint(args.load_from)
    # ===== 原有训练逻辑保持不变 =====
    
    # 开始训练
    try:
        runner.train()
        training_completed = True
    except Exception as e:
        print(f"训练过程中出现异常: {e}")
        training_completed = False
    
    # 训练完成后尝试生成训练指标图（可选）
    print("\n" + "="*60)
    print("训练结束！开始生成训练结果...")
    print("="*60)
    
    try:
        print("生成训练指标折线图...")
        generate_training_plots(cfg.work_dir)
        print("\n训练指标图生成完成！")
        print(f"查看结果: {cfg.work_dir}")
    except Exception as e:
        print(f"结果生成过程中出现错误: {e}")
        print("您可以手动运行结果生成脚本")
    
    print("="*60)


def generate_training_plots(work_dir):
    """生成训练指标折线图，兼容 mmengine scalars 与纯文本日志"""

    def _parse_json_like_log(log_path):
        train_losses, train_iters = [], []
        val_losses, val_loss_iters = [], []
        val_mious, val_miou_iters = [], []
        val_accs, val_acc_iters = [], []

        with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    continue

                step = data.get('step') or data.get('iter') or len(train_iters) + 1

                if 'decode.loss_seg' in data:
                    try:
                        train_losses.append(float(data['decode.loss_seg']))
                        train_iters.append(step)
                    except (TypeError, ValueError):
                        pass

                if 'val/loss' in data:
                    try:
                        val_losses.append(float(data['val/loss']))
                        val_loss_iters.append(step)
                    except (TypeError, ValueError):
                        pass

                if 'val/mIoU' in data:
                    try:
                        val_mious.append(float(data['val/mIoU']))
                        val_miou_iters.append(step)
                    except (TypeError, ValueError):
                        pass

                val_acc_key = None
                if 'val/mAcc' in data:
                    val_acc_key = 'val/mAcc'
                elif 'val/acc' in data:
                    val_acc_key = 'val/acc'
                if val_acc_key:
                    try:
                        val_accs.append(float(data[val_acc_key]))
                        val_acc_iters.append(step)
                    except (TypeError, ValueError):
                        pass

        return (train_losses, train_iters, val_losses, val_loss_iters,
                val_mious, val_miou_iters, val_accs, val_acc_iters)

    def _parse_plain_text_log(log_path):
        train_losses, train_iters = [], []
        val_losses, val_loss_iters = [], []
        val_mious, val_miou_iters = [], []
        val_accs, val_acc_iters = [], []
        iter_idx = 0

        def _extract_scalar(text, key):
            match = re.search(rf'{re.escape(key)}:\s*([-\d\.eE]+)', text)
            if match:
                try:
                    return float(match.group(1))
                except ValueError:
                    return None
            return None

        def _extract_metric_dict(text):
            matches = re.findall(r'([A-Za-z0-9_/\.\-]+):\s*([-\d\.eE]+)', text)
            metrics = {}
            for k, v in matches:
                try:
                    metrics[k] = float(v)
                except ValueError:
                    continue
            return metrics

        with open(log_path, 'r', encoding='utf-8', errors='ignore') as f:
            for raw_line in f:
                line = raw_line.strip()
                if not line:
                    continue

                if 'Epoch(train)' in line and 'decode.loss_seg' in line:
                    loss = _extract_scalar(line, 'decode.loss_seg')
                    if loss is not None:
                        iter_idx += 1
                        train_losses.append(loss)
                        train_iters.append(iter_idx)
                    continue

                if 'Epoch(train)' in line:
                    iter_idx += 1

                if 'val metrics' in line or ('Epoch(val)' in line and 'val/mIoU' in line):
                    metrics = _extract_metric_dict(line)
                    step = iter_idx if iter_idx else len(train_iters)

                    if 'val/mIoU' in metrics:
                        val_mious.append(metrics['val/mIoU'])
                        val_miou_iters.append(step)
                    if 'val/mAcc' in metrics:
                        val_accs.append(metrics['val/mAcc'])
                        val_acc_iters.append(step)
                    elif 'val/acc' in metrics:
                        val_accs.append(metrics['val/acc'])
                        val_acc_iters.append(step)
                    if 'val/loss' in metrics:
                        val_losses.append(metrics['val/loss'])
                        val_loss_iters.append(step)

        return (train_losses, train_iters, val_losses, val_loss_iters,
                val_mious, val_miou_iters, val_accs, val_acc_iters)

    try:
        work_dir = Path(work_dir)

        candidates = []
        candidates.extend([(p, 'json') for p in work_dir.glob('**/*.log.json')])
        candidates.extend([(p, 'json') for p in work_dir.glob('**/vis_data/scalars.json')])
        candidates.extend([(p, 'text') for p in work_dir.glob('**/*.log')])

        if not candidates:
            print("未找到训练日志文件")
            print(f"   搜索路径: {work_dir}")
            print("   支持的文件格式: *.log.json, *.log, vis_data/scalars.json")
            return

        selected_log = None
        parsed_data = None

        for log_path, parser_type in sorted(candidates, key=lambda x: x[0].stat().st_mtime, reverse=True):
            print(f"读取训练日志: {log_path}")
            if parser_type == 'text':
                parsed = _parse_plain_text_log(log_path)
            else:
                parsed = _parse_json_like_log(log_path)

            train_losses, *_ = parsed
            if train_losses:
                selected_log = log_path
                parsed_data = parsed
                break
            else:
                print("  ⚠️ 未能在该日志中解析到训练指标，尝试下一个候选文件。")

        if selected_log is None or parsed_data is None:
            print("日志文件中没有找到训练数据")
            return

        (train_losses, train_iters,
         val_losses, val_loss_iters,
         val_mious, val_miou_iters,
         val_accs, val_acc_iters) = parsed_data

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Training Metrics', fontsize=16, fontweight='bold')

        if train_losses:
            axes[0, 0].plot(train_iters, train_losses, 'b-', linewidth=2)
            axes[0, 0].set_title('Training Loss', fontweight='bold')
            axes[0, 0].set_xlabel('Iteration')
            axes[0, 0].set_ylabel('Loss')
            axes[0, 0].grid(True, alpha=0.3)

        if val_losses:
            axes[0, 1].plot(val_loss_iters, val_losses, 'r-', linewidth=2)
            axes[0, 1].set_title('Validation Loss', fontweight='bold')
            axes[0, 1].set_xlabel('Iteration')
            axes[0, 1].set_ylabel('Loss')
            axes[0, 1].grid(True, alpha=0.3)

        if val_mious:
            axes[1, 0].plot(val_miou_iters, val_mious, 'g-', linewidth=2)
            axes[1, 0].set_title('Validation mIoU', fontweight='bold')
            axes[1, 0].set_xlabel('Iteration')
            axes[1, 0].set_ylabel('mIoU')
            axes[1, 0].grid(True, alpha=0.3)

        if val_accs:
            axes[1, 1].plot(val_acc_iters, val_accs, 'm-', linewidth=2)
            axes[1, 1].set_title('Validation Accuracy', fontweight='bold')
            axes[1, 1].set_xlabel('Iteration')
            axes[1, 1].set_ylabel('Accuracy')
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()
        plot_path = work_dir / 'training_metrics.png'
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()

        print(f"训练指标图表已保存: {plot_path}")

    except Exception as e:
        print(f"生成训练图表失败: {e}")




# ===== 简化的训练日志优化 =====
class SimpleLogHook(Hook):
    """简化的日志Hook，突出显示关键指标"""
    
    def after_train_epoch(self, runner):
        """在每个epoch结束后突出显示关键指标"""
        if hasattr(runner, 'log_buffer') and runner.log_buffer:
            metrics = runner.log_buffer.output
            
            # 提取关键指标
            loss_ce = metrics.get('decode.loss_ce', 0.0)
            loss_dice = metrics.get('decode.loss_dice', 0.0)
            acc_seg = metrics.get('decode.acc_seg', 0.0)
            miou = metrics.get('decode.mIoU', 0.0)
            
            # 突出显示关键指标
            print(f"\n{'='*60}")
            print(f"Epoch {runner.epoch + 1} 关键指标:")
            print(f"{'='*60}")
            print(f"分类损失 (CE):     {loss_ce:.4f}")
            print(f"Dice损失:          {loss_dice:.4f}")
            print(f"分割精度:          {acc_seg:.4f}")
            print(f"mIoU:              {miou:.4f}")
            print(f"{'='*60}\n")
def calculate_model_complexity(model, input_shape=(3, 512, 512)):
    """
    计算模型参数量和FLOPS
    Args:
        model: 模型
        input_shape: 输入形状 (C, H, W)
    Returns:
        params: 参数量
        flops: FLOPS
    """
    try:
        # 创建一个包装器，将字典输入转换为forward_test需要的格式
        class ModelWrapper(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model
            
            def forward(self, *args, **kwargs):
                # 如果传入的是字典格式（从input_constructor返回）
                if len(args) == 0 and 'img' in kwargs:
                    imgs = kwargs['img']
                    img_metas = kwargs.get('img_metas', [])
                    # 调用forward_test
                    return self.model.forward_test(imgs, img_metas)
                # 否则直接调用原模型的forward
                return self.model(*args, **kwargs)
        
        wrapped_model = ModelWrapper(model)
        
        def _seg_input_constructor(input_shape):
            c, h, w = input_shape
            first_param = next(model.parameters(), None)
            device = first_param.device if first_param is not None else 'cpu'
            dummy = torch.randn(1, c, h, w, device=device)
            img_meta = dict(
                img_shape=(h, w, c),
                ori_shape=(h, w, c),
                pad_shape=(h, w, c),
                batch_input_shape=(h, w),
                scale_factor=1.0,
                flip=False,
                flip_direction=None
            )
            # mmseg 的 forward_test 期望 list[Tensor] 与嵌套 list 的 img_metas
            return dict(img=[dummy], img_metas=[[img_meta]])

        flops, params = get_model_complexity_info(
            wrapped_model,
            input_shape,
            input_constructor=_seg_input_constructor,
            print_per_layer_stat=False,
            as_strings=True
        )
        return params, flops
    except Exception as e:
        print(f"计算模型复杂度时出错: {e}")
        import traceback
        traceback.print_exc()
        return "N/A", "N/A"

def calculate_metrics(predictions, ground_truths, num_classes=2):
    """
    计算分割指标
    Args:
        predictions: 预测结果列表
        ground_truths: 真实标签列表
        num_classes: 类别数
    Returns:
        metrics: 包含mIoU和Dice的字典
    """
    try:
        # 转换为numpy数组
        if isinstance(predictions, torch.Tensor):
            predictions = predictions.cpu().numpy()
        if isinstance(ground_truths, torch.Tensor):
            ground_truths = ground_truths.cpu().numpy()
        
        # 计算mIoU
        miou = mean_iou(predictions, ground_truths, num_classes, ignore_index=255)
        
        # 计算Dice
        dice = mean_dice(predictions, ground_truths, num_classes, ignore_index=255)
        
        return {
            'mIoU': miou,
            'Dice': dice
        }
    except Exception as e:
        print(f"计算指标时出错: {e}")
        return {'mIoU': 0.0, 'Dice': 0.0}

def print_performance_summary(model, train_time, inference_times, metrics, params, flops):
    """
    打印性能总结
    """
    print("\n" + "="*80)
    print("模型性能总结")
    print("="*80)
    
    # 模型复杂度
    print(f" 模型复杂度:")
    print(f"   参数量: {params}")
    print(f"   FLOPS: {flops}")
    
    # 训练性能
    print(f"\n  训练性能:")
    print(f"   总训练时间: {train_time:.2f} 秒")
    print(f"   平均每轮时间: {train_time/160:.2f} 秒")
    
    # 推理性能
    if inference_times:
        avg_inference_time = np.mean(inference_times)
        fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0
        print(f"\n 推理性能:")
        print(f"   平均推理时间: {avg_inference_time:.4f} 秒/张")
        print(f"   推理速度: {fps:.2f} FPS")
    
    # 分割指标
    print(f"\n 分割指标:")
    print(f"   mIoU: {metrics.get('mIoU', 0.0):.4f}")
    print(f"   Dice: {metrics.get('Dice', 0.0):.4f}")
    
    print("="*80)

# ===== 兼容 mmcv.parallel 缺失的环境 =====
def ensure_mmcv_parallel():
    """确保 mmcv.parallel 可以被导入，即便环境中未安装旧版 mmcv 并包含该子模块。"""
    import importlib
    try:
        importlib.import_module('mmcv.parallel')
        return
    except ModuleNotFoundError:
        pass
    
    import sys
    import types
    from torch.utils.data._utils.collate import default_collate
    from mmengine.structures import BaseDataElement
    
    fallback_module = types.ModuleType('mmcv.parallel')
    
    def _fallback_collate(batch, samples_per_gpu=1):
        """自定义 collate 函数，尽量模拟 mmcv DataContainer 行为"""
        def _extract(obj):
            if isinstance(obj, BaseDataElement):
                return _extract(obj.data)
            if isinstance(obj, dict):
                return {k: _extract(v) for k, v in obj.items()}
            if isinstance(obj, (list, tuple)):
                return type(obj)(_extract(v) for v in obj)
            return obj

        processed = [_extract(item) for item in batch]

        if isinstance(processed[0], dict):
            collated = {}
            for key in processed[0]:
                values = [item[key] for item in processed]
                if key == 'img_metas':
                    collated[key] = values
                else:
                    collated[key] = default_collate(values)
            return collated

        return default_collate(processed)
    
    def _fallback_scatter(inputs, target_gpus, dim=0):
        if not isinstance(target_gpus, (list, tuple)) or len(target_gpus) == 0:
            return [inputs]
        return [inputs for _ in target_gpus]
    
    fallback_module.collate = _fallback_collate
    fallback_module.scatter = _fallback_scatter
    sys.modules['mmcv.parallel'] = fallback_module

# ===== 新增：训练完成后自动推理功能 =====
def auto_inference_after_training(config_file, checkpoint_file, data_root, output_dir):
    """
    训练完成后自动进行推理，生成分割结果图片
    Args:
        config_file: 配置文件路径
        checkpoint_file: 训练好的模型权重文件路径
        data_root: 数据集根目录
        output_dir: 推理结果输出目录
    """
    print("\n" + "="*60)
    print(" 训练完成！开始自动推理生成分割结果...")
    print("="*60)
    
    try:
        ensure_mmcv_parallel()
        from mmseg.apis import init_segmentor, inference_segmentor
        import matplotlib.pyplot as plt
        from PIL import Image
        
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'predictions'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'overlays'), exist_ok=True)
        os.makedirs(os.path.join(output_dir, 'comparisons'), exist_ok=True)
        
        # 初始化模型
        print("📦 加载训练好的模型...")
        # 先加载checkpoint，处理model.前缀问题
        import torch
        temp_checkpoint_file = None
        
        # 尝试加载checkpoint并处理键名
        try:
            checkpoint = torch.load(checkpoint_file, map_location='cpu')
            if 'state_dict' in checkpoint:
                state_dict = checkpoint['state_dict']
            else:
                state_dict = checkpoint
            
            # 检查是否有model.前缀，如果有则去除
            new_state_dict = {}
            has_model_prefix = any(k.startswith('model.') for k in state_dict.keys())
            
            if has_model_prefix:
                print("   检测到checkpoint中有model.前缀，正在处理...")
                for k, v in state_dict.items():
                    if k.startswith('model.'):
                        new_key = k[6:]  # 去掉'model.'前缀
                        new_state_dict[new_key] = v
                    else:
                        new_state_dict[k] = v
                checkpoint['state_dict'] = new_state_dict
                # 保存处理后的checkpoint到临时文件
                temp_checkpoint_file = checkpoint_file.replace('.pth', '_temp.pth')
                torch.save(checkpoint, temp_checkpoint_file)
                checkpoint_file = temp_checkpoint_file
                print("   ✅ 已处理checkpoint键名，使用临时文件加载")
        
        except Exception as e:
            print(f"   ⚠️  处理checkpoint时出错，将使用原始checkpoint: {e}")
        
        model = init_segmentor(config_file, checkpoint_file, device='cuda:0')
        
        # 计算模型复杂度
        print("🔧 计算模型复杂度...")
        params, flops = calculate_model_complexity(model, input_shape=(3, 512, 512))
        print(f"   参数量: {params}")
        print(f"   FLOPS: {flops}")
        
        # 从配置文件读取数据集信息
        print("📂 从配置文件读取数据集信息...")
        inference_cfg = Config.fromfile(config_file)
        test_img_dir = None
        test_ann_dir = None
        img_files = []
        
        # 优先从test配置读取，其次val，最后train
        dataset_configs = []
        if hasattr(inference_cfg, 'data') and inference_cfg.data:
            # 支持字典和属性访问
            if isinstance(inference_cfg.data, dict):
                if 'test' in inference_cfg.data:
                    dataset_configs.append(('test', inference_cfg.data['test']))
                if 'val' in inference_cfg.data:
                    dataset_configs.append(('val', inference_cfg.data['val']))
                if 'train' in inference_cfg.data:
                    dataset_configs.append(('train', inference_cfg.data['train']))
            else:
                if hasattr(inference_cfg.data, 'test'):
                    dataset_configs.append(('test', getattr(inference_cfg.data, 'test')))
                if hasattr(inference_cfg.data, 'val'):
                    dataset_configs.append(('val', getattr(inference_cfg.data, 'val')))
                if hasattr(inference_cfg.data, 'train'):
                    dataset_configs.append(('train', getattr(inference_cfg.data, 'train')))
        
        # 尝试从配置中获取图像目录和split文件
        for split_name, dataset_cfg in dataset_configs:
            # 获取img_dir
            if isinstance(dataset_cfg, dict):
                img_dir = dataset_cfg.get('img_dir', None)
                ann_dir = dataset_cfg.get('ann_dir', None)
                split_file = dataset_cfg.get('split', None)
                img_suffix = dataset_cfg.get('img_suffix', '.jpg')
            else:
                img_dir = getattr(dataset_cfg, 'img_dir', None) if hasattr(dataset_cfg, 'img_dir') else None
                ann_dir = getattr(dataset_cfg, 'ann_dir', None) if hasattr(dataset_cfg, 'ann_dir') else None
                split_file = getattr(dataset_cfg, 'split', None) if hasattr(dataset_cfg, 'split') else None
                img_suffix = getattr(dataset_cfg, 'img_suffix', '.jpg') if hasattr(dataset_cfg, 'img_suffix') else '.jpg'
            
            if img_dir:
                # 构建完整路径
                full_img_dir = os.path.join(data_root, img_dir)
                if os.path.exists(full_img_dir):
                    test_img_dir = full_img_dir
                    if ann_dir:
                        full_ann_dir = os.path.join(data_root, ann_dir)
                        if os.path.exists(full_ann_dir):
                            test_ann_dir = full_ann_dir
                    
                    # 如果有split文件，使用split文件获取图像列表
                    if split_file:
                        split_path = os.path.join(data_root, split_file)
                        if os.path.exists(split_path):
                            print(f"✅ 使用 {split_name} 数据集的 split 文件: {split_file}")
                            with open(split_path, 'r') as f:
                                img_names = [line.strip() for line in f if line.strip()]
                            # 根据img_suffix添加后缀
                            img_files = []
                            for name in img_names:
                                # 如果name已经有后缀，直接使用；否则添加img_suffix
                                if any(name.lower().endswith(ext) for ext in ['.jpg', '.jpeg', '.png']):
                                    img_files.append(name)
                                else:
                                    img_files.append(name + img_suffix)
                            print(f"✅ 从 split 文件读取到 {len(img_files)} 张图像")
                            break
                    
                    # 如果没有split文件，直接读取目录中的所有图像
                    if not img_files:
                        all_files = [f for f in os.listdir(full_img_dir) 
                                    if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                        img_files = all_files
                        print(f"✅ 从 {split_name} 数据集目录读取到 {len(img_files)} 张图像")
                        break
        
        # 如果仍然没有找到，尝试旧的路径模式（向后兼容）
        if not test_img_dir or not img_files:
            print("⚠️  无法从配置文件读取数据集信息，尝试使用默认路径模式...")
            possible_paths = [
                ('images', 'test'),
                ('images', 'val'),
                ('images', 'train'),
                ('test', 'images'),
                ('val', 'images'),
                ('train', 'images'),
            ]
            
            for path1, path2 in possible_paths:
                candidate_dir = os.path.join(data_root, path1, path2)
                if os.path.exists(candidate_dir):
                    test_img_dir = candidate_dir
                    # 尝试找到对应的annotations目录
                    if path1 == 'images':
                        ann_candidate = os.path.join(data_root, 'annotations', path2)
                    else:
                        ann_candidate = os.path.join(data_root, path1, 'annotations')
                    if os.path.exists(ann_candidate):
                        test_ann_dir = ann_candidate
                    print(f"✅ 找到图像目录: {test_img_dir}")
                    break
            
            if test_img_dir:
                img_files = [f for f in os.listdir(test_img_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        
        if not test_img_dir or not os.path.exists(test_img_dir):
            print(f"❌ 无法找到测试图像目录")
            print(f"   data_root: {data_root}")
            print(f"   请检查配置文件中的 data.test/img_dir 或 data.val/img_dir 配置")
            return
        
        if len(img_files) == 0:
            print(f"❌ 没有找到测试图像")
            print(f"   图像目录: {test_img_dir}")
            return
        
        print(f"📸 找到 {len(img_files)} 张测试图像")
        print(f"   图像目录: {test_img_dir}")
        if test_ann_dir:
            print(f"   标注目录: {test_ann_dir}")
        
        # 推理每张图像
        print("🔍 开始推理...")
        inference_times = []
        all_predictions = []
        all_ground_truths = []
        
        for i, img_file in enumerate(tqdm(img_files, desc="推理进度")):
            try:
                # 读取图像
                img_path = os.path.join(test_img_dir, img_file)
                image = cv2.imread(img_path)
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
                
                # 推理并计时
                start_time = time.time()
                result = inference_segmentor(model, img_path)
                inference_time = time.time() - start_time
                inference_times.append(inference_time)
                
                prediction = result[0]  # 获取第一个结果
                all_predictions.append(prediction)
                
                # 创建彩色掩码
                def create_colored_mask(mask, num_classes=2):
                    """创建彩色分割掩码"""
                    colors = [
                        [0, 0, 0],        # 背景 - 黑色
                        [255, 0, 0],      # 病害区域 - 红色
                        [0, 255, 0],      # 健康区域 - 绿色
                    ]
                    colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
                    for class_id in range(min(num_classes, len(colors))):
                        colored_mask[mask == class_id] = colors[class_id]
                    return colored_mask
                
                # 保存预测结果
                pred_colored = create_colored_mask(prediction)
                pred_path = os.path.join(output_dir, 'predictions', 
                                       img_file.replace('.jpg', '_pred.png').replace('.jpeg', '_pred.png').replace('.png', '_pred.png'))
                cv2.imwrite(pred_path, cv2.cvtColor(pred_colored, cv2.COLOR_RGB2BGR))
                
                # 创建叠加图像
                def overlay_prediction(image, mask, alpha=0.6):
                    """将预测掩码叠加到原图上"""
                    colored_mask = create_colored_mask(mask)
                    overlay = cv2.addWeighted(image, 1-alpha, colored_mask, alpha, 0)
                    return overlay
                
                overlay = overlay_prediction(image, prediction)
                overlay_path = os.path.join(output_dir, 'overlays', 
                                          img_file.replace('.jpg', '_overlay.png').replace('.jpeg', '_overlay.png').replace('.png', '_overlay.png'))
                cv2.imwrite(overlay_path, cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
                
                # 创建对比图像（如果有真实标注）
                ann_file = img_file.replace('.jpg', '.png').replace('.jpeg', '.png')
                ann_path = os.path.join(test_ann_dir, ann_file)
                
                if os.path.exists(ann_path):
                    # 读取真实标注
                    gt_mask = cv2.imread(ann_path, cv2.IMREAD_GRAYSCALE)
                    all_ground_truths.append(gt_mask)
                    
                    # 创建对比图
                    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
                    
                    # 原图
                    axes[0, 0].imshow(image)
                    axes[0, 0].set_title('Original Image')
                    axes[0, 0].axis('off')
                    
                    # 真实标注
                    gt_colored = create_colored_mask(gt_mask)
                    axes[0, 1].imshow(gt_colored)
                    axes[0, 1].set_title('Ground Truth')
                    axes[0, 1].axis('off')
                    
                    # 预测结果
                    axes[1, 0].imshow(pred_colored)
                    axes[1, 0].set_title('Prediction')
                    axes[1, 0].axis('off')
                    
                    # 叠加结果
                    axes[1, 1].imshow(overlay)
                    axes[1, 1].set_title('Overlay')
                    axes[1, 1].axis('off')
                    
                    plt.tight_layout()
                    comparison_path = os.path.join(output_dir, 'comparisons', 
                                                 img_file.replace('.jpg', '_comparison.png').replace('.jpeg', '_comparison.png').replace('.png', '_comparison.png'))
                    plt.savefig(comparison_path, dpi=150, bbox_inches='tight')
                    plt.close()
                
            except Exception as e:
                print(f"⚠️  处理图像 {img_file} 时出错: {e}")
                continue
        
        # 计算性能指标
        print("\n📊 计算性能指标...")
        metrics = {'mIoU': 0.0, 'Dice': 0.0}
        if all_predictions and all_ground_truths:
            metrics = calculate_metrics(all_predictions, all_ground_truths, num_classes=2)
        
        # 计算推理性能
        avg_inference_time = np.mean(inference_times) if inference_times else 0
        fps = 1.0 / avg_inference_time if avg_inference_time > 0 else 0
        
        # 输出性能总结
        print("\n" + "="*80)
        print("📊 推理性能总结")
        print("="*80)
        print(f"🔧 模型复杂度:")
        print(f"   参数量: {params}")
        print(f"   FLOPS: {flops}")
        print(f"\n🚀 推理性能:")
        print(f"   处理图像数量: {len(img_files)}")
        print(f"   平均推理时间: {avg_inference_time:.4f} 秒/张")
        print(f"   推理速度: {fps:.2f} FPS")
        print(f"\n📈 分割指标:")
        print(f"   mIoU: {metrics.get('mIoU', 0.0):.4f}")
        print(f"   Dice: {metrics.get('Dice', 0.0):.4f}")
        print("="*80)
        
        print(f"\n✅ 推理完成！结果保存在: {output_dir}")
        print("\n📁 输出目录结构:")
        print(f"  {output_dir}/")
        print(f"    ├── predictions/     # 纯分割结果图片")
        print(f"    ├── overlays/        # 叠加在原图上的结果")
        print(f"    └── comparisons/     # 对比图（原图+真实标注+预测结果）")
        
        # 清理临时checkpoint文件（如果存在）
        if 'temp_checkpoint_file' in locals() and temp_checkpoint_file and os.path.exists(temp_checkpoint_file):
            try:
                os.remove(temp_checkpoint_file)
                print("\n🗑️  已清理临时checkpoint文件")
            except:
                pass
        
    except Exception as e:
        print(f"❌ 自动推理过程中出现错误: {e}")
        import traceback
        traceback.print_exc()
        # 即使出错也要清理临时文件
        if 'temp_checkpoint_file' in locals() and temp_checkpoint_file and os.path.exists(temp_checkpoint_file):
            try:
                os.remove(temp_checkpoint_file)
            except:
                pass


if __name__ == '__main__':
    # 获取训练参数
    args = parse_args()
    
    # 记录训练开始时间
    train_start_time = time.time()
    
    # 运行训练
    main()
    
    # 记录训练结束时间
    train_end_time = time.time()
    total_train_time = train_end_time - train_start_time
    
    print(f"\n⏱️  训练总耗时: {total_train_time:.2f} 秒 ({total_train_time/60:.2f} 分钟)")
    
    # ===== 训练完成后自动推理 =====
    # 构建推理参数
    config_file = args.config
    work_dir = args.work_dir if args.work_dir else osp.join('./work_dirs', osp.splitext(osp.basename(args.config))[0])
    
    # 重新加载配置文件以获取 data_root，确保与训练时使用相同的数据集路径
    try:
        inference_cfg = Config.fromfile(config_file)
        # 优先从 test 配置读取，其次 val，最后 train
        data_root = None
        if hasattr(inference_cfg, 'data') and inference_cfg.data:
            # 支持字典访问和属性访问两种方式
            def get_data_root(dataset_key):
                """从配置中获取指定数据集的数据根目录"""
                if isinstance(inference_cfg.data, dict):
                    # 字典访问方式
                    if dataset_key in inference_cfg.data:
                        dataset_cfg = inference_cfg.data[dataset_key]
                        if isinstance(dataset_cfg, dict) and 'data_root' in dataset_cfg:
                            return dataset_cfg['data_root']
                else:
                    # 属性访问方式
                    if hasattr(inference_cfg.data, dataset_key):
                        dataset_cfg = getattr(inference_cfg.data, dataset_key)
                        if hasattr(dataset_cfg, 'data_root'):
                            return dataset_cfg.data_root
                return None
            
            # 按优先级尝试获取 data_root
            data_root = get_data_root('test') or get_data_root('val') or get_data_root('train')
            
            if data_root:
                print(f"📂 从配置文件中读取 data_root: {data_root}")
            else:
                data_root = "data/rice_leaf_disease"
                print(f"⚠️  无法从配置文件读取 data_root，使用默认值: {data_root}")
        else:
            data_root = "data/rice_leaf_disease"
            print(f"⚠️  配置文件中没有 data 配置，使用默认值: {data_root}")
    except Exception as e:
        print(f"⚠️  加载配置文件失败: {e}，使用默认 data_root")
        data_root = "data/rice_leaf_disease"
    
    # 动态查找权重文件：优先使用best_mIoU权重，否则使用latest权重，最后使用最新的.pth文件
    checkpoint_file = None
    work_dir_path = Path(work_dir)
    
    if work_dir_path.exists():
        # 查找所有.pth文件
        checkpoint_files = list(work_dir_path.glob('*.pth'))
        
        if checkpoint_files:
            # 优先查找best_mIoU权重
            best_checkpoint = None
            for checkpoint in checkpoint_files:
                if 'best_mIoU' in checkpoint.name:
                    best_checkpoint = checkpoint
                    break
            
            if best_checkpoint:
                checkpoint_file = str(best_checkpoint)
                print(f"🎯 使用最佳权重: {checkpoint_file}")
            else:
                # 查找latest权重
                latest_checkpoint = work_dir_path / 'latest.pth'
                if latest_checkpoint.exists():
                    checkpoint_file = str(latest_checkpoint)
                    print(f"📁 使用最新权重: {checkpoint_file}")
                else:
                    # 使用最新的.pth文件
                    checkpoint_file = str(max(checkpoint_files, key=lambda x: x.stat().st_mtime))
                    print(f"📦 使用最新检查点: {checkpoint_file}")
    
    output_dir = os.path.join(work_dir, 'inference_results')  # 推理结果输出到工作目录下
    
    # 检查模型权重是否存在
    if checkpoint_file and os.path.exists(checkpoint_file):
        print(f"\n🚀 开始自动推理，使用权重: {checkpoint_file}")
        auto_inference_after_training(config_file, checkpoint_file, data_root, output_dir)
    else:
        print(f"⚠️  模型权重文件不存在")
        print(f"   检查路径: {best_checkpoint}")
        print(f"   检查路径: {latest_checkpoint}")
        print("请检查训练是否成功完成")
