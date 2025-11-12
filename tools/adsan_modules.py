"""
ADSAN (Adaptive Disease Spot Aware Network) 模块
专门针对植物病害分割任务设计的自适应病斑感知网络
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math


# =============================================================================
# ADSAN核心模块实现
# =============================================================================

class DiseaseShapeAwarenessModule(nn.Module):
    """
    病斑形状感知模块
    专门识别植物病害的形态特征，包括病斑的形状、大小和分布
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
        # 形状特征提取器 - 使用不同形状的卷积核
        self.shape_conv_3x3 = nn.Conv2d(dim, dim//4, 3, 1, 1)
        self.shape_conv_5x5 = nn.Conv2d(dim, dim//4, 5, 1, 2)
        self.shape_conv_7x7 = nn.Conv2d(dim, dim//4, 7, 1, 3)
        self.shape_conv_1x7 = nn.Conv2d(dim, dim//4, (1, 7), 1, (0, 3))
        self.shape_conv_7x1 = nn.Conv2d(dim, dim//4, (7, 1), 1, (3, 0))
        
        # 形状注意力机制 - 修复通道数不匹配问题
        self.shape_attention = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(5 * dim // 4, dim//8, 1),  # 5个特征图拼接后的通道数
            nn.ReLU(),
            nn.Conv2d(dim//8, 5 * dim // 4, 1),  # 输出通道数也要匹配
            nn.Sigmoid()
        )
        
        # 形状特征融合 - 修复通道数不匹配问题
        self.shape_fusion = nn.Sequential(
            nn.Conv2d(5 * dim // 4, dim//2, 1),  # 5个特征图拼接后的通道数
            nn.BatchNorm2d(dim//2),
            nn.ReLU(),
            nn.Conv2d(dim//2, dim, 1)
        )
        
    def forward(self, x):
        # 提取不同形状的特征
        shape_3x3 = self.shape_conv_3x3(x)
        shape_5x5 = self.shape_conv_5x5(x)
        shape_7x7 = self.shape_conv_7x7(x)
        shape_1x7 = self.shape_conv_1x7(x)
        shape_7x1 = self.shape_conv_7x1(x)
        
        # 融合形状特征
        shape_features = torch.cat([shape_3x3, shape_5x5, shape_7x7, shape_1x7, shape_7x1], dim=1)
        
        # 应用形状注意力
        shape_attention_weight = self.shape_attention(shape_features)
        shape_enhanced = shape_features * shape_attention_weight
        
        # 形状特征融合
        shape_output = self.shape_fusion(shape_enhanced)
        
        return shape_output


class AdaptiveMultiScaleExtractor(nn.Module):
    """
    自适应多尺度特征提取模块
    根据病斑大小自适应调整特征提取策略
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
        # 多尺度特征提取器
        self.scale_1 = nn.Sequential(
            nn.Conv2d(dim, dim//4, 1, 1, 0),
            nn.BatchNorm2d(dim//4),
            nn.ReLU()
        )
        self.scale_2 = nn.Sequential(
            nn.Conv2d(dim, dim//4, 3, 1, 1),
            nn.BatchNorm2d(dim//4),
            nn.ReLU()
        )
        self.scale_4 = nn.Sequential(
            nn.Conv2d(dim, dim//4, 5, 1, 2),
            nn.BatchNorm2d(dim//4),
            nn.ReLU()
        )
        self.scale_8 = nn.Sequential(
            nn.Conv2d(dim, dim//4, 7, 1, 3),
            nn.BatchNorm2d(dim//4),
            nn.ReLU()
        )
        
        # 自适应权重生成器
        self.adaptive_weight = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim//8, 1),
            nn.ReLU(),
            nn.Conv2d(dim//8, 4, 1),  # 4个尺度的权重
            nn.Softmax(dim=1)
        )
        
        # 特征融合
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(dim, dim//2, 1),
            nn.BatchNorm2d(dim//2),
            nn.ReLU(),
            nn.Conv2d(dim//2, dim, 1)
        )
        
    def forward(self, x):
        # 多尺度特征提取
        scale_1_feat = self.scale_1(x)
        scale_2_feat = self.scale_2(x)
        scale_4_feat = self.scale_4(x)
        scale_8_feat = self.scale_8(x)
        
        # 生成自适应权重
        weights = self.adaptive_weight(x)
        w1, w2, w3, w4 = weights[:, 0:1], weights[:, 1:2], weights[:, 2:3], weights[:, 3:4]
        
        # 加权融合多尺度特征
        weighted_features = (w1 * scale_1_feat + w2 * scale_2_feat + 
                           w3 * scale_4_feat + w4 * scale_8_feat)
        
        # 确保通道数正确 - 每个尺度特征都是dim//4个通道，4个尺度特征拼接后应该是dim个通道
        # 但是加权融合后通道数变成了dim//4，需要重新拼接
        weighted_features = torch.cat([scale_1_feat, scale_2_feat, scale_4_feat, scale_8_feat], dim=1)
        assert weighted_features.shape[1] == self.dim, f"加权特征通道数错误: {weighted_features.shape[1]} vs {self.dim}"
        
        # 特征融合
        multiscale_output = self.feature_fusion(weighted_features)
        
        return multiscale_output


class PreciseBoundaryLocalizer(nn.Module):
    """
    病斑边界精确定位模块
    精确识别病斑边界，避免过度分割
    """
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        
        # 边界检测器
        self.boundary_detector = nn.Sequential(
            nn.Conv2d(dim, dim//2, 3, 1, 1),
            nn.BatchNorm2d(dim//2),
            nn.ReLU(),
            nn.Conv2d(dim//2, dim//4, 3, 1, 1),
            nn.BatchNorm2d(dim//4),
            nn.ReLU(),
            nn.Conv2d(dim//4, 1, 1)
        )
        
        # 边界细化器
        self.boundary_refiner = nn.Sequential(
            nn.Conv2d(dim + 1, dim//2, 3, 1, 1),
            nn.BatchNorm2d(dim//2),
            nn.ReLU(),
            nn.Conv2d(dim//2, dim//4, 3, 1, 1),
            nn.BatchNorm2d(dim//4),
            nn.ReLU(),
            nn.Conv2d(dim//4, dim, 1)
        )
        
        # 边界质量评估
        self.boundary_quality = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim//8, 1),
            nn.ReLU(),
            nn.Conv2d(dim//8, 1, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        # 边界检测
        boundary_map = self.boundary_detector(x)
        boundary_map = torch.sigmoid(boundary_map)
        
        # 边界细化
        boundary_input = torch.cat([x, boundary_map], dim=1)
        boundary_refined = self.boundary_refiner(boundary_input)
        
        # 边界质量评估
        quality_score = self.boundary_quality(boundary_refined)
        
        # 应用质量权重
        boundary_output = boundary_refined * quality_score
        
        return boundary_output, boundary_map, quality_score


class AdaptiveDiseaseClassifier(nn.Module):
    """
    病害类型自适应分类模块
    根据病害类型自适应调整分割策略
    """
    def __init__(self, dim, num_classes):
        super().__init__()
        self.dim = dim
        self.num_classes = num_classes
        
        # 病害类型识别器
        self.disease_recognizer = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim//4, 1),
            nn.ReLU(),
            nn.Conv2d(dim//4, dim//8, 1),
            nn.ReLU(),
            nn.Conv2d(dim//8, num_classes, 1)
        )
        
        # 类型特定特征提取器
        self.type_specific_extractors = nn.ModuleList([
            nn.Sequential(
                nn.Conv2d(dim, dim//2, 3, 1, 1),
                nn.BatchNorm2d(dim//2),
                nn.ReLU(),
                nn.Conv2d(dim//2, dim, 1)
            ) for _ in range(num_classes)
        ])
        
        # 自适应融合器
        self.adaptive_fusion = nn.Sequential(
            nn.Conv2d(dim, dim//2, 1),
            nn.BatchNorm2d(dim//2),
            nn.ReLU(),
            nn.Conv2d(dim//2, dim, 1)
        )
        
    def forward(self, x):
        # 病害类型识别
        disease_logits = self.disease_recognizer(x)
        disease_probs = F.softmax(disease_logits, dim=1)
        
        # 类型特定特征提取
        type_specific_features = []
        for i, extractor in enumerate(self.type_specific_extractors):
            type_feat = extractor(x)
            type_specific_features.append(type_feat)
        
        # 加权融合类型特定特征
        weighted_features = torch.zeros_like(x)
        for i, type_feat in enumerate(type_specific_features):
            weight = disease_probs[:, i:i+1, :, :]
            weighted_features += weight * type_feat
        
        # 自适应融合
        classification_output = self.adaptive_fusion(weighted_features)
        
        return classification_output, disease_probs


# =============================================================================
# ADSAN主模块
# =============================================================================

class ADSAN(nn.Module):
    """
    自适应病斑感知网络 (Adaptive Disease Spot Aware Network)
    专门针对植物病害分割任务设计的端到端解决方案
    """
    def __init__(self, dim, num_classes=2):
        super().__init__()
        self.dim = dim
        self.num_classes = num_classes
        
        # 四个核心模块
        self.shape_awareness = DiseaseShapeAwarenessModule(dim)
        self.adaptive_multiscale = AdaptiveMultiScaleExtractor(dim)
        self.boundary_localization = PreciseBoundaryLocalizer(dim)
        self.disease_classification = AdaptiveDiseaseClassifier(dim, num_classes)
        
        # 特征融合模块
        self.feature_fusion = nn.Sequential(
            nn.Conv2d(dim * 4, dim * 2, 1),
            nn.BatchNorm2d(dim * 2),
            nn.ReLU(),
            nn.Conv2d(dim * 2, dim, 1),
            nn.BatchNorm2d(dim),
            nn.ReLU()
        )
        
        # 最终输出层
        self.final_conv = nn.Sequential(
            nn.Conv2d(dim, dim//2, 3, 1, 1),
            nn.BatchNorm2d(dim//2),
            nn.ReLU(),
            nn.Conv2d(dim//2, dim, 1)
        )
        
    def forward(self, x):
        # 保存原始输入
        identity = x
        
        # 四个核心模块处理
        shape_features = self.shape_awareness(x)
        multiscale_features = self.adaptive_multiscale(x)
        boundary_features, boundary_map, quality_score = self.boundary_localization(x)
        classification_features, disease_probs = self.disease_classification(x)
        
        # 特征融合
        fused_features = torch.cat([shape_features, multiscale_features, 
                                   boundary_features, classification_features], dim=1)
        fused_output = self.feature_fusion(fused_features)
        
        # 最终输出
        final_output = self.final_conv(fused_output)
        
        # 残差连接
        output = identity + final_output
        
        return output, boundary_map, quality_score, disease_probs


# =============================================================================
# 辅助函数
# =============================================================================

def create_adsan_module(dim, num_classes=2):
    """
    创建ADSAN模块的便捷函数
    """
    return ADSAN(dim, num_classes)


def get_adsan_outputs(adsan_module, x):
    """
    获取ADSAN模块的所有输出
    """
    output, boundary_map, quality_score, disease_probs = adsan_module(x)
    return {
        'output': output,
        'boundary_map': boundary_map,
        'quality_score': quality_score,
        'disease_probs': disease_probs
    }
