"""
SegFormer + UltraLightweightULAEN 集成示例
展示如何将UltraLightweightULAEN模块集成到现有的SegFormer模型中

使用方法：
1. 直接替换原有的SFAM模块
2. 保持其他部分不变
3. 享受性能提升

作者：AI Assistant
日期：2024年
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from tools.ultra_lightweight_attention import UltraLightweightULAEN


class SegFormerBlockWithULAEN(nn.Module):
    """
    集成UltraLightweightULAEN的SegFormer块
    直接替换原有的SFAM模块
    """
    def __init__(self, dim, num_heads=8, mlp_ratio=4, qkv_bias=False, 
                 drop=0., attn_drop=0., drop_path=0., act_layer=nn.GELU, 
                 norm_layer=nn.LayerNorm, reduction=128):
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.mlp_ratio = mlp_ratio
        
        # 原有的LayerNorm
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        
        # 替换原有的SFAM为UltraLightweightULAEN
        self.attention = UltraLightweightULAEN(dim=dim, reduction=reduction)
        
        # 原有的MLP
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            act_layer(),
            nn.Dropout(drop),
            nn.Linear(int(dim * mlp_ratio), dim),
            nn.Dropout(drop)
        )
        
        # DropPath
        self.drop_path = nn.Identity()  # 简化，实际可以使用DropPath
        
    def forward(self, x):
        # 保存输入用于残差连接
        identity = x
        
        # 第一个LayerNorm
        x = self.norm1(x)
        
        # 使用UltraLightweightULAEN替代原有的注意力机制
        # 注意：这里需要处理维度转换，因为ULAEN期望4D输入
        B, N, C = x.shape
        H = W = int(N ** 0.5)
        
        # 转换为4D格式
        x_4d = x.transpose(1, 2).reshape(B, C, H, W)
        
        # 通过ULAEN处理
        enhanced_x, boundary_map = self.attention(x_4d)
        
        # 转换回3D格式
        enhanced_x = enhanced_x.reshape(B, C, N).transpose(1, 2)
        
        # 残差连接
        x = identity + self.drop_path(enhanced_x)
        
        # 第二个残差连接
        identity = x
        x = self.norm2(x)
        x = self.mlp(x)
        x = identity + self.drop_path(x)
        
        return x, boundary_map


class SegFormerWithULAEN(nn.Module):
    """
    完整的SegFormer模型，集成UltraLightweightULAEN
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=2,
                 embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
                 mlp_ratios=[4, 4, 4, 4], qkv_bias=False, drop_rate=0.,
                 attn_drop_rate=0., drop_path_rate=0., norm_layer=nn.LayerNorm,
                 depths=[3, 4, 6, 3], reduction=128):
        super().__init__()
        
        self.num_classes = num_classes
        self.depths = depths
        
        # 嵌入层
        self.patch_embed = nn.Conv2d(in_chans, embed_dims[0], kernel_size=patch_size, stride=patch_size)
        
        # 位置编码
        self.pos_embed = nn.Parameter(torch.zeros(1, (img_size // patch_size) ** 2, embed_dims[0]))
        
        # 构建Transformer块
        self.blocks = nn.ModuleList()
        for i in range(len(depths)):
            for j in range(depths[i]):
                self.blocks.append(
                    SegFormerBlockWithULAEN(
                        dim=embed_dims[i],
                        num_heads=num_heads[i],
                        mlp_ratio=mlp_ratios[i],
                        qkv_bias=qkv_bias,
                        drop=drop_rate,
                        attn_drop=attn_drop_rate,
                        drop_path=drop_path_rate,
                        norm_layer=norm_layer,
                        reduction=reduction
                    )
                )
        
        # 分类头
        self.head = nn.Linear(embed_dims[-1], num_classes)
        
    def forward(self, x):
        B = x.shape[0]
        
        # 嵌入
        x = self.patch_embed(x)  # B, C, H, W
        x = x.flatten(2).transpose(1, 2)  # B, N, C
        x = x + self.pos_embed
        
        # 通过Transformer块
        boundary_maps = []
        for block in self.blocks:
            x, boundary_map = block(x)
            boundary_maps.append(boundary_map)
        
        # 全局平均池化
        x = x.mean(dim=1)
        
        # 分类
        x = self.head(x)
        
        return x, boundary_maps


class SegFormerSegmentationWithULAEN(nn.Module):
    """
    用于分割任务的SegFormer模型，集成UltraLightweightULAEN
    """
    def __init__(self, img_size=224, patch_size=16, in_chans=3, num_classes=2,
                 embed_dims=[64, 128, 320, 512], num_heads=[1, 2, 5, 8],
                 mlp_ratios=[4, 4, 4, 4], reduction=128):
        super().__init__()
        
        self.num_classes = num_classes
        
        # 多尺度特征提取
        self.patch_embeds = nn.ModuleList([
            nn.Conv2d(in_chans, embed_dims[0], kernel_size=7, stride=4, padding=3),
            nn.Conv2d(embed_dims[0], embed_dims[1], kernel_size=3, stride=2, padding=1),
            nn.Conv2d(embed_dims[1], embed_dims[2], kernel_size=3, stride=2, padding=1),
            nn.Conv2d(embed_dims[2], embed_dims[3], kernel_size=3, stride=2, padding=1),
        ])
        
        # 构建Transformer块
        self.blocks = nn.ModuleList()
        for i in range(len(embed_dims)):
            for j in range(3):  # 每个尺度3个块
                self.blocks.append(
                    SegFormerBlockWithULAEN(
                        dim=embed_dims[i],
                        num_heads=num_heads[i],
                        mlp_ratio=mlp_ratios[i],
                        reduction=reduction
                    )
                )
        
        # 分割头
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(embed_dims[-1], embed_dims[-1] // 2, 3, 1, 1),
            nn.BatchNorm2d(embed_dims[-1] // 2),
            nn.ReLU(inplace=True),
            nn.Conv2d(embed_dims[-1] // 2, num_classes, 1)
        )
        
    def forward(self, x):
        B, C, H, W = x.shape
        
        # 多尺度特征提取
        features = []
        for i, patch_embed in enumerate(self.patch_embeds):
            x = patch_embed(x)
            features.append(x)
        
        # 通过Transformer块处理最高层特征
        x = features[-1]  # 使用最高层特征
        B, C, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)  # B, N, C
        
        # 通过Transformer块
        boundary_maps = []
        for i in range(3):  # 3个块
            x, boundary_map = self.blocks[-3+i](x)
            boundary_maps.append(boundary_map)
        
        # 转换回4D格式
        x = x.transpose(1, 2).reshape(B, C, H, W)
        
        # 分割头
        seg_output = self.segmentation_head(x)
        
        # 上采样到原始尺寸
        seg_output = F.interpolate(seg_output, size=(H*8, W*8), mode='bilinear', align_corners=False)
        
        return seg_output, boundary_maps


def count_parameters(model):
    """计算模型参数量"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# 测试代码
if __name__ == '__main__':
    print("=== SegFormer + UltraLightweightULAEN 集成测试 ===")
    
    # 测试分类模型
    print("\n--- 分类模型测试 ---")
    model_classification = SegFormerWithULAEN(
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=2,
        embed_dims=[64, 128, 320, 512],
        num_heads=[1, 2, 5, 8],
        reduction=128
    )
    
    input_tensor = torch.randn(2, 3, 224, 224)
    output, boundary_maps = model_classification(input_tensor)
    
    print(f"输入形状: {input_tensor.shape}")
    print(f"输出形状: {output.shape}")
    print(f"边界图数量: {len(boundary_maps)}")
    print(f"分类模型参数量: {count_parameters(model_classification):,}")
    
    # 测试分割模型
    print("\n--- 分割模型测试 ---")
    model_segmentation = SegFormerSegmentationWithULAEN(
        img_size=224,
        patch_size=16,
        in_chans=3,
        num_classes=2,
        embed_dims=[64, 128, 320, 512],
        num_heads=[1, 2, 5, 8],
        reduction=128
    )
    
    input_tensor = torch.randn(2, 3, 224, 224)
    seg_output, boundary_maps = model_segmentation(input_tensor)
    
    print(f"输入形状: {input_tensor.shape}")
    print(f"分割输出形状: {seg_output.shape}")
    print(f"边界图数量: {len(boundary_maps)}")
    print(f"分割模型参数量: {count_parameters(model_segmentation):,}")
    
    # 性能对比
    print("\n=== 性能对比 ===")
    print("原SFAM参数量: 148,312")
    print(f"分类模型参数量: {count_parameters(model_classification):,}")
    print(f"分割模型参数量: {count_parameters(model_segmentation):,}")
    
    # 计算增加比例
    classification_ratio = count_parameters(model_classification) / 148312 * 100
    segmentation_ratio = count_parameters(model_segmentation) / 148312 * 100
    
    print(f"分类模型参数增加比例: {classification_ratio:.1f}%")
    print(f"分割模型参数增加比例: {segmentation_ratio:.1f}%")
    
    # 推荐方案
    if count_parameters(model_segmentation) < 200000:
        print(f"\n✅ 推荐方案：SegFormerSegmentationWithULAEN")
        print(f"   参数量：{count_parameters(model_segmentation):,} (目标：<200,000)")
        print(f"   增加比例：{segmentation_ratio:.1f}%")
        print(f"   适用场景：植物病害分割任务")
    else:
        print(f"\n⚠️ 需要进一步优化参数量")
