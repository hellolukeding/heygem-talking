"""
简化的 DINet 模型实现
用于数字人渲染（不依赖编译的 .pyc 文件)
"""
import torch
from torch import nn
import torch.nn.functional as F


class ResBlock1d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size=3, padding=1):
        super().__init__()
        self.conv1 = nn.Conv1d(in_features, in_features, kernel_size, padding=padding)
        self.conv2 = nn.Conv1d(in_features, out_features, kernel_size, padding=padding)
        self.norm1 = nn.BatchNorm1d(in_features)
        self.norm2 = nn.BatchNorm1d(in_features)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.norm1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)
        return x


class ResBlock2d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size=3, padding=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_features, in_features, kernel_size, padding=padding)
        self.conv2 = nn.Conv2d(in_features, out_features, kernel_size, padding=padding)
        self.norm1 = nn.BatchNorm2d(in_features)
        self.norm2 = nn.BatchNorm2d(in_features)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.norm1(x)
        out = self.relu(out)
        out = self.conv1(out)
        out = self.norm2(out)
        out = self.relu(out)
        out = self.conv2(out)
        return x


class UpBlock2d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_features, out_features, kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_features)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        out = self.conv(out)
        out = self.norm(out)
        out = F.relu(out)
        return out


class DownBlock1d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(in_features, out_features, kernel_size, padding=padding, stride=2)
        self.norm = nn.BatchNorm1d(out_features)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out


class DownBlock2d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size=3, padding=1, stride=2):
        super().__init__()
        self.conv = nn.Conv2d(in_features, out_features, kernel_size, padding=padding, stride=stride)
        self.norm = nn.BatchNorm2d(out_features)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out


class SameBlock1d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv1d(in_features, out_features, kernel_size, padding=padding)
        self.norm = nn.BatchNorm1d(out_features)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out


class SameBlock2d(nn.Module):
    def __init__(self, in_features, out_features, kernel_size=3, padding=1):
        super().__init__()
        self.conv = nn.Conv2d(in_features, out_features, kernel_size, padding=padding)
        self.norm = nn.BatchNorm2d(out_features)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        out = self.conv(x)
        out = self.norm(out)
        out = self.relu(out)
        return out


class AdaAT(nn.Module):
    """简化的自适应变换"""

    def __init__(self, para_ch, feature_ch):
        super().__init__()
        self.feature_ch = feature_ch
        self.scale = nn.Sequential(
            nn.Linear(para_ch, feature_ch),
            nn.Sigmoid()
        )
        self.translation = nn.Sequential(
            nn.Linear(para_ch, feature_ch),
            nn.Tanh()
        )

    def forward(self, feature_map, para_code):
        # 应用缩放和平移
        # feature_map: (B, C, H, W)
        # para_code: (B, para_ch)
        scale = self.scale(para_code).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)
        trans = self.translation(para_code).unsqueeze(-1).unsqueeze(-1)  # (B, C, 1, 1)

        # 应用变换
        trans_feature = feature_map * scale + trans
        return trans_feature


class DINetV1(nn.Module):
    """DINet V1 简化版本"""
    
    def __init__(self, source_channel=3, ref_channel=3, audio_channel=256):
        super().__init__()
        
        # 源图像编码器
        self.source_encoder = nn.Sequential(
            SameBlock2d(source_channel, 64, 7, 3),
            DownBlock2d(64, 128),
            SameBlock2d(128, 128),
            DownBlock2d(128, 256),
            SameBlock2d(256, 256),
            DownBlock2d(256, 512)
        )
        
        # 参考图像编码器
        self.ref_encoder = nn.Sequential(
            SameBlock2d(ref_channel, 64, 7, 3),
            DownBlock2d(64, 128),
            SameBlock2d(128, 128),
            DownBlock2d(128, 256),
            SameBlock2d(256, 256),
            DownBlock2d(256, 512)
        )
        
        # 变换网络
        self.trans_net = nn.Sequential(
            SameBlock2d(1024, 256),
            SameBlock2d(256, 256, 11, 5),
            SameBlock2d(256, 256, 11, 5),
            DownBlock2d(256, 256),
            SameBlock2d(256, 256, 7, 3),
            SameBlock2d(256, 256, 7, 3),
            DownBlock2d(256, 256),
            SameBlock2d(256, 256, 5, 2),
            DownBlock2d(256, 256, 5, 2),
            DownBlock2d(256, 256),
            nn.AdaptiveAvgPool2d(1)
        )
        
        # 音频编码器
        self.audio_encoder = nn.Sequential(
            SameBlock1d(audio_channel, 256, 5, 2),
            ResBlock1d(256, 256),
            DownBlock1d(256, 256),
            ResBlock1d(256, 256),
            DownBlock1d(256, 256),
            nn.AdaptiveAvgPool1d(1)
        )
        
        # 外观网络
        self.appearance_net = nn.Sequential(
            SameBlock2d(512, 512, 5, 2),
            ResBlock2d(512, 512),
            ResBlock2d(512, 512),
            ResBlock2d(512, 512),
            ResBlock2d(512, 512),
            ResBlock2d(512, 512),
            ResBlock2d(512, 512)
        )
        
        # 自适应变换
        self.adaAT = AdaAT(512, 512)
        
        # 解码器
        self.decoder = nn.Sequential(
            SameBlock2d(1024, 512),
            UpBlock2d(512, 512),
            ResBlock2d(512, 512),
            UpBlock2d(512, 256),
            ResBlock2d(256, 256),
            UpBlock2d(256, 128),
            ResBlock2d(128, 128),
            nn.Conv2d(128, 3, 7, padding=3),
            nn.Sigmoid()
        )
    
    def forward(self, source_img, ref_img, audio_feature):
        # 编码源图像
        source_feat = self.source_encoder(source_img)  # (B, 512, H/32, W/32)

        # 编码参考图像
        ref_feat = self.ref_encoder(ref_img)  # (B, 512, H/32, W/32)

        # 计算变换参数
        img_para = self.trans_net(torch.cat([source_feat, ref_feat], 1))  # (B, 256, 1, 1)
        img_para = img_para.squeeze(-1).squeeze(-1)  # (B, 256)
        audio_para = self.audio_encoder(audio_feature).squeeze(-1) * 1.5  # (B, 256)
        trans_para = torch.cat([img_para, audio_para], 1)  # (B, 512)
        
        # 外观变换
        ref_trans = self.appearance_net(ref_feat)
        ref_trans = self.adaAT(ref_trans, trans_para)
        
        # 解码
        merge_feat = torch.cat([source_feat, ref_trans], 1)
        out = self.decoder(merge_feat)
        
        return out


if __name__ == "__main__":
    # 测试模型
    model = DINetV1(3, 3, 256)
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # 测试前向传播
    ref = torch.randn(1, 3, 256, 256)
    audio = torch.randn(1, 256, 20)
    
    with torch.no_grad():
        out = model(ref, ref, audio)
        print(f"Output shape: {out.shape}")
    print("DINetV1 test passed!")
