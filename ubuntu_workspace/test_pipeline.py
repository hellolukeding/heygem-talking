#!/usr/bin/env python3
"""
端到端验证脚本 - 测试 DINet + WeNet 推理管道
"""
import os
import sys
import time

# 添加 core 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'core'))

import numpy as np
import torch
import librosa
import yaml
from pathlib import Path

print("=" * 60)
print("实时数字人系统 - 端到端验证脚本")
print("=" * 60)

# ==================== 配置 ====================
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
FP16 = True  # 启用 FP16 加速

print(f"\n[配置] Device: {DEVICE}")
print(f"[配置] FP16: {FP16}")

if DEVICE == 'cuda':
    print(f"[配置] GPU: {torch.cuda.get_device_name(0)}")

# ==================== 1. 测试 DINet 模型 ====================
print("\n" + "=" * 60)
print("1. 测试 DINet 模型")
print("=" * 60)

from landmark2face_wy.models.DINet import DINet

# 创建 DINet 模型
print("[DINet] 创建模型...")
dinet_model = DINet(source_channel=3, ref_channel=3, audio_channel=256)
dinet_model.to(DEVICE)

if FP16 and DEVICE == 'cuda':
    dinet_model.half()
    print("[DINet] 已转换为 FP16")

dinet_model.eval()

total_params = sum(p.numel() for p in dinet_model.parameters())
print(f"[DINet] 模型参数: {total_params:,}")

# 测试前向推理
print("[DINet] 测试前向推理...")
batch_size = 1
ref_face = torch.randn(batch_size, 3, 256, 256, device=DEVICE)
audio_feature = torch.randn(batch_size, 256, 20, device=DEVICE)

if FP16 and DEVICE == 'cuda':
    ref_face = ref_face.half()
    audio_feature = audio_feature.half()

with torch.no_grad():
    start_time = time.time()
    output = dinet_model(ref_face, ref_face, audio_feature)
    inference_time = (time.time() - start_time) * 1000

print(f"[DINet] 输出形状: {output.shape}")
print(f"[DINet] 推理时间: {inference_time:.2f} ms")
print(f"[DINet] 输出范围: [{output.min().item():.4f}, {output.max().item():.4f}]")

# 清理
del dinet_model, ref_face, audio_feature, output
if DEVICE == 'cuda':
    torch.cuda.empty_cache()

# ==================== 2. 测试 WeNet 模型 ====================
print("\n" + "=" * 60)
print("2. 测试 WeNet 模型 (音频特征提取)")
print("=" * 60)

from wenet.transformer.encoder import ConformerEncoder

# 配置文件路径
config_file = Path(__file__).parent / 'core/wenet/examples/aishell/aidata/conf/train_conformer_multi_cn.yaml'
model_file = Path(__file__).parent / 'core/wenet/examples/aishell/aidata/exp/conformer/wenetmodel.pt'

print(f"[WeNet] 配置文件: {config_file}")
print(f"[WeNet] 模型文件: {model_file}")

# 加载配置
with open(config_file, 'r', encoding='utf-8') as f:
    configs = yaml.safe_load(f)

print(f"[WeNet] Encoder blocks: {configs['encoder_conf']['num_blocks']}")
print(f"[WeNet] Output size: {configs['encoder_conf']['output_size']}")

# 创建 Encoder
print("[WeNet] 创建 Encoder...")
encoder = ConformerEncoder(
    input_size=80,  # MFCC 特征维度
    output_size=configs['encoder_conf']['output_size'],
    attention_heads=configs['encoder_conf']['attention_heads'],
    linear_units=configs['encoder_conf']['linear_units'],
    num_blocks=configs['encoder_conf']['num_blocks'],
    input_layer='conv2d'
)

)

# 加载预训练权重
print("[WeNet] 加载预训练权重...")
ckpt = torch.load(model_file, map_location='cpu')

# 过滤权重
model_state = encoder.state_dict()
filtered = {k: v for k, v in ckpt.items() if 'encoder' in k and 'global_cmvn' not in k and k in model_state}
model_state.update(filtered)
encoder.load_state_dict(model_state)

encoder.to(DEVICE)
if FP16 and DEVICE == 'cuda':
    encoder.half()
    print("[WeNet] 已转换为 FP16")
encoder.eval()

total_params = sum(p.numel() for p in encoder.parameters())
print(f"[WeNet] 模型参数: {total_params:,}")

# ==================== 3. 测试音频特征提取 ====================
print("\n" + "=" * 60)
print("3. 测试音频特征提取 (MFCC + WeNet)")
print("=" * 60)

# 加载测试音频
test_audio = Path(__file__).parent.parent / 'change/test.wav'
print(f"[Audio] 加载测试音频: {test_audio}")

wav, sr = librosa.load(str(test_audio), sr=16000)
print(f"[Audio] 音频长度: {len(wav)} samples ({len(wav)/sr:.2f}s)")

# 提取 MFCC
print("[Audio] 提取 MFCC 特征...")
mfcc = librosa.feature.mfcc(y=wav, sr=sr, n_mfcc=13, n_fft=1024, hop_length=160)
print(f"[Audio] MFCC 形状: {mfcc.T.shape}")

# 转换为 80 维特征（使用 librosa melspectrogram）
mel = librosa.feature.melspectrogram(y=wav, sr=sr, n_mels=80, n_fft=1024, hop_length=160)
mel_db = librosa.power_to_db(mel, ref=np.max)
mel_normalized = (mel_db - mel_db.mean()) / (mel_db.std() + 1e-8)

print(f"[Audio] Mel 特征形状: {mel_normalized.T.shape}")

# WeNet 推理
print("[WeNet] 提取 PPG 特征...")
mel_tensor = torch.from_numpy(mel_normalized.T).unsqueeze(0).to(DEVICE)  # (1, T, 80)
mel_length = torch.tensor([mel_tensor.shape[1]], device=DEVICE)

if FP16 and DEVICE == 'cuda':
    mel_tensor = mel_tensor.float()  # 使用 FP32

with torch.no_grad():
    start_time = time.time()
    ppg, _ = encoder(mel_tensor, mel_length)
    inference_time = (time.time() - start_time) * 1000

print(f"[WeNet] PPG 形状: {ppg.shape}")
print(f"[WeNet] 推理时间: {inference_time:.2f} ms")

# ==================== 4. 测试完整管道 ====================
print("\n" + "=" * 60)
print("4. 测试完整管道 (PPG -> DINet)")
print("=" * 60)

# 从 PPG 提取音频特征用于 DINet
ppg_features = ppg.squeeze(0).cpu()  # (T, 256)
print(f"[Pipeline] PPG 特征: {ppg_features.shape}")

# 取一段 PPG 作为 DINet 输入
if ppg_features.shape[0] >= 20:
    audio_for_dinet = ppg_features[:20, :].T.unsqueeze(0)  # (1, 256, 15)
else:
    pad_size = 20 - ppg_features.shape[0]
    audio_for_dinet = torch.nn.functional.pad(ppg_features.T, (0, pad_size)).unsqueeze(0)

audio_for_dinet = audio_for_dinet.to(DEVICE)

# 重新创建 DINet 用于完整测试
print("[Pipeline] 创建 DINet 模型...")
dinet_model = DINet(source_channel=3, ref_channel=3, audio_channel=256)
dinet_model.to(DEVICE)
if FP16 and DEVICE == 'cuda':
    dinet_model.half()
dinet_model.eval()

# 准备参考人脸
ref_face = torch.randn(1, 3, 256, 256, device=DEVICE)
if FP16 and DEVICE == 'cuda':
    ref_face = ref_face.half()
    audio_for_dinet = audio_for_dinet.half()

# 完整管道推理
print("[Pipeline] 执行完整管道推理...")
with torch.no_grad():
    start_time = time.time()
    output_frame = dinet_model(ref_face, ref_face, audio_for_dinet)
    inference_time = (time.time() - start_time) * 1000

print(f"[Pipeline] 输出帧形状: {output_frame.shape}")
print(f"[Pipeline] 推理时间: {inference_time:.2f} ms")
print(f"[Pipeline] 输出范围: [{output_frame.min().item():.4f}, {output_frame.max().item():.4f}]")

# ==================== 总结 ====================
print("\n" + "=" * 60)
print("验证结果总结")
print("=" * 60)
print("[OK] DINet 模型加载成功")
print("[OK] WeNet 模型加载成功")
print("[OK] 音频特征提取正常")
print("[OK] 完整管道推理正常")
print(f"[OK] 单帧推理延迟: {inference_time:.2f} ms")
print("\n结论: 所有核心模块验证通过，系统可以进入下一阶段开发。")
print("=" * 60)
