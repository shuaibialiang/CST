# src/models/conv_transpose.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class UpsampleBlock(nn.Module):
    """一个上采样块，包含 上采样 -> 卷积 -> 批归一化 -> 激活函数"""
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int = 3, stride: int = 1, padding: int = 1):
        super().__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.conv = nn.Conv1d(in_channels, out_channels, kernel_size, stride, padding)
        self.bn = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.upsample(x)
        x = self.conv(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class ConvTransposeNet(nn.Module):
    """
    一个经过重新设计的、结构合理的生成式CNN模型。
    使用上采样块和最终的线性插值来精确控制输出序列长度。
    """
    def __init__(self, input_size: int, output_seq_len: int, start_channels: int = 256, start_seq_len: int = 8):
        """
        初始化模型。

        Args:
            input_size (int): 输入参数的维度。
            output_seq_len (int): 目标输出序列的长度。
            start_channels (int): 初始序列的通道数（深度）。
            start_seq_len (int): 初始序列的长度。
        """
        super().__init__()
        self.output_seq_len = output_seq_len
        self.start_seq_len = start_seq_len

        # 1. 初始全连接层，将输入向量映射到潜空间
        self.fc1 = nn.Linear(input_size, start_channels * start_seq_len)
        self.initial_bn = nn.BatchNorm1d(start_channels)
        self.initial_relu = nn.ReLU()

        # 2. 定义一系列上采样块，逐步放大序列长度
        # (B, 256, 8) -> (B, 128, 16) -> (B, 64, 32) -> (B, 32, 64) -> (B, 16, 128)
        self.decoder = nn.Sequential(
            UpsampleBlock(start_channels, 128),
            UpsampleBlock(128, 64),
            UpsampleBlock(64, 32),
            UpsampleBlock(32, 16),
            UpsampleBlock(16, 8),
            # 经过4次x2上采样，长度变为 8 * 2^4 = 128
        )

        # 3. 最终的卷积层，将通道数降为1，为输出做准备
        # (B, 8, 256) -> (B, 1, 256)
        self.final_conv = nn.Conv1d(8, 1, kernel_size=3, padding=1)
        
        # (可选) 最终的激活函数，可以将输出范围限制在[-1, 1]之间
        # self.final_activation = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 输入形状: (Batch, input_size) e.g., (64, 6)
        
        # 1. 映射到潜空间并重塑为初始序列
        x = self.fc1(x)
        # -> (B, start_channels * start_seq_len)
        x = x.view(x.size(0), -1, self.start_seq_len)
        # -> (B, start_channels, start_seq_len)
        x = self.initial_bn(x)
        x = self.initial_relu(x)
        
        # 2. 通过解码器（上采样块）
        x = self.decoder(x)
        # -> (B, 8, 256)
        
        # 3. 最终卷积层
        x = self.final_conv(x)
        # -> (B, 1, 256)

        # 4. <<< 核心步骤：使用线性插值精确调整到目标长度 >>>
        # F.interpolate 需要 (B, C, L) 格式的输入
        x = F.interpolate(x, size=self.output_seq_len, mode='linear', align_corners=False)
        # -> (B, 1, 1001)

        # if hasattr(self, 'final_activation'):
        #     x = self.final_activation(x)
            
        # 5. 移除通道维度，得到最终输出
        # -> (B, 1001)
        return x.squeeze(1)

# --- 模型测试模块 ---
if __name__ == '__main__':
    print("--- 正在测试重写后的 ConvTransposeNet 模型 ---")
    
    # 1. 定义模拟参数
    BATCH_SIZE = 32
    INPUT_PARAMS = 6
    OUTPUT_SPECTRUM_LENGTH = 1001
    
    # 2. 实例化模型
    model = ConvTransposeNet(input_size=INPUT_PARAMS, output_seq_len=OUTPUT_SPECTRUM_LENGTH,start_channels=64, start_seq_len=4)
    
    # 3. 创建模拟输入
    mock_input = torch.randn(BATCH_SIZE, INPUT_PARAMS)
    
    # 4. 执行前向传播
    output = model(mock_input)
    
    # 5. 验证输入输出形状
    print(f"\n输入形状: {mock_input.shape}")
    print(f"输出形状: {output.shape}")
    
    expected_shape = (BATCH_SIZE, OUTPUT_SPECTRUM_LENGTH)
    assert output.shape == expected_shape, \
        f"形状不匹配！期望得到 {expected_shape}，但实际为 {output.shape}"
        
    print(f"\n✅ ConvTransposeNet 模型测试通过！输入输出形状正确，结构合理。")

    # 打印模型参数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   模型总可训练参数量: {total_params:,}")