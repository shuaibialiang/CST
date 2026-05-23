# src/models/unet.py

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

class DoubleConvBlock(nn.Module):
    """(Convolution => [BN] => ReLU) * 2"""
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)

class UNet1D(nn.Module):
    """
    一个简洁有效的生成式1D U-Net解码器。
    它将一个低维参数向量解码为一个高维的长序列。
    """
    def __init__(
        self, 
        input_size: int, 
        output_seq_len: int,
        start_channels: int = 512, # 瓶颈层的通道数
        depth: int = 4              # 上采样块的数量
    ):
        """
        Args:
            input_size (int): 输入参数向量的维度。
            output_seq_len (int): 目标输出序列的长度。
            start_channels (int): 解码器最深层（瓶颈层）的通道数。
            depth (int): 解码器的深度，即上采样块的数量。
        """
        super().__init__()
        self.output_seq_len = output_seq_len

        # 1. 初始映射层
        # 计算解码器开始时的序列长度
        self.start_len = self.output_seq_len // (2**depth)
        if self.start_len == 0:
            raise ValueError(f"输出序列长度 {output_seq_len} 相对于深度 {depth} 过短，请减小深度或增加输出长度。")
            
        self.fc = nn.Linear(input_size, start_channels * self.start_len)

        # 2. 上采样/扩张路径
        self.up_blocks = nn.ModuleList()
        
        # 通道数序列，例如: 512 -> 256 -> 128 -> 64
        channels = [start_channels // (2**i) for i in range(depth)]
        
        in_ch = start_channels
        for out_ch in channels[1:]: # 从第二个元素开始
            # 每个上采样块包含 上采样 + 双卷积
            self.up_blocks.append(
                nn.Sequential(
                    nn.Upsample(scale_factor=2, mode='nearest'),
                    DoubleConvBlock(in_ch, out_ch)
                )
            )
            in_ch = out_ch # 更新下一轮的输入通道

        # 3. 最终输出层
        # 最后的通道数是channels列表的最后一个元素
        self.out_conv = nn.Conv1d(channels[-1], 1, kernel_size=1)

    def forward(self, x_params: torch.Tensor) -> torch.Tensor:
        # x_params shape: (Batch, input_size)
        
        # 1. 初始映射和重塑
        x = self.fc(x_params)
        # -> (B, start_channels * start_len)
        x = x.view(x.size(0), -1, self.start_len)
        # -> (B, start_channels, start_len)
        
        # 2. 依次通过所有上采样块
        for up_block in self.up_blocks:
            x = up_block(x)
        
        # 3. 最终输出卷积
        x = self.out_conv(x)
        # -> (B, 1, a_length_close_to_output)

        # 4. 使用线性插值精确调整到目标长度
        if x.shape[2] != self.output_seq_len:
            x = F.interpolate(x, size=self.output_seq_len, mode='linear', align_corners=False)
        
        # -> (B, 1, output_seq_len)
        return x.squeeze(1)


# --- 模型测试模块 ---
if __name__ == '__main__':
    print("--- 正在测试修正后的 UNetGenerator 模型 ---")
    
    BATCH_SIZE = 4
    INPUT_PARAMS = 6
    OUTPUT_SPECTRUM_LENGTH = 1001
    
    # 实例化模型，使用默认的架构参数
    model = UNetGenerator(
        input_size=INPUT_PARAMS, 
        output_seq_len=OUTPUT_SPECTRUM_LENGTH
    )
    
    mock_input = torch.randn(BATCH_SIZE, INPUT_PARAMS)
    output = model(mock_input)
    
    print(f"\n输入形状: {mock_input.shape}")
    print(f"输出形状: {output.shape}")
    
    expected_shape = (BATCH_SIZE, OUTPUT_SPECTRUM_LENGTH)
    assert output.shape == expected_shape, \
        f"形状不匹配！期望得到 {expected_shape}，但实际为 {output.shape}"
        
    print(f"\n✅ UNetGenerator 模型测试通过！")
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   模型总可训练参数量: {total_params:,}")