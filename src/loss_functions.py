# src/loss_functions.py

import torch
import torch.nn as nn
import torch.nn.functional as F

class DynamicWeightedMSELoss(nn.Module):
    """
    一个动态加权的MSE损失函数。
    它会自动检测每个目标频谱中的峰值/谷值，并为这些关键区域分配更高的权重。
    """
    def __init__(self, peak_weight: float = 10.0, window_size: int = 5):
        """
        Args:
            peak_weight (float): 应用于峰值区域的权重乘数。
            window_size (int): 以峰值点为中心，向两侧扩展的窗口大小。
                               总的加权区域宽度为 2 * window_size + 1。
        """
        super().__init__()
        self.peak_weight = peak_weight
        self.window_size = window_size
        self.base_loss = nn.MSELoss(reduction='none') # 我们需要每个点的误差，而不是平均值

    def forward(self, inputs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # 计算基础的、逐点的平方误差
        pointwise_errors = self.base_loss(inputs, targets)
        
        # --- 动态生成权重蒙版 ---
        with torch.no_grad(): # 此过程不应影响梯度计算
            # 1. 创建一个基础权重张量，所有点的权重初始为1
            weights = torch.ones_like(targets)
            
            # 2. 找到每个样本中的谷值点（谐振峰）的索引
            # S参数或场探针的谐振通常是最小值（dB值最小）
            peak_indices = torch.argmax(targets, dim=1)
            
            # 3. 为每个样本的峰值区域赋予更高的权重
            for i in range(targets.size(0)): # 遍历batch中的每个样本
                peak_idx = peak_indices[i]
                start = max(0, peak_idx - self.window_size)
                end = min(targets.size(1), peak_idx + self.window_size + 1)
                weights[i, start:end] = self.peak_weight
        
        # 4. 将权重应用到误差上
        weighted_errors = pointwise_errors * weights
        
        # 返回加权误差的平均值
        return torch.mean(weighted_errors)