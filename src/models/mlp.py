# src/models/mlp.py

import torch
import torch.nn as nn

class MLP(nn.Module):
    """
    一个通用的多层感知机（MLP）模型，用于回归任务。
    它将输入的物理参数映射到输出的频谱。
    """
    def __init__(self, input_size: int, output_seq_len: int, hidden_layers: list = [128, 256, 512]):
        super().__init__()
        
        layers = []
        # 输入层
        layers.append(nn.Linear(input_size, hidden_layers[0]))
        layers.append(nn.ReLU())
        layers.append(nn.BatchNorm1d(hidden_layers[0]))

        # 隐藏层
        for i in range(len(hidden_layers) - 1):
            layers.append(nn.Linear(hidden_layers[i], hidden_layers[i+1]))
            layers.append(nn.ReLU())
            layers.append(nn.BatchNorm1d(hidden_layers[i+1]))
        
        # 输出层
        layers.append(nn.Linear(hidden_layers[-1], output_seq_len))
        
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

# --- 模型测试模块 ---
if __name__ == '__main__':
    print("--- 正在测试 MLP 模型 ---")
    
    # 1. 定义模拟参数
    BATCH_SIZE = 32
    INPUT_PARAMS = 6    # 例如: R, H, A, dc, L, C
    OUTPUT_SPECTRUM_LENGTH = 1001
    
    # 2. 实例化模型
    model = MLP(input_size=INPUT_PARAMS, output_size=OUTPUT_SPECTRUM_LENGTH)
    print(model)
    
    # 3. 创建模拟输入
    # (batch_size, num_features)
    mock_input = torch.randn(BATCH_SIZE, INPUT_PARAMS)
    
    # 4. 执行前向传播
    output = model(mock_input)
    
    # 5. 验证输出形状
    print(f"\n输入形状: {mock_input.shape}")
    print(f"输出形状: {output.shape}")
    
    expected_shape = (BATCH_SIZE, OUTPUT_SPECTRUM_LENGTH)
    assert output.shape == expected_shape, \
        f"形状不匹配！期望得到 {expected_shape}，但实际为 {output.shape}"
        
    print("\n✅ MLP 模型测试通过！")