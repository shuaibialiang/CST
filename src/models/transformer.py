# src/models/transformer.py

import torch
import torch.nn as nn
import math

class TransformerGenerator(nn.Module):
    """
    一个使用Transformer解码器从低维参数向量生成高维序列的模型。
    非常适合学习输入参数和输出频谱之间的全局依赖关系。
    """
    def __init__(
        self, 
        input_size: int, 
        output_seq_len: int,
        d_model: int = 128, 
        nhead: int = 4, 
        num_decoder_layers: int = 4, 
        dim_feedforward: int = 512,
        dropout: float = 0.1
    ):
        """
        初始化Transformer生成模型。

        Args:
            input_size (int): 输入参数向量的维度 (例如, 6)。
            output_seq_len (int): 目标输出序列的长度 (例如, 1001)。
            d_model (int): Transformer模型的工作维度 (必须是nhead的整数倍)。
            nhead (int): 多头注意力的头数。
            num_decoder_layers (int): 解码器层数。
            dim_feedforward (int): 解码器中前馈层的维度。
            dropout (float): Dropout的比率。
        """
        super().__init__()
        self.output_seq_len = output_seq_len
        self.d_model = d_model

        # 1. 输入参数的嵌入层，将其映射为 "memory"
        self.param_embedding = nn.Linear(input_size, d_model)

        # 2. 可学习的查询序列，作为解码器的初始输入
        # 我们创建一个长度为 output_seq_len 的可学习参数
        self.query_sequence = nn.Parameter(torch.randn(output_seq_len, d_model))
        
        # 3. 位置编码，为查询序列添加顺序信息
        # 这是一个固定的（不可学习的）正弦位置编码
        self.pos_encoder = nn.Parameter(self._generate_positional_encoding(output_seq_len, d_model), requires_grad=False)

        # 4. 标准的Transformer解码器
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout, 
            batch_first=True # 使用 (Batch, Seq, Dim) 的数据格式
        )
        self.transformer_decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_decoder_layers)

        # 5. 最终的输出线性层，将高维特征映射回单个值
        self.fc_out = nn.Linear(d_model, 1)

    def _generate_positional_encoding(self, seq_len, d_model):
        """生成正弦位置编码"""
        position = torch.arange(seq_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model))
        pe = torch.zeros(seq_len, d_model)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        return pe

    def forward(self, x_params: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_params (torch.Tensor): 输入的物理参数，形状为 (Batch, input_size)。
        """
        batch_size = x_params.size(0)
        
        # 1. 生成 memory (B, 1, d_model)
        # 交叉注意力机制需要一个序列作为memory，所以我们增加一个长度为1的序列维度
        memory = self.param_embedding(x_params).unsqueeze(1)
        
        # 2. 准备解码器的输入 (tgt)
        # 广播可学习的查询序列到当前批次大小
        # query_sequence shape: (output_seq_len, d_model)
        # tgt shape: (B, output_seq_len, d_model)
        tgt = self.query_sequence.unsqueeze(0).repeat(batch_size, 1, 1)
        
        # 3. 添加位置编码
        tgt = tgt + self.pos_encoder
        
        # 4. 通过Transformer解码器
        # tgt: (B, output_seq_len, d_model)
        # memory: (B, 1, d_model)
        output = self.transformer_decoder(tgt, memory)
        # output shape: (B, output_seq_len, d_model)
        
        # 5. 通过最终的全连接层
        output = self.fc_out(output)
        # output shape: (B, output_seq_len, 1)
        
        # 6. 移除最后一个维度，得到最终输出
        # output shape: (B, output_seq_len)
        return output.squeeze(-1)


# --- 模型测试模块 ---
if __name__ == '__main__':
    print("--- 正在测试 TransformerGenerator 模型 ---")
    
    # 1. 定义模拟参数
    BATCH_SIZE = 32
    INPUT_PARAMS = 6
    OUTPUT_SPECTRUM_LENGTH = 1001
    
    # 定义模型架构超参数
    D_MODEL = 128      # 模型维度
    N_HEAD = 8         # 注意力头数 (必须能被D_MODEL整除)
    NUM_LAYERS = 4     # 解码器层数
    
    # 2. 实例化模型
    model = TransformerGenerator(
        input_size=INPUT_PARAMS, 
        output_seq_len=OUTPUT_SPECTRUM_LENGTH,
        d_model=D_MODEL,
        nhead=N_HEAD,
        num_decoder_layers=NUM_LAYERS
    )
    
    # 3. 创建模拟输入
    mock_input = torch.randn(BATCH_SIZE, INPUT_PARAMS)
    
    # 4. 执行前向传播
    output = model(mock_input)
    
    # 5. 验证输出形状
    print(f"\n输入形状: {mock_input.shape}")
    print(f"输出形状: {output.shape}")
    
    expected_shape = (BATCH_SIZE, OUTPUT_SPECTRUM_LENGTH)
    assert output.shape == expected_shape, \
        f"形状不匹配！期望得到 {expected_shape}，但实际为 {output.shape}"
        
    print(f"\n✅ TransformerGenerator 模型测试通过！")
    
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"   模型总可训练参数量: {total_params:,}")