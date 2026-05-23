# src/data_processing/dataset.py

import torch
from torch.utils.data import Dataset
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Tuple
import logging
import joblib

# 配置一个简单的日志记录器，以便在独立运行时能看到信息
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

class MetamaterialDataset(Dataset):
    """
    一个用于电磁超材料仿真数据的PyTorch自定义数据集。
    
    该类设计用于处理物理划分好的数据集，并在数据加载时
    使用预先计算好的scaler进行实时归一化。
    """
    def __init__(
        self, 
        data_folders: List[Path], 
        param_order: List[str], 
        input_scaler, 
        output_scaler, 
        transform=None
    ):
        """
        初始化数据集。

        Args:
            data_folders (List[Path]): 包含样本文件夹的路径列表 (例如, train_folders)。
            param_order (List[str]): 指定输入参数的顺序，确保输入模型时的一致性。
            input_scaler: 已经fit过的、用于输入参数的sklearn scaler对象。
            output_scaler: 已经fit过的、用于输出频谱的sklearn scaler对象。
            transform (callable, optional): 应用于样本的可选转换。
        """
        self.param_order = param_order
        self.transform = transform
        self.input_scaler = input_scaler
        self.output_scaler = output_scaler
        # 验证并只保留包含必需文件的文件夹
        self.data_folders = self._validate_folders(data_folders)

    def _validate_folders(self, folders: List[Path]) -> List[Path]:
        """验证每个文件夹是否包含必须的1dh.txt文件。"""
        valid_folders = []
        for folder in folders:
            if (folder / "1dh.txt").exists():
                valid_folders.append(folder)
            else:
                logging.warning(f"警告：在文件夹 {folder} 中未找到 '1dh.txt'，已将其忽略。")
        
        if folders and not valid_folders:
             logging.error("错误：提供的文件夹列表中没有任何一个包含 '1dh.txt' 文件！")
        return valid_folders

    def __len__(self) -> int:
        """返回数据集中样本的总数。"""
        return len(self.data_folders)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        根据索引 idx 获取一个样本，并进行归一化。
        返回一个元组 (归一化后的输入参数, 归一化后的输出频谱)。
        """
        folder_path = self.data_folders[idx]
        
        try:
            # 从文件夹名称中解析出物理参数
            parts = folder_path.name.split('_')
            params_dict = {parts[i]: float(parts[i+1]) for i in range(0, len(parts), 2)}
            params_np = np.array([params_dict[key] for key in self.param_order], dtype=np.float32).reshape(1, -1)
            
            # 从1dh.txt文件中加载频谱数据
            data = pd.read_csv(folder_path / "1dh.txt", sep=r'\s+', skiprows=2, header=None, engine='python')
            spectrum_series = pd.to_numeric(data.iloc[:, 1], errors='coerce').fillna(0)
            spectrum_np = spectrum_series.values.astype(np.float32).reshape(1, -1)
        except Exception as e:
            logging.error(f"处理文件夹 '{folder_path}' 时发生错误: {e}")
            raise IOError(f"无法处理文件夹: {folder_path}") from e

        # 使用预加载的Scaler进行归一化
        params_scaled = self.input_scaler.transform(params_np)
        spectrum_scaled = self.output_scaler.transform(spectrum_np)
        
        # 转换为PyTorch张量并移除多余的维度
        inputs_tensor = torch.from_numpy(params_scaled).squeeze(0)
        targets_tensor = torch.from_numpy(spectrum_scaled).squeeze(0)
        
        sample = (inputs_tensor, targets_tensor)
        
        if self.transform:
            sample = self.transform(sample)
            
        return sample

# ==============================================================================
#                      独立调试与测试模块 (使用真实数据)
# ==============================================================================
if __name__ == '__main__':
    """
    当此脚本被直接运行时，将使用您本地的真实数据和scaler文件来
    测试Dataset类的功能。
    """
    print("--- 正在以独立模式运行 dataset.py，使用真实数据进行测试 ---")
    
    # --- 1. 测试配置区 ---
    # !! 请确保这些路径与您的项目结构一致 !!
    SPLIT_DATA_ROOT = Path("/Users/housen/Library/Mobile Documents/com~apple~CloudDocs/Documents/cst_python_code/data/cylinder_data")
    SCALER_DIR = Path("/Users/housen/Library/Mobile Documents/com~apple~CloudDocs/Documents/cst_python_code/data/cylinder_data/scalers")
    PARAM_ORDER = ['R', 'A', 'H', 'dc', 'L', 'C']
    NUM_SAMPLES_TO_TEST = 10 # 只加载少量样本进行快速测试，避免占用过多时间
    
    # --- 2. 检查必需的文件和目录是否存在 ---
    print("\n[Check] 检查必需的文件和目录...")
    if not SPLIT_DATA_ROOT.is_dir() or not (SPLIT_DATA_ROOT / 'train').is_dir():
        print(f"❌ 错误：找不到已划分的数据目录 '{SPLIT_DATA_ROOT}/train'。请先运行数据划分脚本。")
    elif not (SCALER_DIR / "input_scaler.joblib").exists():
        print(f"❌ 错误：找不到输入Scaler文件。请先运行预处理脚本计算Scaler。")
    elif not (SCALER_DIR / "output_scaler.joblib").exists():
        print(f"❌ 错误：找不到输出Scaler文件。请先运行预处理脚本计算Scaler。")
    else:
        print("✅ 所需的文件和目录均已找到。")

        # --- 3. 加载真实的Scaler ---
        print("\n[Load] 加载预计算的Scaler...")
        try:
            input_scaler = joblib.load(SCALER_DIR / "input_scaler.joblib")
            output_scaler = joblib.load(SCALER_DIR / "output_scaler.joblib")
            print("  > Scaler加载成功。")
        except Exception as e:
            print(f"❌ 错误：加载Scaler文件时出错: {e}")
            input_scaler, output_scaler = None, None

        if input_scaler and output_scaler:
            # --- 4. 加载部分真实数据进行测试 ---
            print("\n[Load] 加载部分真实训练数据进行测试...")
            train_dir = SPLIT_DATA_ROOT / "train"
            all_train_folders = [d for d in train_dir.iterdir() if d.is_dir()]
            
            if not all_train_folders:
                 print(f"❌ 错误：在 '{train_dir}' 中未找到任何样本文件夹。")
            else:
                test_folders = all_train_folders[:NUM_SAMPLES_TO_TEST]
                print(f"  > 共发现 {len(all_train_folders)} 个训练样本，将使用其中 {len(test_folders)} 个进行测试。")

                # --- 5. 初始化并测试Dataset ---
                print("\n[Test] 初始化Dataset并进行测试...")
                
                dataset = MetamaterialDataset(
                    data_folders=test_folders,
                    param_order=PARAM_ORDER,
                    input_scaler=input_scaler,
                    output_scaler=output_scaler
                )

                print(f"\n  > 数据集中的样本总数: {len(dataset)}")
                
                print("\n--- 检查第一个样本 (dataset[0]) ---")
                inputs, targets = dataset[0]
                
                print(f"  > 输入张量 (X) 形状: {inputs.shape}")
                print(f"  > 输出张量 (Y) 形状: {targets.shape}")
                print(f"  > 归一化后输入的均值 (应接近0): {inputs.mean():.4f}")
                print(f"  > 归一化后输出的均值 (应接近0): {targets.mean():.4f}")

                # --- 6. 测试与DataLoader的配合 ---
                print("\n[Test] 测试与DataLoader的配合...")
                from torch.utils.data import DataLoader
                
                # 使用2个样本进行批处理测试
                data_loader = DataLoader(dataset, batch_size=2, shuffle=True)
                batch_inputs, batch_targets = next(iter(data_loader))
                
                print(f"  > 一个批次 (batch) 的输入形状: {batch_inputs.shape}")
                print(f"  > 一个批次 (batch) 的输出形状: {batch_targets.shape}")
                
                print("\n✅ 所有测试通过！dataset.py 已准备就绪，可以用于训练流程。")