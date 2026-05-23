# sobol_gen.py

import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from scipy.stats import qmc
from typing import Dict, List

def generate_sobol_dataset(
    n_samples_to_add: int,
    n_dimensions: int,
    parameter_bounds: Dict,
    state_file: Path,
    data_file: Path
) -> pd.DataFrame:
    """
    一个功能完备的、支持增量采样的Sobol序列数据集生成器。

    该函数会自动处理状态的保存和加载，以及数据的追加写入。

    Args:
        n_samples_to_add (int): 本次需要新增的样本数量。
        n_dimensions (int): Sobol序列的维度。
        parameter_bounds (Dict): 定义参数范围和依赖关系的字典。
        state_file (Path): 用于保存和加载sampler对象状态的pickle文件路径。
        data_file (Path): 用于保存和追加CSV数据的文件路径。

    Returns:
        pd.DataFrame: 本次新生成的样本数据。
    """
    print("--- [Sobol Sampler] ---")
    # 1. 加载或创建Sobol Sampler状态
    if state_file.exists():
        print(f"检测到状态文件 {state_file}，加载并继续序列。")
        with open(state_file, 'rb') as f:
            sampler = pickle.load(f)
    else:
        print(f"未找到状态文件，将创建新的Sobol序列。")
        sampler = qmc.Sobol(d=n_dimensions, scramble=True)

    # 2. 从sampler继续生成 [0, 1] 区间的新样本点
    print(f"正在生成 {n_samples_to_add} 个新样本点...")
    samples_unit = sampler.random(n=n_samples_to_add)

    # 3. 将新样本点映射到真实的参数空间
    records = []
    # 假设维度顺序与parameter_bounds中的'sobol_dims'顺序一致
    dim_map = parameter_bounds['sobol_dims']

    for i in range(n_samples_to_add):
        # 使用一个字典来临时存储当前样本的[0,1]值
        unit_vals = {dim_name: samples_unit[i, j] for j, dim_name in enumerate(dim_map)}

        # ---- 处理参数依赖和映射 ----
        R = unit_vals['R'] * (parameter_bounds['R'][1] - parameter_bounds['R'][0]) + parameter_bounds['R'][0]
        
        h_ratio_range = parameter_bounds['H_ratio']
        h_ratio = unit_vals['H_ratio'] * (h_ratio_range[1] - h_ratio_range[0]) + h_ratio_range[0]
        H = R * h_ratio
        R1 = 0.8*R
        L = 0.1 * H # 完全依赖

        dc_range = parameter_bounds['dc']
        dc = unit_vals['dc'] * (dc_range[1] - dc_range[0]) + dc_range[0]
        
        c_range = parameter_bounds['capacitances_pf']
        C = unit_vals['capacitances_pf'] * (c_range[1] - c_range[0]) + c_range[0]

        a_choices = parameter_bounds['A_choices']
        A = a_choices[int(unit_vals['A_category'] * len(a_choices))]

        records.append({'R': R, 'R1':R1 ,'H': H, 'A': A, 'dc': dc, 'L': L, 'capacitances_pf': C})
    
    newly_generated_df = pd.DataFrame(records)

    # 4. 将新生成的数据追加到CSV文件中
    print(f"正在将 {len(newly_generated_df)} 条新数据追加到 {data_file}...")
    # 技巧：mode='a'表示追加，header=not data_file.exists()确保只在文件首次创建时写入表头
    newly_generated_df.to_csv(data_file, mode='a', header=not data_file.exists(), index=False)

    # 5. 保存更新后的sampler状态
    print(f"保存更新后的sampler状态到 {state_file}...")
    with open(state_file, 'wb') as f:
        pickle.dump(sampler, f)
        
    print("--- [Sobol Sampler 完成] ---")
    return newly_generated_df


# --- 当这个文件被直接运行时，执行以下测试代码 ---
if __name__ == '__main__':
    print("正在以独立模式运行 sobol_gen.py 进行测试...")
    
    # 1. 定义测试用的参数
    SAMPLES_TO_ADD_THIS_RUN = 1500  # 为了快速测试，每次只加5个
    
    PARAMETER_BOUNDS = {
        # 定义Sobol序列中每个维度的含义，顺序很重要
        'sobol_dims': ['R', 'H_ratio', 'A_category', 'dc', 'capacitances_pf'],
        # 定义每个参数的范围或选项
        'R': [20.0, 300.0],
        'H_ratio': [1.0, 2.5],
        'A_choices': [4, 8, 12, 16],
        'dc': [0.25, 0.9],
        'capacitances_pf': [1.0, 150.0]
    }
    N_DIMENSIONS = len(PARAMETER_BOUNDS['sobol_dims'])

    # 定义测试用的文件路径
    test_state_file = Path("test_sampler_state.pkl")
    test_data_file = Path("test_sobol_dataset.csv")

    # 2. 调用主函数
    new_samples = generate_sobol_dataset(
        n_samples_to_add=SAMPLES_TO_ADD_THIS_RUN,
        n_dimensions=N_DIMENSIONS,
        parameter_bounds=PARAMETER_BOUNDS,
        state_file=test_state_file,
        data_file=test_data_file
    )

    # 3. 打印结果
    print("\n测试完成！")
    print(f"本次运行新生成的 {len(new_samples)} 个样本为:")
    print(new_samples)

    if test_data_file.exists():
        full_dataset = pd.read_csv(test_data_file)
        print(f"\n目前完整的测试数据集 '{test_data_file}' 共有 {len(full_dataset)} 个样本。")