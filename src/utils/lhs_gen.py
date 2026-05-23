import numpy as np
import yaml
import logging
import pandas as pd
from pathlib import Path
from scipy.stats import qmc  # 需要 scipy >= 1.7.0
import random

# 假设这些是你已有的辅助函数
# from your_module import run_single_simulation, setup_logger, scientific_plotter

def get_lhs_samples(num_samples, param_bounds, param_steps=None):
    """
    生成拉丁超立方采样 (LHS) 样本，并映射到物理范围。
    
    Args:
        num_samples (int): 需要生成的样本总数
        param_bounds (dict): 参数范围 {'name': [min, max]}
        param_steps (dict): 参数步长 {'name': step}, 用于取整。如果为None则由采样决定。
    
    Returns:
        list of dict: 样本列表，每个元素是 {'L': val, 's': val...}
    """
    param_names = list(param_bounds.keys())
    d = len(param_names)
    
    # 1. 生成 [0, 1] 区间的 LHS 样本
    sampler = qmc.LatinHypercube(d=d, optimization="random-cd")
    sample_norm = sampler.random(n=num_samples)
    
    # 2. 映射到物理范围
    samples = []
    
    # 预处理范围边界
    lows = np.array([param_bounds[k][0] for k in param_names])
    highs = np.array([param_bounds[k][1] for k in param_names])
    
    # 线性映射: val = min + sample * (max - min)
    scaled_samples = qmc.scale(sample_norm, lows, highs)
    
    for i in range(num_samples):
        row = scaled_samples[i]
        sample_dict = {}
        for j, key in enumerate(param_names):
            val = row[j]
            
            # 如果定义了步长，进行量化取整
            if param_steps and key in param_steps:
                step = param_steps[key]
                # Round to nearest step: round(val / step) * step
                # 对于整数步长，这就变成了普通的 round
                val = round(val / step) * step
                
                # 针对浮点数精度问题处理 (e.g. 0.3000000004 -> 0.3)
                if isinstance(step, int):
                    val = int(val)
                else:
                    val = round(val, 5) # 保留5位小数
            
            sample_dict[key] = val
        samples.append(sample_dict)
        
    return samples

def main():
    # 1. 设置日志
    # setup_logger(logs_dir=Path("logs")) # 使用你自己的 logger 设置
    logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger(__name__)
    
    BASE_CONFIG_PATH = Path("configs/eclipse.yaml")
    
    # 2. 定义参数空间 (范围)
    # 更新：将单一 'c' 扩展为 C1, C2, C3，总维度变为 6
    PARAM_BOUNDS = {
        "L":  [10, 50],    # 范围 10-50
        "s":  [0.5, 5.0],  # 范围 0.5-5
        "dc": [0.2, 0.8],  # 范围 0.2-0.8
        "C1": [10, 120],   # 范围 10-120
        "C2": [10, 120],   # 范围 10-120
        "C3": [10, 120]    # 范围 10-120
    }
    
    # 定义步长 (如果你希望数据严格落在网格上，否则深度学习建议用连续值)
    PARAM_STEPS = {
        "L":  1,
        "s":  0.1,
        "dc": 0.05,
        "C1": 1,
        "C2": 1,
        "C3": 1
    }

    # 3. 设置采样数量
    # 建议：对于 6 个参数，建议适当增加样本量以覆盖更高维的空间
    # 5000 个样本对于初步拟合仍然是一个不错的起点
    NUM_SAMPLES = 5000 
    
    logger.info(f"正在生成 {NUM_SAMPLES} 个 LHS 样本 (参数维度: {len(PARAM_BOUNDS)})...")
    samples = get_lhs_samples(NUM_SAMPLES, PARAM_BOUNDS, PARAM_STEPS)
    
    # 可选：保存一下生成的参数表，防止程序中断后不知道跑哪了
    df_samples = pd.DataFrame(samples)
    df_samples.to_csv("generated_params_list.csv", index_label="id")
    logger.info("参数列表已保存至 generated_params_list.csv")

    # 4. 加载基础配置
    if BASE_CONFIG_PATH.exists():
        with open(BASE_CONFIG_PATH, 'r', encoding='utf-8') as f:
            base_config = yaml.safe_load(f)
    else:
        logger.warning(f"配置文件 {BASE_CONFIG_PATH} 不存在，将在仿真函数中处理。")
        base_config = {}

    total = len(samples)

    # 5. 执行循环
    for idx, params_override in enumerate(samples, start=1):
        logger.info(f"========== [ 执行新样本 {idx}/{total} ] ==========")
        logger.info(f"当前参数: {params_override}")
        
        try:
            # 注意：这里调用你自己的仿真函数
            # 假设你的 run_single_simulation 接受字典 params_override
            # outputpath, resonant_freq, max_value = run_single_simulation(base_config, params_override, logger)
            
            # --- 模拟代码 (请替换为真实调用) ---
            # 模拟生成 outputpath
            # outputpath = Path(f"results/sample_{idx}")
            # outputpath.mkdir(parents=True, exist_ok=True)
            # (outputpath / "1dh.txt").touch()
            # -------------------------------
            
            # 假设你已经替换了上面的模拟代码，这里是画图逻辑
            # cst_data_path = outputpath / "1dh.txt"
            # if cst_data_path.exists():
            #     cst_data = pd.read_csv(cst_data_path, sep=r'\s+', skiprows=2, header=None, engine='python')
            #     freq = cst_data.iloc[:, 0].values
            #     s11 = cst_data.iloc[:, 1].values
                
            #     # 保存图片的文件名包含所有参数，方便查阅
            #     img_name = f"L_{params_override['L']}_s_{params_override['s']}_dc_{params_override['dc']}_C1_{params_override['C1']}_C2_{params_override['C2']}_C3_{params_override['C3']}.png"
            #     scientific_plotter(
            #         x_data=freq, 
            #         y_data=s11,
            #         title=f"Sample {idx}",
            #         xlabel="Freq (MHz)", 
            #         ylabel="S11 (dB)", 
            #         save_path=outputpath.parent / img_name
            #     )
            pass # 占位

        except Exception as e:
            logger.error(f"样本 {idx} 执行失败。参数: {params_override}。错误: {e}", exc_info=True)

if __name__ == "__main__":
    main()