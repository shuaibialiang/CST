# src/rl_environment.py (支持离散参数A的最终版)

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch
import yaml
from src.simulation.cst_connector import run_single_simulation
import pandas as pd
import logging
class InverseDesignEnv(gym.Env):
    """
    用于逆向设计的自定义Gymnasium环境。
    增加了对参数'A'的离散化处理。
    """
    def __init__(self, surrogate_model, input_scaler, output_scaler, device):
        super().__init__()

        self.surrogate_model = surrogate_model.to(device).eval()
        self.input_scaler = input_scaler
        self.output_scaler = output_scaler
        self.device = device
        
        # --- 常量与超参数 ---
        self.FREQ_START_MHZ = 20.0
        self.FREQ_STEP_MHZ = 0.18
        self.NUM_FREQ_POINTS = 1001
        self.TARGET_FREQ_MHZ = 64.0
        
        # <<< NEW: 定义参数'A'的有效离散值和其在参数列表中的索引 >>>
        self.PARAM_ORDER = ['R', 'A', 'H', 'dc', 'L', 'C']
        self.DISCRETE_A_CHOICES = np.array([4, 8, 12, 16])
        try:
            self.A_PARAM_INDEX = self.PARAM_ORDER.index('A')
        except ValueError:
            raise ValueError("参数'A'必须在PARAM_ORDER列表中。")

        # --- 奖励函数超参数 ---
        self.REWARD_POS_WEIGHT = 20.0
        self.REWARD_AMP_WEIGHT = 1.0
        self.POS_REWARD_SIGMA = 5.0

        self._define_spaces()
        self.current_step = 0
        self.max_steps_per_episode = 1
        self.last_params = None

    def _define_spaces(self):
        num_params = len(self.input_scaler.mean_)
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(num_params,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.NUM_FREQ_POINTS,), dtype=np.float32)

    def _get_spectrum(self, action: np.ndarray):
        """根据动作预测频谱，并返回处理后的原始参数和归一化频谱"""
        # 1. 将SAC的[-1, 1]动作反归一化到原始的物理参数空间
        action_scaled = action * 3
        params_original = self.input_scaler.inverse_transform(action_scaled.reshape(1, -1)).flatten()

        # <<< --- 核心修改：对参数'A'进行离散化处理 --- >>>
        # a. 获取SAC为参数'A'提出的连续值
        continuous_a = params_original[self.A_PARAM_INDEX]
        # b. 在有效选项中找到与它最接近的值
        differences = np.abs(self.DISCRETE_A_CHOICES - continuous_a)
        closest_idx = np.argmin(differences)
        discretized_a = self.DISCRETE_A_CHOICES[closest_idx]
        # c. 用离散值替换掉原来的连续值
        params_original[self.A_PARAM_INDEX] = discretized_a
        # <<< --- 修改结束 --- >>>

        # 2. 将（已修正的）物理参数归一化，以输入代理模型
        params_scaled_for_model = self.input_scaler.transform(params_original.reshape(1, -1))
        params_tensor = torch.from_numpy(params_scaled_for_model).float().to(self.device)
        
        with torch.no_grad():
            predicted_spectrum_scaled = self.surrogate_model(params_tensor)
        predicted_spectrum_raw = torch.from_numpy(self.output_scaler.inverse_transform(predicted_spectrum_scaled)).float().squeeze(0)
        return params_original, predicted_spectrum_raw

    def step(self, action: np.ndarray) -> tuple:
        params_original, predicted_spectrum_scaled = self._get_spectrum(action)
        self.last_params = params_original # 记录最后一次的参数，供回调函数使用

        # --- 计算奖励 (逻辑不变) ---
        pred_peak_idx = torch.argmax(predicted_spectrum_scaled).item()
        pred_peak_freq = self.FREQ_START_MHZ + pred_peak_idx * self.FREQ_STEP_MHZ
        pos_error = abs(pred_peak_freq - self.TARGET_FREQ_MHZ)
        position_reward = np.exp(-pos_error / self.POS_REWARD_SIGMA)
        target_freq_idx = int((self.TARGET_FREQ_MHZ - self.FREQ_START_MHZ) / self.FREQ_STEP_MHZ)
        pred_peak_amplitude_scaled = predicted_spectrum_scaled[target_freq_idx].item()
        amplitude_reward = pred_peak_amplitude_scaled
        total_reward = (self.REWARD_POS_WEIGHT * position_reward + self.REWARD_AMP_WEIGHT * amplitude_reward)

        # ... (step函数的其余部分不变) ...
        self.current_step += 1
        terminated = self.current_step >= self.max_steps_per_episode
        next_observation = predicted_spectrum_scaled.cpu().numpy()
        info = {'predicted_peak_freq': pred_peak_freq}
        return next_observation, total_reward, terminated, False, info

    def reset(self, seed=None, options=None):
        # ... (reset函数不变) ...
        super().reset(seed=seed)
        self.current_step = 0
        initial_observation = np.zeros(self.NUM_FREQ_POINTS, dtype=np.float32)
        info = {}
        return initial_observation, info
    
class InverseDesignEclipseEnv(gym.Env):
    """
    用于 MRI 超材料逆向设计的强化学习环境 (CST 在线仿真版)。
    
    目标: 寻找 3 个电容参数 (C1, C2, C3)，使得 CST 仿真得到的磁场强度频谱
          满足单峰、高强度的奖励函数要求。
    """
    def __init__(self, config,logger=None):
        super().__init__()

        # --- 文件路径配置 ---
        self.config = config  # CST 仿真配置字典
        self.logger = logger
        # --- 物理参数范围 ---
        self.CAP_MIN = 1.0   # pF
        self.CAP_MAX = 120.0 # pF
        
        # --- 动作空间 (Action Space) ---
        # SAC 算法通常输出 [-1, 1] 的标准化动作
        # 我们将在 step 中将其映射到 [1, 120]
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(3,), dtype=np.float32)

        # --- 观察空间 (Observation Space) ---
        # 观察是仿真得到的频谱数据 (Log Field Intensity)
        # 假设 CST 导出 1001 个频点
        self.NUM_FREQ_POINTS = 1001 
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(self.NUM_FREQ_POINTS,), dtype=np.float32)

        # --- 状态记录 ---
        self.current_step_count = 0
        self.max_steps_per_episode = 1 # 每次 step 都是一次完整的仿真设计，通常设为1或者较小值
        self.last_capacitors = None

    def _map_action_to_physical(self, action):
        """
        将 [-1, 1] 的动作空间映射到 [1, 120] pF 的物理空间
        公式: value = min + (action + 1) * 0.5 * (max - min)
        """
        # 截断以防万一
        action = np.clip(action, -1.0, 1.0)
        physical_caps = self.CAP_MIN + (action + 1.0) * 0.5 * (self.CAP_MAX - self.CAP_MIN)
        return physical_caps
    def _calculate_mri_reward(self,freqs, log_field_intensity, target_freq=63.8, window_bw=2.0):
        """
        基于 Log 磁场强度的单峰优化奖励函数
        
        Args:
            freqs (np.array): 频率数组 (MHz)
            log_field_intensity (np.array): 取过 Log 的磁场强度数据 (如 dB 或 ln(H))。
                                        注意：值越大代表场越强 (例如 -20 > -50)。
            target_freq (float): 目标频率 63.8 MHz
            window_bw (float): 目标窗口宽度 (MHz)
            
        Returns:
            float: Reward 值
        """
        # 1. 预处理：
        # 用户指出数据已经是 Log 后的场强，因此值越大越强。
        # 不需要 np.abs()，因为 Log 值可能是负数，保留符号才能维持正确的大小关系。
        # 为了在后续计算权重时不出现符号反转问题，我们计算一个相对底噪的“相对强度”。
        raw_response = log_field_intensity
        global_min = np.min(raw_response)
        
        # 将曲线整体抬升，使得最小值为 0。这用于计算基于幅度的权重，保证是正激励。
        # shifted_response 越大，说明相对于底噪越强。
        response_shifted = raw_response - global_min
        
        # 2. 识别关键特征
        # 定义目标窗口索引
        idx_target = (freqs >= target_freq - window_bw) & (freqs <= target_freq + window_bw)
        idx_outside = ~idx_target
        
        # 初始化变量
        peak_main_shifted = 0.0
        freq_main = 0.0
        peak_sidelobe_shifted = 0.0
        
        # 获取窗口内最大值 (主峰)
        if np.any(idx_target):
            # 在目标窗口内找最大值
            local_idx_max = np.argmax(response_shifted[idx_target])
            # 获取对应的 shifted 值 (用于权重)
            peak_main_shifted = response_shifted[idx_target][local_idx_max]
            # 获取对应的原始 Log 值 (用于记录或绝对阈值判断，如有需要)
            # peak_main_raw = raw_response[idx_target][local_idx_max]
            
            # 找到主峰对应的频率
            freq_main = freqs[idx_target][local_idx_max]
        
        # 获取窗口外最大值 (副峰)
        if np.any(idx_outside):
            peak_sidelobe_shifted = np.max(response_shifted[idx_outside])
        
        # ================= 核心奖励计算 =================
        
        # Term 1: 频率精准度 (Gaussian Guidance)
        # 目标：不仅要频率对准，而且强度要大。
        # 使用 shifted 值，确保哪怕原始 Log 值是负的，这里也是正向激励。
        freq_error = abs(freq_main - target_freq)
        # sigma=0.5: 偏离 0.5MHz 奖励衰减到 60%，偏离 1MHz 衰减到 13%
        R_freq = peak_main_shifted * np.exp(-(freq_error**2) / (2 * 0.5**2))
        
        # Term 2: 单模态纯度 (Side-Lobe Suppression)
        # 在 Log 域中，线性域的“主副峰比值”变成了“主副峰差值”。
        # 我们希望 (Main - Side) 越大越好。
        # diff_val 越大，说明主峰相对于副峰越突出。
        diff_val = peak_main_shifted - peak_sidelobe_shifted
        
        # 如果 diff_val > 0，说明主峰强于副峰（好）；反之则副峰更强（坏）。
        # 系数 2.0 用于放大这一项的权重，强力抑制多模态分裂。
        R_purity = 2.0 * diff_val
        
        # Term 3: 绝对强度奖励 (Intensity Bonus)
        # 鼓励整体场强更高（耦合效率更高）。
        R_intensity = peak_main_shifted * 0.5

        # 组合总奖励
        Total_Reward = 1.0 * R_freq + 2 * R_purity + 1.0 * R_intensity
        
        # 异常保护：如果整个信号极弱（例如全是底噪，response_shifted 接近 0）
        if peak_main_shifted < 1e-3: 
            Total_Reward = -10.0

        return Total_Reward
    def _run_cst_simulation(self, config, params_override):
        """
        核心交互函数：调用 CST 进行在线仿真。
        
        注意：这里是一个基于 Python COM 接口 (win32com) 的逻辑框架。
        您需要根据您现有的 'cst_interface.py' 将具体实现填入此处。
        """
        output_path,_,_ = run_single_simulation(config, params_override,self.logger)
        # 读取仿真结果
        try:
            # 使用您提供的参数读取格式
            df = pd.read_csv(output_path/"1dh.txt", sep='\s+', skiprows=2, header=None)
            freqs = df.iloc[:, 0].values
            # 假设第二列是场强 (Log Mag)
            field_intensity = df.iloc[:, 1].values
            
            # 简单检查数据长度
            if len(freqs) != self.NUM_FREQ_POINTS:
                # 如果长度不一致，进行插值处理以匹配 Observation Space
                target_freqs = np.linspace(freqs.min(), freqs.max(), self.NUM_FREQ_POINTS)
                field_intensity = np.interp(target_freqs, freqs, field_intensity)
                freqs = target_freqs
                
            return freqs, field_intensity
            
        except Exception as e:
            print(f"[Env Error] Failed to read simulation result: {e}")
            # 返回全零数据作为惩罚
            return np.zeros(self.NUM_FREQ_POINTS), np.zeros(self.NUM_FREQ_POINTS) - 100

    def _mock_cst_result_file(self, seed_val):
        """仅用于调试：生成假的 1dh.txt"""
        freqs = np.linspace(20, 100, self.NUM_FREQ_POINTS)
        # 模拟一个受电容影响的峰值
        center_freq = 63.8 + (seed_val - 60) * 0.5 # 简单的偏移逻辑
        response = -20 * np.log10(np.abs(freqs - center_freq) + 0.1) 
        
        with open(self.result_file_path, 'w') as f:
            f.write("Title\nParameters\n")
            for fr, val in zip(freqs, response):
                f.write(f"{fr} {val}\n")

    def step(self, action: np.ndarray) -> tuple:
        # 1. 动作映射: [-1, 1] -> [1, 120] pF
        physical_caps = self._map_action_to_physical(action)
        self.last_capacitors = physical_caps
        params_override = {
            'C1': int(physical_caps[0]),
            'C2': int(physical_caps[1]),
            'C3': int(physical_caps[2])
        }
        # 2. 执行 CST 仿真 (耗时操作)
        freqs, field_intensity = self._run_cst_simulation(self.config, params_override)

        # 3. 计算奖励 (使用外部定义的复杂奖励函数)
        # 注意：field_intensity 应该是 Log 后的数据 (dB)，如果 CST 导出的是线性值，请在此处 np.log10
        reward = self._calculate_mri_reward(
            freqs=freqs, 
            log_field_intensity=field_intensity, 
            target_freq=63.8, 
            window_bw=2.0
        )

        # 4. 组装 Observation
        # 直接将频谱作为观测值输入给 Agent
        # 为了网络稳定性，建议对 Observation 进行简单的归一化 (视具体数值范围而定)
        observation = field_intensity.astype(np.float32)

        # 5. 终止条件
        # 单步任务通常 step 后即终止，或者设定 max_steps
        self.current_step_count += 1
        terminated = False 
        truncated = False
        
        # 如果达到最大步数 (在 CST 在线优化中，通常由外部循环控制 Episode)
        if self.current_step_count >= self.max_steps_per_episode:
            terminated = True

        # 6. Info
        info = {
            'capacitors': physical_caps,
            'peak_val': np.max(field_intensity),
            'peak_freq': freqs[np.argmax(field_intensity)]
        }

        return observation, float(reward), terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_step_count = 0
        
        # 返回一个初始的空观测 (全0或底噪)
        # 因为 CST 还没跑，没有真实数据
        initial_observation = np.zeros(self.NUM_FREQ_POINTS, dtype=np.float32) - 80.0 
        info = {}
        
        return initial_observation, info

# 使用示例
if __name__ == "__main__":
    # 配置路径
    logger = logging.getLogger(__name__)
    config_path = "configs/eclipse.yaml"
    with open(config_path, 'r', encoding='utf-8') as f:
        cst_config = yaml.safe_load(f)
    env = InverseDesignEclipseEnv(cst_config, logger=logger)
    
    # 测试随机动作
    obs, info = env.reset()
    action = env.action_space.sample() # 随机生成 [-1, 1] 的动作
    
    print("Sample Action:", action)
    obs, reward, term, trunc, info = env.step(action)
    
    print(f"Reward: {reward}")
    print(f"Physical Caps: {info['capacitors']}")