# src/rl_callback.py

import torch
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3.common.callbacks import BaseCallback
from tqdm import tqdm
from pathlib import Path
import logging

# 使用模块级logger进行文本日志记录
logger = logging.getLogger(__name__)

class TqdmAndPlottingCallback(BaseCallback):
    """
    一个集成了Tqdm进度条、定期绘图和历史数据记录的自定义回调。
    """
    def __init__(self, plot_freq: int, output_scaler, writer, verbose=0):
        super().__init__(verbose)
        self.plot_freq = plot_freq
        self.output_scaler = output_scaler
        self.writer = writer  # 接收外部创建的SummaryWriter实例
        self.pbar = None
        self.best_reward = -np.inf
        self.best_params = None
        # 初始化列表以记录历史数据，用于绘制最终的学习曲线
        self.reward_history = []
        self.step_history = []

    def _on_training_start(self) -> None:
        """在训练开始时被调用，初始化tqdm进度条。"""
        self.pbar = tqdm(total=self.model._total_timesteps, desc="RL Agent Training", unit="step")

    def _on_step(self) -> bool:
        """在每个环境步骤后被调用。"""
        self.pbar.update(1)
        
        # 检查是否有回合刚刚结束 (通过Monitor包装器)
        if np.any(self.locals["dones"]):
            for info in self.locals["infos"]:
                if "episode" in info:
                    episode_reward = info["episode"]["r"]
                    
                    # 记录每个回合的奖励和当前步数
                    self.reward_history.append(episode_reward)
                    self.step_history.append(self.num_timesteps)

                    # 如果当前回合的奖励是历史最佳，则记录下来
                    if episode_reward > self.best_reward:
                        self.best_reward = episode_reward
                        # 从环境中获取与这个最佳回合对应的最新参数
                        self.best_params = self.training_env.get_attr('last_params')[0]
                        # 在tqdm进度条上动态显示当前找到的最佳奖励
                        self.pbar.set_postfix(best_reward=f"{self.best_reward:.3f}")

        # 定期（根据plot_freq）并且在记录到有效最佳参数后，绘制频谱图
        if self.n_calls > 0 and self.n_calls % self.plot_freq == 0 and self.best_params is not None:
            self._plot_best_spectrum()
            
        return True

    def _plot_best_spectrum(self):
        """使用当前记录的最佳参数生成频谱图，并记录到TensorBoard。"""
        logger.info(f"Step {self.n_calls}: Generating intermediate best prediction plot...")
        
        # 从环境中获取代理模型和相关组件
        model = self.training_env.get_attr('surrogate_model')[0]
        device = self.training_env.get_attr('device')[0]
        input_scaler = self.training_env.get_attr('input_scaler')[0]
        
        # 使用最佳参数进行一次预测
        params_scaled = input_scaler.transform(self.best_params.reshape(1, -1))
        params_tensor = torch.from_numpy(params_scaled).float().to(device)

        with torch.no_grad():
            pred_scaled = model(params_tensor)
        
        pred_original = self.output_scaler.inverse_transform(pred_scaled.cpu().numpy())
        np.savez(Path(self.writer.log_dir) / f"best_spectrum_step_{self.n_calls}.npz", 
                 params=self.best_params, spectrum=pred_original.flatten())
        # 创建一个符合科研规范的图表
        fig, ax = plt.subplots(figsize=(8, 6), dpi=150)
        x_axis = np.linspace(20, 200, 1001)
        
        ax.plot(x_axis, pred_original.flatten(), label=f'Best Spectrum Found (Step {self.n_calls})', color='#EE7733', linewidth=2)
        ax.axvline(x=64, color='green', linestyle='--', label='Target Frequency (64 MHz)')
        ax.set_title(f'Intermediate Best Prediction at Step {self.n_calls}')
        ax.set_xlabel('Frequency (MHz)')
        ax.set_ylabel('Value (dB)')
        ax.legend()
        ax.grid(True, linestyle='--', alpha=0.7)
        fig.tight_layout()
        
        # 使用我们传入的writer对象的add_figure方法
        self.writer.add_figure(f"Intermediate_Plots/Best_Prediction", fig, global_step=self.n_calls)
        plt.close(fig)

    def _on_training_end(self) -> None:
        """在训练结束时被调用，关闭进度条。"""
        if self.pbar is not None:
            self.pbar.close()
            self.pbar = None