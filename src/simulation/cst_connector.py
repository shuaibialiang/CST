# src/simulation/cst_connector.py

import os
import re
import time
import shutil
import logging
import numpy as np  # <<< 导入numpy和pandas
import pandas as pd
import cst.interface
from pathlib import Path
from typing import Dict, Any, List
from src.utils.logger_setup import setup_logger
import glob
from scipy.integrate import quad
from copy import deepcopy
from scipy.interpolate import interp1d
import pickle
import cst.results

##
import yaml

def run_single_simulation(base_config: Dict[str, Any], params_override: Dict[str, Any],logger) -> Path:
    """
    使用给定的参数运行一次完整的CST仿真。

    Args:
        base_config (Dict[str, Any]): 基础配置字典 (从config.yaml加载)。
        params_override (Dict[str, Any]): 需要覆盖的基础几何参数。

    Returns:
        Path: 本次仿真结果的输出路径,
        resonant frequency (MHz):
        max field intensity (dB):
    """
    logger = logging.getLogger(__name__)
    
    # 使用深拷贝，确保不修改原始的base_config
    sim_config = deepcopy(base_config)
    
    # 核心步骤：用传入的参数覆盖配置文件中的默认参数
    sim_config['model_params']['capacitances_pf'].update(params_override)
    
    logger.info(f"--- 开始单次仿真 ---")
    logger.info(f"覆盖后的参数: {sim_config['model_params']}")

    # 初始化具体模型
    model_simulation = EllipseMetamodel(config=sim_config,logger=logger)
    
    # 执行仿真流程
    try:
        with model_simulation as cst_session:
            resonant_freq, max_value = cst_session.run_workflow()
        logger.info(f"单次仿真成功完成。结果路径: {model_simulation.output_path}")
        return model_simulation.output_path, resonant_freq, max_value
        
    except Exception as e:
        model_simulation.cst_env.close()
        logger.error(f"单次仿真中发生错误: {e}", exc_info=True)
        return None
# -------------------------------------------------------------------
#  基类：现在包含通用的连接、执行、导出和后处理功能
# -------------------------------------------------------------------
class CSTConnectorBase:
    def __init__(self, vba_scripts_path: Path, log_level=logging.INFO): # <<< 增加vba脚本路径
        self.cst_env = cst.interface.DesignEnvironment()
        self.mws = None
        self.vba_scripts_path = vba_scripts_path # <<< 保存VBA脚本路径
        self.logger = logging.getLogger(self.__class__.__name__)
        self.logger.setLevel(log_level)

    def __enter__(self):
        self.logger.info(f"正在从创建新的MWS项目")
        self.mws = self.cst_env.new_mws()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.mws:
            self.logger.info("正在关闭MWS项目。")
            self.mws.close()
        if self.cst_env:
            self.logger.info("正在关闭CST环境。")
            self.cst_env.close()
        self.logger.info("CST会话结束。")
        if exc_type:
            self.logger.error(f"发生异常: {exc_val}", exc_info=(exc_type, exc_val, exc_tb))

    def set_parameter(self, name: str, value: Any):
        # <<< set_parameter可以接受表达式
        if isinstance(value, (int, float)):
            self.logger.debug(f"设置浮点参数: {name} = {value}")
            self.mws.model3d.StoreDoubleParameter(name, value)
        else:
            self.logger.debug(f"设置表达式参数: {name} = {value}")
            self.mws.model3d.store_expression(name, str(value))


    def run_solver(self, max_retries: int = 3, retry_delay: int = 5) -> bool:
            """
            运行求解器，包含异常自动重试机制。
            
            Args:
                max_retries (int): 最大重试次数，默认为3次。
                retry_delay (int): 每次重试前的等待时间（秒），默认为5秒。
            """
            self.logger.info(f"开始运行求解器...")
            start_time = time.time()
            
            try:
                # 如果是重试，记录当前尝试次数
                self.logger.info(f"正在进行仿真...")
                
                # 调用求解器
                success = self.mws.model3d.run_solver()
                
                # 如果求解器运行成功，记录时间并返回
                if success:
                    end_time = time.time()
                    self.logger.info(f"求解器运行成功，耗时: {end_time - start_time:.2f} 秒。")
                    return True
                
                # 如果求解器返回False（非异常但失败），主动抛出异常以触发重试逻辑
                # 如果不需要针对返回False的情况重试，可注释掉下面这行
                raise RuntimeError("求解器返回了失败状态 (False)")

            except Exception as e:
                self.logger.warning(f"求解器运行发生异常: {e}")
            
            return False
    

    def _run_vba_script(self,file_name: str = None, params: Dict[str, Any] = None): 
        """执行一个位于vba_scripts目录下的VBA宏脚本。"""
        if file_name:
            script_path = self.vba_scripts_path.parent / file_name
        else:
            script_path = self.vba_scripts_path
        if not script_path.exists():
            self.logger.error(f"VBA脚本未找到: {script_path}")
            return
        self.logger.info(f"正在执行VBA脚本: {script_path.name}")
        with open(script_path, 'r',encoding='gbk') as file:
            script_content = file.read()
        if params:
            for key, val in params.items():
                script_content = script_content.replace(f"{{{{{key}}}}}", str(val))
        if script_content.startswith('Sub Main'):
            self.mws.schematic.execute_vba_code(script_content)
        else:
            self.mws.model3d.add_to_history(f"run_vba: {script_path.name}", script_content)

    def export_s_parameters(self, output_dir: Path):
        """调用VBA导出S参数。"""
        self.logger.info(f"正在导出S参数至: {output_dir}")
        self._run_vba_script("export1d.txt", params={"EXPORT_PATH": output_dir.resolve().as_posix()})
        
    def export_field_monitors(self, output_dir: Path,freq,params: List):
        """调用VBA导出场监视器结果。"""
        self.logger.info(f"正在导出场分布至: {output_dir}")
        self._run_vba_script("export2d.txt", params={"EXPORT_PATH": output_dir.resolve().as_posix(),"freq":freq,
                                                     "STEP_X":params[0],"STEP_Y":params[1],"STEP_Z":params[2],
                                                     "X_MIN":params[3],"X_MAX":params[4],
                                                     "Y_MIN":params[5],"Y_MAX":params[6],
                                                     "Z_MIN":params[7],"Z_MAX":params[8]})
    def set_monitor(self,param):
        self.logger.info(f"正在插入场监视器：频率为{param}MHz")
        self._run_vba_script("set_monitor.txt",params={"freq":param})
    def find_resonant_frequency(self, data_file_path: Path, freq_col: int = 0, mag_col: int = 1, find_mode: str = 'min') -> float:
        """
        从给定的数据文件中读取数据，并寻找谐振频率。

        Args:
            data_file_path (Path): 数据文件的路径 (通常是S参数文件)。
            freq_col (int): 频率数据所在的列索引。
            mag_col (int): 幅度数据所在的列索引。
            find_mode (str): 寻找模式，'min'表示找最小值点，'max'表示找最大值点。

        Returns:
            float: 找到的谐振频率。如果失败则返回0.0。
        """
        if not data_file_path.exists():
            self.logger.error(f"数据文件未找到，无法寻找谐振点: {data_file_path}")
            return 0.0,0.0

        try:
            # 假设文件是空格分隔，并且有几行注释需要跳过
            data = pd.read_csv(data_file_path, sep=r'\s+', skiprows=2, header=None, engine='python')
            data = data.to_numpy()
            
            if find_mode == 'min':
                idx = np.argmin(data[:, mag_col])
            elif find_mode == 'max':
                idx = np.argmax(data[:, mag_col])
            else:
                self.logger.error(f"未知的寻找模式: {find_mode}。请使用 'min' 或 'max'。")
                return 0.0,0.0

            resonant_freq = data[idx, freq_col]
            extrem_value = data[idx, mag_col]
            self.logger.info(f"在文件 {data_file_path.name} 中找到谐振点: {resonant_freq:.4f} GHz (模式: {find_mode})")
            return resonant_freq, extrem_value

        except Exception as e:
            self.logger.error(f"解析文件 {data_file_path.name} 时发生错误: {e}")
            return 0.0,0.0
            
    def save_project(self, save_path: Path):
        """保存CST项目文件。"""
        self.logger.info(f"项目文件将保存至: {save_path}")
        self.mws.save(str(save_path.resolve()), allow_overwrite=True)
        

class CylinderMetamodel(CSTConnectorBase):
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        # <<< 初始化时，需要将VBA脚本路径也传递给基类 >>>
        vba_path = Path(config['cst_settings']['vba_scripts_path'])
        super().__init__(vba_scripts_path=vba_path)
        self.config = config
        self.params = config['model_params']['parameters']
        self.capacitances_pf = config['model_params']['capacitances_pf']['C']
        self.logger = logger
        self.output_path = self._generate_output_path()
        self.R = self.params['R']

    def _generate_output_path(self) -> Path:
        base_path = Path(self.config['output_settings']['base_path'])
        param_str = f"R_{self.params['R']}_A_{self.params['A']}_H_{self.params['H']}_dc_{self.params['dc']}_L_{self.params['L']}_C_{self.capacitances_pf}"
        path = base_path / param_str 
        return path

    def _build_model(self):
        self.logger.info("开始构建模型...")
        self.logger.info(f"模型参数: {self.params}")
        self.logger.info(f"电容值 (pF): {self.capacitances_pf}")
        
        for key, value in self.params.items():
            self.set_parameter(key, value)
            
        self.set_parameter(f'C',self.capacitances_pf*1e-12)
        self._run_vba_script('cylinder.txt')
        self.logger.info("模型构建完成。")
        

    def run_workflow(self):
        self.logger.info(f"开始为模型 {self.output_path.name} 执行完整工作流。")
        self.output_path.mkdir(parents=True, exist_ok=True)
        target_freq = self.config['cst_settings']['default_freq_MHz']

        # 阶段1: 宽带仿真和S参数导出
        self.logger.info("--- 第1阶段：宽带仿真 ---")
        self._build_model()
        self.save_project(self.output_path / "model.cst")
        if not os.path.exists(self.output_path / "1dh.txt"):
            for attempt in range(1, 6):
                self.logger.info(f"宽带仿真尝试第 {attempt} 次...")
                try:
                    if self.run_solver():
                        self.logger.info("宽带仿真成功完成。")
                        self.export_s_parameters(self.output_path)
                        s11_path = self.output_path / "1dh.txt" 
                        resonant_freq, max_value = self.find_resonant_frequency(s11_path, find_mode='max')
                        self.logger.info(f"谐振频率为: {resonant_freq} MHz，最大场强为: {max_value} dB")
                        break
                except Exception as e:
                    self.logger.error(f"宽带仿真尝试第 {attempt} 次失败: {e}")
        return resonant_freq, max_value
        # # 阶段2: 分析结果，设置监视器并再次仿真
        # self.logger.info("--- 第2阶段：场监视器仿真 ---")
        # # 直接调用基类的后处理方法
        # # self.set_parameter("mon_freq", resonant_freq)
        # if abs(resonant_freq-target_freq) < 10:
        #     self.set_monitor(resonant_freq)
        #     if not glob.glob(str(self.output_path / "*2dh.txt")):
        #         if not self.run_solver():
        #             self.logger.error("场监视器仿真失败。")
        #             return

        #     # 阶段3: 导出最终结果并保存
        #     self.export_field_monitors(self.output_path,resonant_freq,[1,1,1,-self.R-10,self.R+10,-self.R-10,self.R+10,0,0])
class EllipseMetamodel(CSTConnectorBase):
    def __init__(self, config: Dict[str, Any], logger: logging.Logger):
        # <<< 初始化时，需要将VBA脚本路径也传递给基类 >>>
        vba_path = Path(config['cst_settings']['vba_scripts_path'])
        super().__init__(vba_scripts_path=vba_path)
        
        self.config = config
        self.params = config['model_params']['parameters']
        self.capacitances_pf = config['model_params']['capacitances_pf']
        self.logger = logger
        self.output_path = self._generate_output_path()
        
    # def _ellipse_points_with_capacitance(self, a, b, n, quarter_values):
    #     """
    #     计算电容点坐标和分配电容值 (优化版)。
    #     使用插值法替代牛顿迭代积分，速度快且稳定。
    #     """
    #     assert n % 4 == 0, "为保证完美对称，建议 n 为 4 的倍数"
    #     # 注意：quarter_values 的长度通常应为 n//4 + 1 (包含0度和90度的点)
        
    #     # 1. 建立高精度的 弧长-参数 映射表
    #     # 采样点越多，等分精度越高，10000点足够满足绝大多数工程需求
    #     num_sample = 10000 
    #     t_samples = np.linspace(0, 2 * np.pi, num_sample)
        
    #     # 计算每个微小段的弧长微分 dl = sqrt(dx^2 + dy^2)
    #     # x = a*cos(t) -> dx/dt = -a*sin(t)
    #     # y = b*sin(t) -> dy/dt =  b*cos(t)
    #     dxdt = -a * np.sin(t_samples)
    #     dydt = b * np.cos(t_samples)
    #     dl = np.sqrt(dxdt**2 + dydt**2)
        
    #     # 使用累积梯形积分计算累积弧长
    #     arc_lengths = np.cumsum(dl) * (t_samples[1] - t_samples[0])
    #     # 归一化：从0开始
    #     arc_lengths -= arc_lengths[0] 
    #     total_length = arc_lengths[-1]
        
    #     # 2. 确定目标弧长位置
    #     # 我们需要 n 个点，分布在 [0, total_length) 区间
    #     # endpoint=False 确保不会包含 2pi (它重叠了 0)
    #     target_lengths = np.linspace(0, total_length, n, endpoint=False)
        
    #     # 3. 使用插值反推对应的 t 值
    #     # interp(x, xp, fp): 想要查找的弧长 x，已知的弧长 xp，对应的 t 值 fp
    #     t_values = np.interp(target_lengths, arc_lengths, t_samples)
        
    #     # 4. 计算坐标
    #     points = [(a * np.cos(t), b * np.sin(t)) for t in t_values]
        
    #     # 5. 分配电容值 (逻辑修正)
    #     # 假设 quarter_values 包含从 0度 到 90度 (含两端) 的值，长度应为 n/4 + 1
    #     # 例如 n=8, quarter需包含 [0, 45, 90] 3个值
        
    #     # 第一象限 (不含90度，防止拼接重复)
    #     q1 = quarter_values[:-1] 
    #     # 第二象限 (从90度开始到180度，镜像Q1的逆序，不含180度)
    #     # 注意：90度处的点是 quarter_values[-1]
    #     q2 = quarter_values[::-1][:-1]
    #     # 第三象限 (镜像Q2)
    #     q3 = q2[::-1] # 其实等于 q1 的数值，但位置不同，这里简化逻辑直接拼数值
    #     # 第四象限
    #     q4 = q1[::-1]
        
    #     # 组装 (这种逻辑需要根据你具体的 quarter_values 定义来微调)
    #     # 下面是一个通用的全对称拼接逻辑：
    #     # 0~90: q_vals
    #     # 90~180: q_vals 翻转 (去掉第一个以免和90重叠)
    #     # ...
    #     # 为了保证严格对应，建议直接根据 n 生成全列表，这里沿用你的逻辑思路进行简化：
        
    #     # 构建一个完整的对称列表
    #     # 这种写法假设 quarter_values 是 [0, ..., 90] 闭区间
    #     base = quarter_values[:-1] # [0, ..., <90]
    #     peak = [quarter_values[-1]] # [90]
        
    #     # 0->90->180->270->0
    #     full_capacitance = (
    #         base +                      # Q1
    #         peak +                      # 90度轴点
    #         base[::-1] +                # Q2
    #         base +                      # Q3 (数值同Q1)
    #         peak +                      # 270度轴点
    #         base[::-1]                  # Q4
    #     )
        
    #     # 截断以防万一 (取决于输入长度是否完美匹配)
    #     full_capacitance = full_capacitance[:n]

    #     result = [(x, y, c) for (x, y), c in zip(points, full_capacitance)]
    #     return list(result)

    def lumped_element_c(self, name,p,h1,h2):
        cmd = """
        With LumpedElement
            .Reset 
            .SetName """+'"'+name+'"'+"""
            .Folder "Folder1" 
            .SetType "RLCSerial"
            .SetR "0"
            .SetL "0"
            .SetC """+str(p[2])+"""
            .SetGs "0"
            .SetI0 "1e-14"
            .SetT "300"
            .SetMonitor "True"
            .SetRadius "0.0"
            .CircuitFileName ""
            .CircuitId "1"
            .UseCopyOnly "True"
            .UseRelativePath "False"
            .SetP1 "False", """+str(p[0])+','+str(p[1])+','+str(h1)+"""
            .SetP2 "False", """+str(p[0])+','+str(p[1])+','+str(h2)+"""
            .SetInvert "False" 
            .Wire "" 
            .Position "end1" 
            .Create
        End With
        """
        return cmd
    def _ellipse_points_with_capacitance(self, a, b, n, quarter_values):
        """
        计算电容点坐标和分配电容值。
        满足：
        1. 电容点沿椭圆弧长均匀分布。
        2. 长轴或短轴上必有电容。
        3. 电容值左右对称，上下对称。

        参数:
            a: 椭圆半长轴长度。
            b: 椭圆半短轴长度。
            n: 电容总数（必须是 2 的倍数）。
            half_values: 半椭圆的电容值（长度为 n // 2）。
        
        返回:
            result: 包含 (x, y, c) 的列表，表示点的坐标及其电容值。
        """
        assert n % 2 == 0, "电容数 n 必须是 2 的倍数"
        assert len(quarter_values) == n // 4 + 1 , "半椭圆的电容值长度必须等于 n // 2"

        # 椭圆的弧长积分函数
        def ellipse_arc_length(t):
            return np.sqrt((a * np.sin(t))**2 + (b * np.cos(t))**2)

        # 计算椭圆的总弧长
        total_length, _ = quad(ellipse_arc_length, 0, 2 * np.pi)

        # 每段弧长
        segment_length = total_length / n

        # 数值求解弧长等距的角度 t
        t_values = [0]  # 起始点 t=0
        for i in range(1, n):
            target_length = i * segment_length

            # 数值方法求解 t
            def arc_length_diff(t):
                arc_length, _ = quad(ellipse_arc_length, 0, t)
                return arc_length - target_length

            # 牛顿迭代法求解 t 值
            t_guess = t_values[-1] + segment_length / max(a, b)  # 初始猜测
            t_new = t_guess
            for _ in range(20):
                f_t = arc_length_diff(t_new)
                f_t_prime = ellipse_arc_length(t_new)
                t_new -= f_t / f_t_prime
                if abs(f_t) < 1e-10:
                    break

            t_values.append(t_new)

        # 计算椭圆上的点
        points = [(a * np.cos(t), b * np.sin(t)) for t in t_values]
        # with open('points.pkl', 'rb') as f:
        #     points = pickle.load(f)

        # 根据对称性分配电容值
        full_capacitance = quarter_values + quarter_values[::-1] + quarter_values[1:] + quarter_values[::-1][:-1] if n%4!=0 else quarter_values + quarter_values[::-1][1:] + quarter_values[1:] + quarter_values[::-1][1:-1]
        result = [(x, y, c) for (x, y), c in zip(points, full_capacitance)]
        return list(result)

    def lumped_element_c(self, name,p,h1,h2):
        cmd = """
        With LumpedElement
            .Reset 
            .SetName """+'"'+name+'"'+"""
            .Folder "Folder1" 
            .SetType "RLCSerial"
            .SetR "0"
            .SetL "0"
            .SetC """+str(p[2])+"""
            .SetGs "0"
            .SetI0 "1e-14"
            .SetT "300"
            .SetMonitor "True"
            .SetRadius "0.0"
            .CircuitFileName ""
            .CircuitId "1"
            .UseCopyOnly "True"
            .UseRelativePath "False"
            .SetP1 "False", """+str(p[0])+','+str(p[1])+','+str(h1)+"""
            .SetP2 "False", """+str(p[0])+','+str(p[1])+','+str(h2)+"""
            .SetInvert "False" 
            .Wire "" 
            .Position "end1" 
            .Create
        End With
        """
        return cmd

    def _generate_output_path(self) -> Path:
        # ... 此方法保持不变 ...
        base_path = Path(self.config['output_settings']['base_path'])
        param_str = f"R1_{self.params['R1']}_R2_{self.params['R2']}_h_{self.params['h']}_L_{self.params['L']}_s2_{self.params['s2']}_dc_{self.params['dc']}_n_{self.params['n']}"
        cap_str = "_".join([f"C{i+1}_{c}" for i, c in enumerate(self.capacitances_pf.values())])
        path = base_path / param_str / cap_str
        return path

    def _build_model(self):
        self.logger.info("开始构建模型...")
        self.logger.info(f"模型参数: {self.params}")
        self.logger.info(f"电容值 (pF): {self.capacitances_pf}")
        
        self.params["z"] = ((self.params["R1"] - self.params["R2"])**2) / ((self.params["R1"] + self.params["R2"])**2)
        self.params["p"] = np.pi*(self.params["R1"]+self.params["R2"])*(1+(3*self.params["z"]/(10+(4-3*self.params["z"])**0.5)))
        self.params["th"] = 2*self.params["L"]+2*self.params["s2"]+self.params["h"]
        self.params["w"] = self.params["p"]*self.params["dc"]/self.params["n"]
        self.params["z"] = ((self.params["R1"] - self.params["R2"])**2) / ((self.params["R1"] + self.params["R2"])**2)
        self.params["p"] = np.pi*(self.params["R1"]+self.params["R2"])*(1+(3*self.params["z"]/(10+(4-3*self.params["z"])**0.5)))
        self.params["th"] = 2*self.params["L"]+2*self.params["s2"]+self.params["h"]
        self.params["w"] = self.params["p"]*self.params["dc"]/self.params["n"]
        for key, value in self.params.items():
            self.set_parameter(key, value)
        for key, value in self.capacitances_pf.items():
            self.set_parameter(key, value*1e-12)
        self._run_vba_script()
        self.C = [c*1e-12 for c in list(self.capacitances_pf.values())]
        points = self._ellipse_points_with_capacitance(self.params['R1'],self.params['R2'],self.params['n'],self.C)
        full_history = ""
        for i in range(len(points)):
                full_history += self.lumped_element_c("element"+str(i+1),points[i],self.params['h']/2,self.params['h']/2+self.params['s2'])
                full_history += self.lumped_element_c("element"+str(i+1)+'_1',points[i],-self.params['h']/2,-self.params['h']/2-self.params['s2'])
        self.mws.model3d.add_to_history("1d_solver" , full_history)
        self.logger.info("模型构建完成。")


    # <<< _find_resonant_frequency 方法已被移除，因为它现在位于基类中 >>>
    def save_results1d(self):
        project = cst.results.ProjectFile(str(self.output_path.resolve())+'/model.cst',allow_interactive=True)
        hx = project.get_3d().get_result_item("1D Results\\Probes\\H-Field\\H-Field (0 0 0)(X) [pw]")
        hy = project.get_3d().get_result_item("1D Results\\Probes\\H-Field\\H-Field (0 0 0)(Y) [pw]")
        np.savez(self.output_path / "data.npz",para=hx.get_parameter_combination(),hx=hx.get_data(),hy=hy.get_data())
        self.logger.info(f"参数和场数据已保存至 {self.output_path}")
    def save_results2d(self):
        project = cst.results.ProjectFile(str(self.output_path.resolve())+'/model.cst',allow_interactive=True)
        h = project.get_3d().get_result_item("2D/3D Results\\H-Field\\h-field (f=64.0) [pw]")
        np.savez(self.output_path / "2d_data.npz",para=h.get_parameter_combination(),h=h.get_data())
        self.logger.info(f"参数和场数据已保存至 {self.output_path}")
    def run_workflow(self):
        # <<< 整个工作流被大大简化和清晰化 >>>
        self.logger.info(f"开始为模型 {self.output_path.name} 执行完整工作流。")
        self.output_path.mkdir(parents=True, exist_ok=True)
        try:
            self.save_results1d()
        except Exception as e:
            # 阶段1: 宽带仿真和S参数导出
            self.logger.info("--- 第1阶段：宽带仿真 ---")
            if not os.path.exists(self.output_path / "data.npz") or not glob.glob(str(self.output_path / "*2dh.txt")):
                self._build_model()
                self.set_monitor(64.0)
                self.set_monitor(128.0)
                for attempt in range(1, 5):
                    try:
                        self.logger.info(f"正在进行第 {attempt} 次尝试...")
                        self.run_solver()
                        self.save_project(self.output_path / "model.cst")
                        self.save_results1d()
                        max_r = max(self.params['R1'],self.params['R2'])
                        # # 阶段3: 导出最终结果并保存
                        self.export_field_monitors(self.output_path,64.0,[1,1,1,-max_r-10,max_r+10,-max_r-10,max_r+10,0,0])
                        self.export_field_monitors(self.output_path,128.0,[1,1,1,-max_r-10,max_r+10,-max_r-10,max_r+10,0,0])
                        break
                    except Exception as e:
                        self.logger.warning(f"第 {attempt} 次尝试失败: {e}")
            else:
                self.logger.info("检测到已有参数文件，跳过求解器运行。")
        # 阶段2: 分析结果，设置监视器并再次仿真
        # 直接调用基类的后处理方法
        # s11_path = self.output_path / "1dh.txt" # 假设VBA导出的文件叫这个名字
        # resonant_freq, max_value = self.find_resonant_frequency(s11_path, find_mode='max')
        # self.logger.info(f"谐振频率为 {resonant_freq} MHz, 最大值为 {max_value}")
        # if resonant_freq == 0.0:
        #     resonant_freq = self.config['cst_settings']['default_freq_MHz']
        #     self.logger.warning(f"无法找到谐振频率，使用默认值: {resonant_freq} MHz")
            
        # self.logger.info("--- 第2阶段：场监视器仿真 ---")

        # if not os.path.exists(self.output_path / "2d_data.npz"):
        # if not glob.glob(str(self.output_path / "*2dh.txt")):
        #     for attempt in range(1, 5):
        #         try:
        #             self.logger.info(f"正在进行第 {attempt} 次尝试...")
        #             self.run_solver()
        #             max_r = max(self.params['R1'],self.params['R2'])
        #             # # 阶段3: 导出最终结果并保存
        #             self.export_field_monitors(self.output_path,64.0,[1,1,1,-max_r-10,max_r+10,-max_r-10,max_r+10,0,0])
        #             self.export_field_monitors(self.output_path,128.0,[1,1,1,-max_r-10,max_r+10,-max_r-10,max_r+10,0,0])
        #             self.save_project(self.output_path / "model.cst")
        #             break
        #         except Exception as e:
        #             self.logger.warning(f"第 {attempt} 次尝试失败: {e}")
        # else:
        #     self.logger.info("检测到已有参数文件，跳过求解器运行。")
        # if not glob.glob(str(self.output_path / "*2dh.txt")):
        #     self._build_model()
        #     if not self.run_solver():
        #         self.logger.error("场监视器仿真失败。")
        #         return

        return 0.0,0.0

class DynamicVbaRunner(CSTConnectorBase):
    """
    动态参数VBA执行器。
    
    特点：
    1. 不预定义参数列表 (如 R, H 等)。
    2. 接收一个任意的参数字典，自动将其全部设置到CST中。
    3. 随后执行指定的VBA脚本 (该脚本可以使用这些参数进行建模或后处理)。
    """
    def __init__(self, config: Dict[str, Any],logger: logging.Logger):
        vba_path = Path(config['cst_settings']['vba_scripts_path'])
        
        super().__init__(vba_scripts_path=vba_path)
        self.logger = logger
        self.params = config['model_params']['parameters']
        self.output_path = Path(config['output_settings']['base_path'])
    def run_workflow(self, 
                     run_solver: bool = True):
        """
        执行动态工作流。

        Args:
            vba_script_name (str): 要执行的VBA脚本文件名。
            parameters (Dict[str, Any]): 动态参数字典 (e.g. {'length': 10, 'width': 5, 'eps': 2.2})。
            output_path (Path, optional): 结果保存路径。
            run_solver (bool): 是否在执行VBA脚本后调用CST求解器。默认为True。
        """
        self.logger.info(f"--- 开始执行动态任务: {self.vba_scripts_path} ---")

        if self.output_path:
            self.output_path.mkdir(parents=True, exist_ok=True)
            self.logger.info(f"输出路径: {self.output_path}")

        # 1. 动态设置所有参数
        # 这是核心：遍历字典，将所有键值对写入CST
        self.logger.info(f"正在设置 {len(self.params)} 个动态参数...")
        for name, value in self.params.items():
            self.set_parameter(name, value*1e-12)
            
        # 2. 执行VBA脚本
        # 通常这个脚本负责根据上面设置的参数建立模型，或者设置边界条件
        script_params = {}
        if self.output_path:
            script_params['EXPORT_PATH'] = self.output_path.as_posix()
            
        self._run_vba_script(params=script_params)

        # 3. (可选) 运行求解器
        # 如果您的VBA脚本只负责建模，那么通常需要在这里显式运行求解器
        if run_solver:
            if not self.run_solver():
                self.logger.error("求解器运行失败！")
                return # 或者抛出异常

        # 4. 保存项目
        if self.output_path:
            save_cst_path = self.output_path / "model_dynamic.cst"
            self.save_project(save_cst_path)
            
        self.logger.info("动态任务执行完毕。")
if __name__ == '__main__':
    # 1. 设置日志
    setup_logger(logs_dir=Path("logs")) # 这个函数会返回一个配置好的logger实例
    logger = logging.getLogger(__name__)
    # 2. 加载配置
    config_path = Path("configs/gongxing.yaml")
    logger.info(f"从 {config_path} 加载配置。")
    with open(config_path, 'r',encoding='utf-8') as f:
        config = yaml.safe_load(f)

    # 3. 初始化具体模型
    # 我们将整个配置字典和logger实例传递进去
    model_simulation = DynamicVbaRunner(config=config, logger=logger)
    
    # 4. 使用上下文管理器执行仿真流程
    # `with`语句将自动处理CST的启动和关闭
    try:
        with model_simulation as cst_session:
            # cst_session 就是 __enter__ 返回的 self (即model_simulation实例)
            cst_session.run_workflow()
        
        logger.info("仿真工作流成功完成！")

    except Exception as e:
        logger.error(f"仿真工作流中发生严重错误: {e}", exc_info=True)