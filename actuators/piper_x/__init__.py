"""PiPER-X 整臂执行器：厂商模型（urdf/、meshes/、piper_x_mujoco/ 原样保留作参考与测试基准）
+ 批量 torch 控制器移植（kinematics.py / control.py）+ 场景嫁接（model.py）+ 执行器（actuator.PiperX）"""

from .actuator import PiperX

__all__ = ["PiperX"]
