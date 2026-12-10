"""执行器接口：仿真组（simulation.group.SimulationGroup 及其任务子类）调用的钩子

执行器是 mixin，经 actuators.compose 放在任务仿真组之前组合，钩子覆盖基类的默认实现；
执行器使用的仿真组属性与方法（随机化工具、传感器下游刚体采样、目标延迟等）都在 SimulationGroup 中，
场景由任务提供（self.geometry）。
"""

import torch
from mujoco import MjModel

# 特权 actor 的执行器特征宽度（策略输入契约）；实现 plant_features 的执行器须给出该宽度
PLANT_FEATURES = 38


class Actuator:
    # 阻抗内环零阶保持相位是否逐回合随机（整臂执行器按组固定相位，以便 CUDA Graph 静态调度）
    per_env_zoh_phase = True
    k: torch.Tensor

    def init_actuator(self) -> None:
        raise NotImplementedError

    def build_actuator_model(self) -> MjModel:
        """含名为 tool 的工具刚体（插头碰撞体挂在其上，原点在名义尖端上方 0.05·scale）的场景模型"""
        raise NotImplementedError

    def actuator_fields(self) -> tuple[str, ...]:
        """需要逐环境改写的模型字段"""
        return ()

    def sample_actuator(self, ids: torch.Tensor) -> None:
        """采样执行器参数、传感器下游刚体与孔壁摩擦，并写入模型字段"""
        raise NotImplementedError

    def set_tool_pose(self, ids: torch.Tensor, body_pos: torch.Tensor, q: torch.Tensor) -> None:
        """把工具刚体原点置于 body_pos、姿态 q（写 qpos；qvel 已清零）"""
        raise NotImplementedError

    def reset_actuator_state(self, ids: torch.Tensor, nominal_tip: torch.Tensor, q: torch.Tensor) -> None:
        raise NotImplementedError

    def restore_actuator_model(self) -> None:
        """重建仿真后把逐环境模型字段恢复到当前回合的取值"""
        raise NotImplementedError

    def state(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """工具刚体原点位置、姿态（规范四元数）、原点线速度与角速度（世界系）"""
        raise NotImplementedError

    def tool_dynamics(self) -> tuple[torch.Tensor, ...]:
        """传感所需：姿态、原点加速度（世界）、角加速度与角速度（工具系）、约束力（世界）与绕原点约束力矩（世界）"""
        raise NotImplementedError

    def physics_control(self) -> None:
        raise NotImplementedError

    def critic_head(self) -> tuple[torch.Tensor, ...]:
        """critic 中紧随真实速度的执行器特权量"""
        return ()

    def critic_tail(self) -> tuple[torch.Tensor, ...]:
        """critic 末尾（延迟与用时之前）的执行器特权量"""
        return ()

    def plant_features(self) -> torch.Tensor:
        raise NotImplementedError(f"privileged actor features are not defined for {type(self).__name__}")
