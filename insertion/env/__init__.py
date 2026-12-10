"""基于 mjlab 批量 MuJoCo 仿真的六自由度插孔动力学环境

- vector_env：rsl_rl 向量环境，组织多个几何组并推进课程，按 cfg.actuator 选择执行器
- plant：插入任务的并行仿真组（孔板场景、回合采样、观测与结算），继承任务无关的 simulation.group.SimulationGroup，
  执行器见仓库根目录 actuators/
- shape_variation / rough_surface / hard_states：插入仿真组按功能拆出的部分
- rewards：奖励与代价项；constants：共用常量
"""

from actuators.base import PLANT_FEATURES
from simulation.cuda_graph import blocking_stream, capture_graph, use_warp_stream_in_torch, warp_stream
from simulation.group import play_hysteresis_step, wrench_deadzone

from .constants import CLEARANCE_RESET_HEIGHT_M, CONTACT_THRESHOLD_N, CURRICULUM_TRUNCATION, SIMULATION_FAILURE
from .plant import PlantGroup
from .rewards import (action_costs, completion_cost_terms, load_costs, orientation_cost,
                      position_distance, stagnation_level)
from .vector_env import InsertionEnv

__all__ = [
    "CLEARANCE_RESET_HEIGHT_M", "CONTACT_THRESHOLD_N", "CURRICULUM_TRUNCATION",
    "PLANT_FEATURES", "SIMULATION_FAILURE", "InsertionEnv", "PlantGroup", "action_costs",
    "blocking_stream", "capture_graph", "completion_cost_terms", "load_costs",
    "orientation_cost", "play_hysteresis_step", "position_distance",
    "stagnation_level", "use_warp_stream_in_torch", "warp_stream", "wrench_deadzone",
]
