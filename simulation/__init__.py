"""任务无关的并行仿真组（insertion、follow 共用）

- group：SimulationGroup，建仿真、重置与 CUDA Graph、物理子步、腕部力传感、动作→目标、随机化工具；
  任务继承它实现场景、回合采样、观测与结算，执行器（actuators/）以 mixin 组合在任务类之前
- disturbances：振动与阶跃力旋量偏置；cuda_graph：CUDA 流复用与图捕获
"""

CONTACT_THRESHOLD_N = 0.05
# 终止原因编号：1 成功、2 过载、3 越界、4 超时由任务给出，仿真失败为通用编号
SIMULATION_FAILURE = 5
