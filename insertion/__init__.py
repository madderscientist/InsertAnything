"""六自由度多几何力控插入核心包；按可替换模块组织，各功能从子模块显式导入

可组合核心轴
- 执行器（仓库根 actuators/）：Actuator 协议 + compose()，在 six_spring 与 piper_x 间局部替换
- 插头与孔几何（shapes/ + geometry）：ShapeDefinition 注册表，任意增删几何而不改仿真与训练主线
- 策略与记忆（model + spatial_memory/）：SkipRNNModel / minGRU / gSDE 与可插拔空间记忆网格
- 算法与课程（ppo/ + curriculum）：SmoothPPO 钩子可扩展子类（如 rough_surface/）、ADR 自动域随机化

环境与训练管线
- config / contract：强校验配置（兼容旧检查点）与机器可读部署契约
- env/：在 simulation.group 基础上组合形状随机化、粗糙面与困难状态回放的向量环境
- training/：检查点原子保存、断点恢复、守护进程与多卡分布式 PPO
- policy / evaluation：冻结策略加载与无存活偏差成功率评估
"""
