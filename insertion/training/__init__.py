"""训练流程：运行目录布局校验、持续运行器、检查点恢复、守护进程与多卡分布式训练

- layout：运行配置整理与环境数/小批次整除校验
- checkpoint：原子写入、周期归档与损坏检查点恢复
- runner：分组日志、带终止统计的环境与持续运行器
- resume：从检查点恢复模型、优化器、课程与随机数
- worker：训练子进程入口（python -m insertion.training.worker）
- supervisor：守护进程、健康检查与在线调整环境布局
- distributed：多 GPU 并行采样与同步 PPO
"""

from .checkpoint import archive_checkpoint, atomic_json, load_recovery_checkpoint
from .layout import prepare_runner_config, validate_ppo_batch_layout, validate_training_layout
from .resume import restore_environment_progress, resume_training
from .runner import (ContinuousRunner, GroupedLogger, LiveInsertionEnv, TrainingStopped,
                     configure_runner_logging, make_runner)
from .supervisor import (adapt_training_layout, health_state, registered_worker_pid, resize_training,
                         stop_worker, supervise)

__all__ = [
    "ContinuousRunner", "GroupedLogger", "LiveInsertionEnv", "TrainingStopped", "adapt_training_layout",
    "archive_checkpoint", "atomic_json", "configure_runner_logging", "health_state",
    "load_recovery_checkpoint", "make_runner", "prepare_runner_config", "registered_worker_pid",
    "resize_training", "restore_environment_progress", "resume_training", "stop_worker", "supervise",
    "validate_ppo_batch_layout", "validate_training_layout",
]
