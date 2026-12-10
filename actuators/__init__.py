"""可替换的执行器（insertion、follow 共用）：决定工具如何被策略目标驱动，观测/动作/奖励接口与执行器无关

- six_spring：六弹簧浮体（单一自由刚体 + 6 维阻抗弹簧，参数随机化覆盖真机）
- piper_x：PiPER-X 六轴整臂 + 真机 200 Hz 笛卡尔 MIT 控制器移植

执行器是 mixin（接口见 base.Actuator），用 compose(name, 任务仿真组类) 得到具体仿真组类。
"""

from functools import cache

ACTUATORS = ("six_spring", "piper_x")


def actuator_class(name: str) -> type:
    if name == "six_spring":
        from .six_spring import SixSpring
        return SixSpring
    if name == "piper_x":
        from .piper_x import PiperX
        return PiperX
    raise ValueError(f"unknown actuator {name!r}; expected one of {ACTUATORS}")


def actuator_view(name: str) -> type:
    """实时可视化中的执行器部分（各执行器目录下 view.py 的 ActuatorView）：覆盖面板、回合摘要与场景叠加"""
    if name == "six_spring":
        from .six_spring.view import ActuatorView
        return ActuatorView
    if name == "piper_x":
        from .piper_x.view import ActuatorView
        return ActuatorView
    raise ValueError(f"unknown actuator {name!r}; expected one of {ACTUATORS}")


@cache
def compose(name: str, host: type) -> type:
    actuator = actuator_class(name)
    return type(f"{actuator.__name__}{host.__name__}", (actuator, host), {})
