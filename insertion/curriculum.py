"""按完整回合成功率驱动的孔间隙、初始难度与传感器噪声课程"""

from collections import deque
import math


def adaptive_environment_counts(counts: tuple[int, ...], failures: list[float],
                                unit: int = 1) -> tuple[int, ...]:
    if (not counts or len(counts) != len(failures) or type(unit) is not int or unit < 1
            or any(type(n) is not int or n < unit or n % unit for n in counts)
            or any(not math.isfinite(f) or not 0 <= f <= 1 for f in failures)):
        raise ValueError("invalid adaptive sampling counts, failure rates or device unit")
    total = sum(counts) // unit
    baseline = total / len(counts)
    failure_sum = sum(failures)
    targets = [0.3 * baseline + 0.7 * total * (
        f / failure_sum if failure_sum else 1 / len(counts)) for f in failures]
    result = [max(1, math.floor(0.3 * baseline))] * len(counts)
    for _ in range(total - sum(result)):
        index = max(range(len(counts)), key=lambda i: targets[i]-result[i])
        result[index] += 1
    return tuple(n*unit for n in result)


ADR_BOUNDARY_FRACTION = 0.5


class ADRCurriculum:
    """两维自动域随机化：每形状噪声 d=0 与间隙 d=1 各自维护难度区间 [lo, hi] ⊆ [0, 1]。

    边界回合把一维钉在难侧上限 hi，另一维照常在 [lo, hi] 采样；每满 boundary_episodes 个边界回合判定一次：
    - 边界成功率 > expand_above：先扩张难侧上限 hi；hi 已满 1 时收紧易侧下限 lo；
    - 边界成功率 < shrink_below：先放松易侧下限 lo；lo 已退回 0 时再收缩难侧上限 hi；
    - 边界成功率在 [shrink_below, expand_above] 内未晋级时，若同周期整体成功率 > expand_above，
      则提前收紧易侧下限 lo（不超过 hi），把样本聚焦到前沿；整体 < shrink_below 时放松 lo。
    c(progress) 在最松与目标间隙之间对数插值；其余随机化难度取 min hi_noise。"""
    window_size = 1000
    expand_above = 0.8
    shrink_below = 0.5
    step = 0.05
    limit = 1.0
    # 每次调节边界前需累计的边界回合数
    boundary_episodes = 200

    def __init__(self, shapes: tuple[str, ...], loosest: float, tightest: float):
        if not (math.isfinite(loosest) and 0 < tightest <= loosest):
            raise ValueError("ADR clearance range must satisfy 0 < tightest <= loosest")
        self.loosest, self.tightest = float(loosest), float(tightest)
        self.phi = {shape: [0.0, 0.0] for shape in shapes}
        self.floor = {shape: [0.0, 0.0] for shape in shapes}
        self.boundary = {shape: [[0, 0], [0, 0]] for shape in shapes}
        self.overall = {shape: [[0, 0], [0, 0]] for shape in shapes}
        self.windows = {shape: deque(maxlen=self.window_size) for shape in shapes}

    @property
    def difficulty(self) -> float:
        return min(min(phi[0], 1.) for phi in self.phi.values())

    @property
    def scale(self) -> float:
        return self.difficulty

    def scale_for(self, shape: str) -> float:
        return min(self.phi[shape][0], 1.)

    def noise_floor_for(self, shape: str) -> float:
        return self.floor[shape][0]

    def clearance_at(self, progress: float) -> float:
        return self.loosest * (self.tightest/self.loosest) ** progress

    def clearance_for(self, shape: str) -> float:
        return self.clearance_at(min(self.phi[shape][1], 1.))

    def clearance_ceiling_for(self, shape: str) -> float:
        return self.clearance_at(self.floor[shape][1])

    def load_levels(self, state: dict) -> None:
        has_floor = "floor" in state
        for shape, phi in state["phi"].items():
            if shape not in self.phi:
                continue
            if has_floor:
                self.phi[shape] = [float(p) for p in phi]
                self.floor[shape] = [float(f) for f in state["floor"][shape]]
            else:
                # 兼容旧版单标量 φ ∈ [0, 2]：前段 [0, 1] 为难侧上限，后段 (1, 2] 为易侧下限
                self.phi[shape] = [min(float(p), 1.) for p in phi]
                self.floor[shape] = [max(round(float(p) - 1., 6), 0.) for p in phi]

    def clear_history(self) -> None:
        for shape, window in self.windows.items():
            window.clear()
            self.boundary[shape] = [[0, 0], [0, 0]]
            self.overall[shape] = [[0, 0], [0, 0]]

    def update(self, outcomes: dict[str, list[bool]],
               boundary: dict[str, tuple[list[bool], list[bool]]] | None = None) -> bool:
        boundary = boundary or {}
        if set(outcomes) != set(self.windows) or not set(boundary) <= set(self.windows):
            raise ValueError("curriculum outcomes must include every configured shape")
        changed = False
        for shape, per_dimension in boundary.items():
            shape_outcomes = outcomes[shape]
            out_ok, out_n = sum(shape_outcomes), len(shape_outcomes)
            for d, values in enumerate(per_dimension):
                stats = self.boundary[shape][d]
                overall = self.overall[shape][d]
                stats[0] += sum(values)
                stats[1] += len(values)
                overall[0] += out_ok
                overall[1] += out_n
                if stats[1] < self.boundary_episodes:
                    continue
                rate = stats[0] / stats[1]
                overall_rate = overall[0] / overall[1] if overall[1] else None
                hi, lo = self.phi[shape][d], self.floor[shape][d]
                new_hi, new_lo = hi, lo
                if rate > self.expand_above:
                    if hi < self.limit:
                        new_hi = min(self.limit, round(hi + self.step, 6))
                    else:
                        new_lo = min(self.limit, round(lo + self.step, 6))
                elif rate < self.shrink_below:
                    if lo > 0.0:
                        new_lo = max(0.0, round(lo - self.step, 6))
                    else:
                        new_hi = max(0.0, round(hi - self.step, 6))
                elif overall_rate is not None:
                    if overall_rate > self.expand_above and lo < hi:
                        new_lo = min(hi, round(lo + self.step, 6))
                    elif overall_rate < self.shrink_below and lo > 0.0:
                        new_lo = max(0.0, round(lo - self.step, 6))
                self.phi[shape][d], self.floor[shape][d] = new_hi, new_lo
                self.boundary[shape][d] = [0, 0]
                self.overall[shape][d] = [0, 0]
                changed |= new_hi != hi or new_lo != lo
        for shape, values in outcomes.items():
            self.windows[shape].extend(values)
        return changed

    def state_dict(self) -> dict:
        return {"phi": {shape: list(phi) for shape, phi in self.phi.items()},
                "floor": {shape: list(floor) for shape, floor in self.floor.items()},
                "boundary": {shape: [list(s) for s in stats] for shape, stats in self.boundary.items()},
                "overall": {shape: [list(s) for s in stats] for shape, stats in self.overall.items()},
                "windows": {shape: list(window) for shape, window in self.windows.items()}}

    def load_state_dict(self, state: dict) -> None:
        has_floor = "floor" in state
        active = set(self.phi)
        if (not active <= set(state.get("phi", ()))
                or (has_floor and not active <= set(state["floor"]))
                or any(len(state["phi"][s]) != 2
                       or not all(0 <= p <= (self.limit if has_floor else 2.0) for p in state["phi"][s])
                       for s in self.phi)
                or (has_floor and any(len(state["floor"][s]) != 2
                                      or not all(0 <= state["floor"][s][d] <= state["phi"][s][d] for d in range(2))
                                      for s in self.phi))
                or not active <= set(state.get("boundary", ()))
                or ("overall" in state and not active <= set(state["overall"]))
                or not active <= set(state.get("windows", ()))):
            raise ValueError("invalid ADR curriculum checkpoint")
        for s in self.phi:
            values = state["windows"][s]
            if len(values) > self.window_size or any(type(value) is not bool for value in values):
                raise ValueError("invalid curriculum outcome window")
        self.load_levels(state)
        self.boundary = {shape: [[int(s), int(n)] for s, n in state["boundary"][shape]] for shape in self.phi}
        self.overall = ({shape: [[int(s), int(n)] for s, n in state["overall"][shape]] for shape in self.phi}
                        if "overall" in state else {shape: [[0, 0], [0, 0]] for shape in self.phi})
        for shape in self.phi:
            self.windows[shape].clear()
            self.windows[shape].extend(state["windows"][shape])
