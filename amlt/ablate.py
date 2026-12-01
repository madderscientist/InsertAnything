"""单项域消融：在 main 早期域的运行配置上把指定项换回 real2sim 域取值（load8s_ovpen10_baseline_scratch_20261130）
用法: python amlt/ablate.py <config.json> <项[+项...]>
"""
import json
import re
import sys

REAL2SIM = {
    "stiffness": {"train_stiffness": [120.0, 1200.0, 1.5, 10.0]},
    "mass": {"mass_min_kg": 0.08},
    "damping": {"damping_ratio_min": 0.5},
    # 表观质量模型：低通开启但全部回合走“无低通”分支，平移按表观质量的二阶响应
    "lowpass": {"target_lowpass": True, "target_lowpass_off_probability": 1.0},
    "stiction": {"stiction_force": 0.6, "stiction_moment": 0.06, "stiction_force_z": 3.0,
                 "stiction_moment_xy": 0.25, "stiction_reference_stiffness": 650.0},
    "stiction_translation": {"stiction_force": 0.6, "stiction_force_z": 3.0, "stiction_moment": 0.0,
                             "stiction_moment_xy": 0.0, "stiction_reference_stiffness": 650.0},
    "stiction_z": {"stiction_force": 0.0, "stiction_force_z": 3.0, "stiction_moment": 0.0,
                   "stiction_moment_xy": 0.0, "stiction_reference_stiffness": 650.0},
    "stiction_xy": {"stiction_force": 0.6, "stiction_force_z": 0.0, "stiction_moment": 0.0,
                    "stiction_moment_xy": 0.0, "stiction_reference_stiffness": 650.0},
    "stiction_rotation": {"stiction_force": 0.0, "stiction_force_z": 0.0, "stiction_moment": 0.06,
                          "stiction_moment_xy": 0.25},
    "wall_friction": {"wall_friction_force": 2.0},
    "pivot": {"rotation_pivot_max_m": 0.09},
    "vibration": {"vibration_force_min_n": 0.5, "vibration_force_max_n": 1.5},
    "step_bias": {"step_bias_rate_per_second": 0.05},
    "hard_reset": {"hard_state_reset_probability": 0.25},
    "sensor_tip": {"sensor_tip_min_m": 0.18},
    "down_mass": {"down_mass_min_kg": 0.4, "down_mass_max_kg": 0.9},
    "initial_height": {"initial_z_max": 0.055, "workspace_z_max_m": 0.07},
    "initial_tilt": {"initial_tilt": 0.13962634015954636},
    "moment_noise": {"moment_noise": 0.015},
    "grasp_error": {"grasp_position_error": 0.0015},
    "rotation_bias": {"rotation_bias": 0.026179938779914945},
    "plate_friction": {"plate_friction_min": 0.15, "plate_friction_max": 1.15},
    "rim": {"rim_probability": 0.5},
}
STICTION_PARTS = ["stiction_translation", "stiction_z", "stiction_xy", "stiction_rotation"]
FULL = [k for k in REAL2SIM if k not in STICTION_PARTS]
DYNAMICS = ["stiffness", "mass", "damping", "lowpass", "stiction", "wall_friction", "pivot"]
# 训练侧开关：actor 追加上一步动作观测；记忆回归接触步 log 刚度
ARMS = {
    "actobs": lambda c: (c["environment"].update(action_observation=True), c["contract"].update(actor_dimension=19)),
    "stiff": lambda c: c["runner"]["algorithm"].update(stiffness_coef=1.0),
}
COMPOSITE = {"none": [], "all": FULL, "dynamics": DYNAMICS, "rest": [k for k in FULL if k not in DYNAMICS],
             "allobs": FULL + ["actobs"], "allstiff": FULL + ["stiff"], "allboth": FULL + ["actobs", "stiff"]}

# 项以 + 连接，~项 表示从前面的组合中去掉，如 all+~stiction+~wall_friction；末尾 _rN 表示第 N 次重复，不影响配置
path, spec = sys.argv[1], re.sub(r"_r\d+$", "", sys.argv[2])
items: list[str] = []
for name in spec.split("+"):
    if name.startswith("~"):
        items = [i for i in items if i != name[1:]]
    else:
        items += COMPOSITE.get(name, [name])
cfg = json.load(open(path))
for item in items:
    if item in ARMS:
        print(f"arm: {item}")
        ARMS[item](cfg)
        continue
    for key, value in REAL2SIM[item].items():
        print(f"{key}: {cfg['environment'][key]} -> {value}")
        cfg["environment"][key] = value
        if key in cfg["contract"] and not isinstance(cfg["contract"][key], dict):
            cfg["contract"][key] = value
json.dump(cfg, open(path, "w"), indent=2)
