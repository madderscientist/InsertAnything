"""Convert bundled piper_description_with_wrench.urdf into a clean standalone MuJoCo MJCF."""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Sequence
import xml.etree.ElementTree as ET

import numpy as np

from .dynamics import DEFAULT_TIP_OFFSET_M, PAXINI_SENSOR_OFFSET_M, canonical_quat, quat_to_mat


def _euler_xyz_to_quat_wxyz(rpy: Sequence[float]) -> np.ndarray:
    rx, ry, rz = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cx, sx = math.cos(rx * 0.5), math.sin(rx * 0.5)
    cy, sy = math.cos(ry * 0.5), math.sin(ry * 0.5)
    cz, sz = math.cos(rz * 0.5), math.sin(rz * 0.5)
    return canonical_quat([
        cx * cy * cz + sx * sy * sz,
        sx * cy * cz - cx * sy * sz,
        cx * sy * cz + sx * cy * sz,
        cx * cy * sz - sx * sy * cz,
    ])


def _parse_floats(text: str | None, default: Sequence[float]) -> tuple[float, ...]:
    if not text:
        return tuple(float(v) for v in default)
    return tuple(float(v) for v in text.split())


def _inertia_elements_to_full(attrib: dict[str, str], rpy: Sequence[float] = (0.0, 0.0, 0.0)) -> str:
    ixx, iyy, izz = float(attrib['ixx']), float(attrib['iyy']), float(attrib['izz'])
    ixy, ixz, iyz = float(attrib['ixy']), float(attrib['ixz']), float(attrib['iyz'])
    imat = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]], dtype=np.float64)
    if any(abs(float(v)) > 1e-12 for v in rpy):
        rot = quat_to_mat(_euler_xyz_to_quat_wxyz(rpy))
        imat = rot @ imat @ rot.T
    vals = [imat[0, 0], imat[1, 1], imat[2, 2], imat[0, 1], imat[0, 2], imat[1, 2]]
    return ' '.join(f'{v:.12g}' for v in vals)


@dataclass
class ArmModelConfig:
    """Configuration for the standalone PiPER-X + PX6D-75A MuJoCo arm model."""

    physics_dt: float = 0.001
    gravity_z: float = -9.81
    # Tip site offset expressed in gripper frame (+X left, +Y up, +Z forward from J6 flange center)
    tip_offset_m: tuple[float, float, float] = DEFAULT_TIP_OFFSET_M
    added_gripper_mass_kg: float = 0.0
    # Optional payload body attached rigidly at tip_site (set payload_mass_kg=0 if attaching custom object externally)
    payload_mass_kg: float = 0.0
    # Joint viscous damping [N*m*s/rad]
    joint_damping: tuple[float, ...] = (0.08, 0.08, 0.05, 0.02, 0.015, 0.01)
    # Kept 0 by default since external training repo handles friction/delay/sensor noise
    joint_frictionloss: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
    # Optional reflected motor rotor inertia [kg*m^2] for domain randomization
    joint_armature: tuple[float, ...] = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def build_piper_wrench_mjcf(
    cfg: ArmModelConfig = ArmModelConfig(),
    *,
    urdf_path: str | Path | None = None,
    meshdir: str | Path | None = None,
) -> str:
    """Build standalone MuJoCo XML for PiPER-X + PX6D-75A + gripper + tip site (no torque cap)."""
    export_root = Path(__file__).resolve().parent.parent
    urdf_file = Path(urdf_path) if urdf_path is not None else (export_root / 'urdf' / 'piper_description_with_wrench.urdf')
    mesh_dir_str = str(meshdir) if meshdir is not None else str((export_root / 'meshes').resolve())

    robot_xml = ET.parse(urdf_file).getroot()
    links = {el.attrib['name']: el for el in robot_xml.findall('link')}
    children_by_parent: dict[str, list[ET.Element]] = {}
    for j_el in robot_xml.findall('joint'):
        p_el = j_el.find('parent')
        assert p_el is not None
        children_by_parent.setdefault(p_el.attrib['link'], []).append(j_el)

    mj_root = ET.Element('mujoco', model='piper_x_with_wrench')
    ET.SubElement(
        mj_root, 'compiler', angle='radian', meshdir=mesh_dir_str,
        balanceinertia='true', boundmass='1e-6', boundinertia='1e-8',
    )
    ET.SubElement(
        mj_root, 'option', timestep=f'{cfg.physics_dt:.6g}',
        gravity=f'0 0 {cfg.gravity_z:.6g}', integrator='implicitfast',
        iterations='60', ls_iterations='20',
    )
    asset = ET.SubElement(mj_root, 'asset')
    seen_meshes: set[str] = set()

    def register_mesh(uri: str) -> str:
        fname = Path(uri.replace('package://piper_description/meshes/', '')).name
        mname = f'urdf_{Path(fname).stem}'
        if mname not in seen_meshes:
            seen_meshes.add(mname)
            ET.SubElement(asset, 'mesh', name=mname, file=fname)
        return mname

    def add_link(body_el: ET.Element, link_name: str, extra_mass: float = 0.0) -> None:
        l_el = links[link_name]
        iner = l_el.find('inertial')
        if iner is not None:
            i_orig = iner.find('origin')
            ixyz = _parse_floats(i_orig.attrib.get('xyz') if i_orig is not None else None, (0.0, 0.0, 0.0))
            irpy = _parse_floats(i_orig.attrib.get('rpy') if i_orig is not None else None, (0.0, 0.0, 0.0))
            mass_el = iner.find('mass')
            inertia_el = iner.find('inertia')
            assert mass_el is not None and inertia_el is not None
            base_m = float(mass_el.attrib['value'])
            total_m = base_m + float(extra_mass)
            scale = total_m / base_m if base_m > 0.0 else 1.0
            scaled_attr = {k: str(float(v) * scale) for k, v in inertia_el.attrib.items()}
            ET.SubElement(
                body_el, 'inertial',
                pos=' '.join(f'{v:.10g}' for v in ixyz),
                mass=f'{total_m:.10g}',
                fullinertia=_inertia_elements_to_full(scaled_attr, irpy),
            )
        vis = l_el.find('visual')
        if vis is not None:
            v_orig = vis.find('origin')
            vxyz = _parse_floats(v_orig.attrib.get('xyz') if v_orig is not None else None, (0.0, 0.0, 0.0))
            vrpy = _parse_floats(v_orig.attrib.get('rpy') if v_orig is not None else None, (0.0, 0.0, 0.0))
            vquat = _euler_xyz_to_quat_wxyz(vrpy)
            mesh_el = vis.find('geometry/mesh')
            color_el = vis.find('material/color')
            rgba = color_el.attrib.get('rgba', '0.8 0.82 0.93 1') if color_el is not None else '0.8 0.82 0.93 1'
            if mesh_el is not None:
                mname = register_mesh(mesh_el.attrib['filename'])
                ET.SubElement(
                    body_el, 'geom', name=f'vis_{link_name}', type='mesh', mesh=mname,
                    pos=' '.join(f'{v:.10g}' for v in vxyz),
                    quat=' '.join(f'{v:.10g}' for v in vquat),
                    rgba=rgba, contype='0', conaffinity='0', group='1',
                )

    world = ET.SubElement(mj_root, 'worldbody')
    base_body = ET.SubElement(world, 'body', name='base_link', pos='0 0 0')
    add_link(base_body, 'base_link')

    ox, oy, oz = (float(cfg.tip_offset_m[0]), float(cfg.tip_offset_m[1]), float(cfg.tip_offset_m[2]))

    def build_subtree(parent_body: ET.Element, parent_link: str) -> None:
        for j_el in children_by_parent.get(parent_link, []):
            j_name = j_el.attrib['name']
            j_type = j_el.attrib['type']
            child_el = j_el.find('child')
            assert child_el is not None
            child_link = child_el.attrib['link']
            orig = j_el.find('origin')
            xyz = _parse_floats(orig.attrib.get('xyz') if orig is not None else None, (0.0, 0.0, 0.0))
            rpy = _parse_floats(orig.attrib.get('rpy') if orig is not None else None, (0.0, 0.0, 0.0))
            quat = _euler_xyz_to_quat_wxyz(rpy)

            child_body = ET.SubElement(
                parent_body, 'body', name=child_link,
                pos=' '.join(f'{v:.10g}' for v in xyz),
                quat=' '.join(f'{v:.10g}' for v in quat),
            )
            extra_m = cfg.added_gripper_mass_kg if child_link == 'gripper_base' else 0.0
            add_link(child_body, child_link, extra_mass=extra_m)

            if j_type in ('revolute', 'prismatic'):
                axis_el = j_el.find('axis')
                lim_el = j_el.find('limit')
                axis = _parse_floats(axis_el.attrib.get('xyz') if axis_el is not None else None, (0.0, 0.0, 1.0))
                lo = float(lim_el.attrib['lower']) if lim_el is not None else -3.14
                hi = float(lim_el.attrib['upper']) if lim_el is not None else 3.14
                j_attrs: dict[str, str] = {
                    'name': j_name,
                    'type': 'hinge' if j_type == 'revolute' else 'slide',
                    'axis': ' '.join(f'{v:.8g}' for v in axis),
                    'limited': 'true',
                    'range': f'{lo:.8g} {hi:.8g}',
                }
                if j_name.startswith('joint') and j_name[5:].isdigit():
                    j_idx = int(j_name[5:]) - 1
                    if 0 <= j_idx < 6:
                        j_attrs['damping'] = f'{cfg.joint_damping[j_idx]:.6g}'
                        j_attrs['frictionloss'] = f'{cfg.joint_frictionloss[j_idx]:.6g}'
                        if cfg.joint_armature[j_idx] > 0.0:
                            j_attrs['armature'] = f'{cfg.joint_armature[j_idx]:.6g}'
                    else:
                        j_attrs['damping'] = '20.0'
                ET.SubElement(child_body, 'joint', attrib=j_attrs)

            if child_link == 'wrench_sensor':
                ET.SubElement(
                    child_body, 'site', name='paxini_ft_site',
                    pos=f'0 0 {PAXINI_SENSOR_OFFSET_M[2] - 0.0075:.8g}',
                    size='0.004', rgba='0.1 0.85 0.95 0.9',
                )

            if child_link == 'gripper_base':
                # Tool frame T at tip_offset_m: X_T=+X_gripper, Y_T=-Y_gripper, Z_T=-Z_gripper
                tip_pos_gb = (-oy, ox, oz - 0.0403)
                s2 = math.sqrt(0.5)
                tip_body = ET.SubElement(
                    child_body, 'body', name='tool_tip_mount',
                    pos=' '.join(f'{v:.10g}' for v in tip_pos_gb),
                    quat=f'0 {s2:.10g} {s2:.10g} 0',
                )
                if cfg.payload_mass_kg > 0.0:
                    ET.SubElement(
                        tip_body, 'inertial', pos='0 0 0',
                        mass=f'{cfg.payload_mass_kg:.8g}', diaginertia='1e-5 1e-5 3e-6',
                    )
                ET.SubElement(
                    tip_body, 'site', name='plug_tip_site', pos='0 0 0',
                    size='0.0025', rgba='1.0 0.25 0.25 1.0',
                )

            build_subtree(child_body, child_link)

    build_subtree(base_body, 'base_link')

    actuator = ET.SubElement(mj_root, 'actuator')
    for idx in range(1, 7):
        ET.SubElement(actuator, 'motor', name=f'torq_j{idx}', joint=f'joint{idx}', ctrllimited='false')
    ET.SubElement(actuator, 'position', name='pos_j7', joint='joint7', kp='400', dampratio='1', ctrlrange='0 0.035', ctrllimited='true')
    ET.SubElement(actuator, 'position', name='pos_j8', joint='joint8', kp='400', dampratio='1', ctrlrange='-0.035 0', ctrllimited='true')

    sensor = ET.SubElement(mj_root, 'sensor')
    ET.SubElement(sensor, 'force', name='paxini_force', site='paxini_ft_site')
    ET.SubElement(sensor, 'torque', name='paxini_torque', site='paxini_ft_site')

    return ET.tostring(mj_root, encoding='unicode')
