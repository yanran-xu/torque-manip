import mujoco
import numpy as np
from torque_manip.osc import OSC

def test_reaches_targets():
    m = mujoco.MjModel.from_xml_path("assets/franka_emika_panda/tabletop.xml")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    osc = OSC(m, d)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[osc.site])
    start = d.site_xpos[osc.site].copy()
    for target in [start + [0, 0.15, -0.1], start + [0.1, -0.1, -0.2], start]:
        for _ in range(1500):          # 3 s of sim time
            d.ctrl[:7] = osc(target, quat)
            d.ctrl[7] = 255
            mujoco.mj_step(m, d)
        assert np.linalg.norm(target - d.site_xpos[osc.site]) < 1e-3   # under 1 mm

def _max_tcp_drift(project_null):
    """Hold the TCP still while the posture target asks joint 1 to rotate 0.5 rad."""
    m = mujoco.MjModel.from_xml_path("assets/franka_emika_panda/tabletop.xml")
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    osc = OSC(m, d, project_null=project_null)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[osc.site])
    start = d.site_xpos[osc.site].copy()
    q_start = d.qpos[osc.arm_qpos[0]]
    osc.q_home[0] += 0.5
    drift = 0.0
    for _ in range(1500):
        d.ctrl[:7] = osc(start, quat)
        d.ctrl[7] = 255
        mujoco.mj_step(m, d)
        drift = max(drift, np.linalg.norm(start - d.site_xpos[osc.site]))
    return drift, d.qpos[osc.arm_qpos[0]] - q_start


def test_posture_torque_does_not_move_tcp():
    drift, joint1_moved = _max_tcp_drift(project_null=True)
    assert joint1_moved > 0.2  # the elbow did swing, so the posture torque was active
    assert drift < 1e-4  # under 0.1 mm


def test_unprojected_posture_torque_moves_tcp():
    drift, _ = _max_tcp_drift(project_null=False)
    assert drift > 1e-3  # over 1 mm: this is what the projection prevents
