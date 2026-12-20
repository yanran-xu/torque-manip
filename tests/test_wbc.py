import mujoco
import numpy as np
import pytest

from torque_manip.osc import OSC
from torque_manip.wbc import QPWBC

SCENE = "assets/franka_emika_panda/tabletop.xml"


def _load():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    return m, d


def test_matches_osc():
    """With only the task equality, the QP is the OSC problem, so the torques must agree."""
    m, d = _load()
    # Same problem on both sides: no posture torque, no Jd qd term
    osc = OSC(m, d, kp_null=0.0)
    # Strict mode (task as an equality), like OSC. use_jdot=False and limits=False: OSC has neither
    wbc = QPWBC(m, d, use_jdot=False, kp_null=0.0, w_post=None, limits=False)
    rng = np.random.default_rng(0)  # fixed seed: same states every run

    for _ in range(50):
        # Random state near home: joint angles +-0.4 rad, velocities +-0.5 rad/s
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        d.qpos[wbc.arm_qpos] += rng.uniform(-0.4, 0.4, 7)
        d.qvel[wbc.arm_dofs] = rng.uniform(-0.5, 0.5, 7)
        mujoco.mj_forward(m, d)  # recompute J, M, site pose for the new state

        # Target within 10 cm of the current TCP, current orientation
        target = d.site_xpos[wbc.site] + rng.uniform(-0.1, 0.1, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])

        diff = np.abs(wbc(target, quat) - osc(target, quat)).max()
        assert diff < 1e-6  # Nm


def test_reaches_targets():
    """Same closed-loop test as OSC: three targets, each within 1 mm after 3 s."""
    m, d = _load()
    wbc = QPWBC(m, d)  # defaults: weighted (w = 1e-3), Jd qd, limits on
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])
    start = d.site_xpos[wbc.site].copy()

    for target in [start + [0, 0.15, -0.1], start + [0.1, -0.1, -0.2], start]:
        for _ in range(1500):  # 3 s of sim time
            d.ctrl[:7] = wbc(target, quat)
            d.ctrl[7] = 255  # keep the gripper open
            mujoco.mj_step(m, d)
        assert np.linalg.norm(target - d.site_xpos[wbc.site]) < 1e-3  # under 1 mm


def _max_tcp_drift(w_post):
    """Hold the TCP still while the posture target asks joint 1 to rotate 0.5 rad."""
    m, d = _load()
    wbc = QPWBC(m, d, kp_null=10.0, w_post=w_post)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])
    start = d.site_xpos[wbc.site].copy()
    q_start = d.qpos[wbc.arm_qpos[0]]
    wbc.q_home[0] += 0.5
    drift = 0.0
    for _ in range(1500):  # 3 s
        d.ctrl[:7] = wbc(start, quat)
        d.ctrl[7] = 255
        mujoco.mj_step(m, d)
        drift = max(drift, np.linalg.norm(start - d.site_xpos[wbc.site]))
    return drift, d.qpos[wbc.arm_qpos[0]] - q_start


def test_strict_posture_does_not_move_tcp():
    """Task as a constraint: posture acts only in the null space, like projected OSC."""
    drift, joint1_moved = _max_tcp_drift(w_post=None)
    assert joint1_moved > 0.2  # the posture task did act
    assert drift < 1e-4  # under 0.1 mm (measured 0.021 mm)


def test_weighted_posture_pulls_tcp():
    """Task as a cost: a heavy posture weight pulls the TCP off target."""
    drift, _ = _max_tcp_drift(w_post=1.0)
    assert drift > 1e-3  # over 1 mm (measured ~10 mm)


def _jump(wbc, m, d, steps=1000):
    """Experiment 1: the target jumps 30 cm along y. Returns the commanded torques."""
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])
    target = d.site_xpos[wbc.site] + [0, 0.3, 0]
    taus = []
    for _ in range(steps):  # 2 s
        tau = wbc(target, quat)
        taus.append(tau)
        d.ctrl[:7] = tau
        d.ctrl[7] = 255
        mujoco.mj_step(m, d)
    return np.array(taus), np.linalg.norm(target - d.site_xpos[wbc.site])


def test_torque_within_limits():
    """A 30 cm jump asks for 3.5x the torque limit (that is what OSC sends); the QP never exceeds it."""
    m, d = _load()
    wbc = QPWBC(m, d)
    taus, err = _jump(wbc, m, d)
    assert np.all(np.abs(taus) <= wbc.tau_max + 1e-6)
    assert np.abs(taus).max(axis=0)[0] > 0.99 * wbc.tau_max[0]  # the limit was actually hit
    assert err < 1e-3  # and the target is still reached


def test_strict_with_limits_is_infeasible_on_big_jump():
    """Task as a hard equality + torque limits: no torque within the limits gives the task accel."""
    m, d = _load()
    wbc = QPWBC(m, d, w_post=None)
    with pytest.raises(RuntimeError, match="INFEASIBLE"):
        _jump(wbc, m, d, steps=1)


def test_joint_stops_at_limit():
    """Experiment 2: the posture task drives joint 1 into an artificial limit 0.1 rad away."""
    m, d = _load()
    wbc = QPWBC(m, d, kp_null=100.0)
    q1 = d.qpos[wbc.arm_qpos[0]]
    wbc.q_max[0] = q1 + 0.10  # the QP's limit
    m.jnt_range[0, 1] = q1 + 0.10  # MuJoCo's joint stop at the same place
    wbc.q_home[0] += 0.5  # posture target beyond the limit
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])
    start = d.site_xpos[wbc.site].copy()
    overshoot = 0.0
    for _ in range(1500):  # 3 s
        d.ctrl[:7] = wbc(start, quat)
        d.ctrl[7] = 255
        mujoco.mj_step(m, d)
        overshoot = max(overshoot, d.qpos[wbc.arm_qpos[0]] - wbc.q_max[0])
    assert d.qpos[wbc.arm_qpos[0]] > q1 + 0.09  # it did go up to the limit
    assert overshoot < 1e-3  # under 1 mrad (no limits: 4.5 mrad)


def test_joint_velocity_limit():
    """The posture task drives joint 1 at up to 0.72 rad/s; a 0.2 rad/s limit must cap it."""
    m, d = _load()
    wbc = QPWBC(m, d, kp_null=100.0)
    wbc.qd_max[0] = 0.2
    wbc.q_home[0] += 0.5
    q1 = d.qpos[wbc.arm_qpos[0]]
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])
    start = d.site_xpos[wbc.site].copy()
    peak = 0.0
    for _ in range(1500):  # 3 s
        d.ctrl[:7] = wbc(start, quat)
        d.ctrl[7] = 255
        mujoco.mj_step(m, d)
        peak = max(peak, abs(d.qvel[wbc.arm_dofs[0]]))
    assert d.qpos[wbc.arm_qpos[0]] - q1 > 0.2  # it still got there (0.25 rad)
    assert peak <= 0.2  # measured 0.14 rad/s (no limits: 0.72)
