import mujoco
import numpy as np

from torque_manip.compliance import (PANDA_XML, Admittance, ForceSensor, HybridForce, Impedance,
                                     ImpedanceQP, contact_scene, damping_matrix,
                                     measure_stiffness, reset_home)

TIP = 0.03  # probe tip below the TCP in contact_scene


def _panda():
    m = mujoco.MjModel.from_xml_path(PANDA_XML)
    d = mujoco.MjData(m)
    reset_home(m, d)
    return m, d


def _press(m, d, info, ctrl, depth, seconds=3.0):
    """Ramp the TCP target `depth` below the plate top in 1 s, hold; return the sensor."""
    site = m.site("tcp").id
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    start = d.site_xpos[site].copy()
    goal = start.copy()
    goal[2] = info["top"] + TIP - depth
    n = int(seconds / m.opt.timestep)
    for i in range(n):
        target = start + min(1.0, (i + 1) / 500) * (goal - start)
        d.ctrl[:7] = ctrl(target, quat)
        mujoco.mj_step(m, d)


def test_damping_matrix():
    """Each mode of Lam xdd + D xd + K x = 0 gets damping ratio zeta."""
    k, mass = 400.0, 3.0
    D = damping_matrix(mass * np.eye(3), k * np.eye(3), zeta=0.7)
    assert np.allclose(D, 2 * 0.7 * np.sqrt(mass * k) * np.eye(3))

    rng = np.random.default_rng(0)
    A = rng.normal(size=(6, 6))
    Lam = A @ A.T + 6 * np.eye(6)
    K = np.diag(rng.uniform(50, 500, 6))
    D = damping_matrix(Lam, K, zeta=1.0)
    # Mass-normalized coordinates: L^-1 K L^-1 = Q S Q^T must turn L^-1 D L^-1 into 2 sqrt(S)
    w, V = np.linalg.eigh(Lam)
    L_inv = V @ np.diag(w ** -0.5) @ V.T
    s, Q = np.linalg.eigh(L_inv @ K @ L_inv)
    assert np.allclose(Q.T @ L_inv @ D @ L_inv @ Q, np.diag(2 * np.sqrt(s)), atol=1e-8)


def test_impedance_stiffness_is_K():
    """Pushing the TCP with known wrenches: the measured 6x6 stiffness is the commanded K."""
    m, d = _panda()
    q0 = d.qpos[:7].copy()
    K = measure_stiffness(m, d, lambda m, d: Impedance(m, d, k_pos=400, k_rot=150), q0)
    K_set = np.diag([400.0] * 3 + [150.0] * 3)
    assert np.allclose(np.diag(K) / np.diag(K_set), 1.0, atol=0.01)
    assert np.abs(K - np.diag(np.diag(K))).max() < 0.01 * 400


def test_impedance_qp_strict_matches_impedance():
    """Through the QP in strict mode (no limits, no Jd qd), the torques equal Impedance's."""
    m, d = _panda()
    imp = Impedance(m, d, k_pos=500, k_rot=50, kp_null=0.0)
    qp = ImpedanceQP(m, d, k_pos=500, k_rot=50, w_post=None, limits=False, use_jdot=False,
                     kp_null=0.0)
    site = m.site("tcp").id
    rng = np.random.default_rng(1)
    for _ in range(20):
        reset_home(m, d)
        d.qpos[:7] += rng.uniform(-0.3, 0.3, 7)
        d.qvel[:7] = rng.uniform(-0.3, 0.3, 7)
        mujoco.mj_forward(m, d)
        target = d.site_xpos[site] + rng.uniform(-0.05, 0.05, 3)
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, d.site_xmat[site])
        assert np.abs(qp(target, quat) - imp(target, quat)).max() < 1e-5


def test_force_sensor_sign():
    """F_ext from the sensor matches the contact force; in free air it reads the probe weight."""
    m, info = contact_scene(k_env=None)
    d = mujoco.MjData(m)
    reset_home(m, d)
    sensor = ForceSensor(m, d)
    imp = Impedance(m, d, k_pos=1000)
    site = m.site("tcp").id
    hold, quat = d.site_xpos[site].copy(), np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    for _ in range(200):  # hold still first: with ctrl = 0 the arm free-falls and reads ~0
        d.ctrl[:7] = imp(hold, quat)
        mujoco.mj_step(m, d)
    assert abs(sensor.true_force()[2] + 0.01 * 9.81) < 1e-3
    _press(m, d, info, imp, depth=0.01)
    assert d.ncon == 1
    f = np.zeros(6)
    mujoco.mj_contactForce(m, d, 0, f)  # contact frame: normal first, points from geom1 to geom2
    normal = abs(f[0])
    assert abs(sensor.true_force()[2] - (normal - 0.01 * 9.81)) < 1e-3
    assert 9.5 < sensor.true_force()[2] < 10.5  # 1000 N/m x 1 cm


def test_force_sensor_delay_and_filter():
    m, info = contact_scene(k_env=None)
    d = mujoco.MjData(m)
    reset_home(m, d)
    delayed = ForceSensor(m, d, delay_steps=3)
    first = delayed.read()
    for _ in range(3):
        assert np.allclose(delayed.read(), first)  # buffer still returns the first sample
    lp = ForceSensor(m, d, cutoff_hz=10.0)
    lp.read()
    lp.f_filt = np.zeros(3)  # pretend the filter was at 0: one step moves it by alpha only
    out = lp.read()
    dt = m.opt.timestep
    alpha = dt / (dt + 1 / (2 * np.pi * 10.0))
    assert np.allclose(out, alpha * lp.true_force())


def test_admittance_presses_stably():
    """Virtual mass above the robot's apparent mass: stable press on a rigid plate."""
    m, info = contact_scene(k_env=None)
    d = mujoco.MjData(m)
    reset_home(m, d)
    sensor = ForceSensor(m, d)
    adm = Admittance(m, d, sensor, k=300, m_d=10.0, kp_inner=3000)
    forces = []
    site = m.site("tcp").id
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    start = d.site_xpos[site].copy()
    goal = start.copy()
    goal[2] = info["top"] + TIP - 0.01
    for i in range(2000):
        d.ctrl[:7] = adm(start + min(1.0, (i + 1) / 500) * (goal - start), quat)
        mujoco.mj_step(m, d)
        forces.append(sensor.true_force()[2])
    last = np.array(forces[-500:])
    assert last.min() > 0 and last.std() < 0.05 * last.mean()
    assert 2.5 < last.mean() < 3.1  # 300 N/m x 1 cm, minus inner-loop tracking error


def test_hybrid_holds_force_despite_height_error():
    """Surface 2 mm lower than believed: hybrid still settles at f_des (impedance gives ~8 N)."""
    m, info = contact_scene(k_env=None, plate_gap=0.022)
    d = mujoco.MjData(m)
    reset_home(m, d)
    sensor = ForceSensor(m, d, cutoff_hz=30.0)
    imp = Impedance(m, d, k_pos=1000)
    hyb = HybridForce(m, d, sensor, f_des=10.0, k_pos=1000)
    site = m.site("tcp").id
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    start = d.site_xpos[site].copy()
    goal = start.copy()
    goal[2] = info["top"] + 0.002 + TIP - 0.01  # we believe the top is 2 mm higher
    for i in range(2500):
        target = start + min(1.0, (i + 1) / 500) * (goal - start)
        ctrl = imp if i < 700 else hyb
        d.ctrl[:7] = ctrl(target, quat)
        mujoco.mj_step(m, d)
    assert abs(sensor.true_force()[2] - 10.0) < 0.1
