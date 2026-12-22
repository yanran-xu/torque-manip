"""Compliant control: task-space impedance, admittance, and hybrid force/position control.

All three make the TCP respond to an external force F_ext (force from the environment on the
robot, world frame) like a mass-spring-damper. They differ in how:

  Impedance   tau = J^T (K e - D xd) + N tau_null + h. No force sensor. The TCP keeps its own
              inertia Lambda, and its stiffness against F_ext is exactly K. (The OSC uses
              J^T Lambda (Kp e - Kd xd), whose stiffness is Lambda Kp: configuration dependent
              and in general not symmetric.)
  Admittance  Measure F_ext, integrate M_d xdd_r + D_v xd_r + K (x_r - x_0) = F_ext into a
              reference x_r, and track x_r with a stiff inner loop. Needs a force sensor.
  Hybrid      Impedance in the motion directions; explicit force control (PI on the measured
              force) along the force direction.

e is the 6D pose error [target - current], as in osc.pose_error. Only the translational part of
the admittance is virtual; its orientation is held by the inner loop.
"""
import collections

import mujoco
import numpy as np

from torque_manip.osc import pose_error

PANDA_XML = "assets/franka_emika_panda/panda.xml"


# --------------------------------------------------------------------------- shared kinematics

class _Arm:
    """J, M, h, Lambda and the null-space projector for the 7 Panda arm joints at a site."""

    def __init__(self, model, data, site="tcp"):
        self.m, self.d = model, data
        self.site = model.site(site).id
        self.dofs = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.qpos = np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        self.q_home = model.key("home").qpos[self.qpos].copy()
        self._jacp = np.zeros((3, model.nv))
        self._jacr = np.zeros((3, model.nv))
        self._M = np.zeros((model.nv, model.nv))

    def dynamics(self):
        m, d, dofs = self.m, self.d, self.dofs
        mujoco.mj_jacSite(m, d, self._jacp, self._jacr, self.site)
        J = np.vstack([self._jacp, self._jacr])[:, dofs]
        mujoco.mj_fullM(m, d, self._M)
        M = self._M[np.ix_(dofs, dofs)]
        M_inv = np.linalg.inv(M)
        Lam = np.linalg.pinv(J @ M_inv @ J.T, rcond=1e-3)
        Lam = 0.5 * (Lam + Lam.T)
        return J, M_inv, Lam, self.d.qfrc_bias[dofs]

    def null_torque(self, J, M_inv, Lam, kp, kd):
        """Posture PD toward q_home, projected so it cannot accelerate the TCP."""
        q, qd = self.d.qpos[self.qpos], self.d.qvel[self.dofs]
        tau0 = kp * (self.q_home - q) - kd * qd
        J_bar = M_inv @ J.T @ Lam
        return (np.eye(7) - J.T @ J_bar.T) @ tau0

    def tcp_vel(self, J):
        return J @ self.d.qvel[self.dofs]


def damping_matrix(Lam, K, zeta=1.0):
    """D for a damping ratio zeta in every mode of Lam xdd + D xd + K x = 0.

    Double diagonalization: with L = Lam^1/2, write K' = L^-1 K L^-1 = Q S Q^T; then
    D = L Q (2 zeta sqrt(S)) Q^T L. For Lam = m I and K = k I this is the familiar 2 zeta sqrt(mk).
    """
    w, V = np.linalg.eigh(Lam)
    w = np.maximum(w, 1e-9)
    L = V @ np.diag(np.sqrt(w)) @ V.T
    L_inv = V @ np.diag(1 / np.sqrt(w)) @ V.T
    Kn = L_inv @ K @ L_inv
    s, Q = np.linalg.eigh(0.5 * (Kn + Kn.T))
    return L @ Q @ np.diag(2 * zeta * np.sqrt(np.maximum(s, 0))) @ Q.T @ L


# --------------------------------------------------------------------------- impedance

class Impedance:
    """Task-space impedance with the natural inertia (M_d = Lambda): stiffness against F_ext is K."""

    def __init__(self, model, data, site="tcp", k_pos=500.0, k_rot=50.0, zeta=1.0,
                 kp_null=10.0):
        self.arm = _Arm(model, data, site)
        self.K = np.diag(np.r_[np.full(3, k_pos), np.full(3, k_rot)])
        self.zeta = zeta
        self.kp_null, self.kd_null = kp_null, 2 * np.sqrt(kp_null)

    @property
    def q_home(self):
        return self.arm.q_home

    def wrench(self, target_pos, target_quat, J, Lam, target_vel=None):
        """Commanded TCP wrench K e - D (xd - xd_target), D from damping_matrix."""
        d = self.arm.d
        e = pose_error(d, self.arm.site, target_pos, target_quat)
        xd = self.arm.tcp_vel(J)
        if target_vel is not None:
            xd = xd - target_vel
        return self.K @ e - damping_matrix(Lam, self.K, self.zeta) @ xd

    def __call__(self, target_pos, target_quat, target_vel=None, extra_wrench=None):
        J, M_inv, Lam, h = self.arm.dynamics()
        F = self.wrench(target_pos, target_quat, J, Lam, target_vel)
        if extra_wrench is not None:
            F = F + extra_wrench
        return J.T @ F + self.arm.null_torque(J, M_inv, Lam, self.kp_null, self.kd_null) + h

    def qp_accel(self, target_pos, target_quat):
        """The same law as a task acceleration for QPWBC(xdd_des=...): xdd = Lambda^-1 F.

        In strict mode (task as equality) the QP then returns J^T F + h, i.e. this impedance.
        """
        J, M_inv, Lam, h = self.arm.dynamics()
        F = self.wrench(target_pos, target_quat, J, Lam)
        return J @ M_inv @ J.T @ F  # Lambda^-1 F


# --------------------------------------------------------------------------- force sensing

class ForceSensor:
    """Reads the wrist force sensor as F_ext in the world frame, with optional first-order
    low-pass (cutoff_hz), delay and noise. Order: noise, filter, delay."""

    def __init__(self, model, data, site="ft", delay_steps=0, noise_std=0.0, seed=0,
                 cutoff_hz=None):
        self.m, self.d = model, data
        dt = model.opt.timestep
        self.alpha = 1.0 if cutoff_hz is None else dt / (dt + 1 / (2 * np.pi * cutoff_hz))
        self.f_filt = None
        self.site = model.site(site).id
        self.adr = model.sensor_adr[model.sensor(f"{site}_force").id]
        self.buf = collections.deque(maxlen=delay_steps + 1)
        self.noise_std = noise_std
        self.rng = np.random.default_rng(seed)

    def true_force(self):
        """Force from the environment on the probe, world frame.

        MuJoCo's force sensor reports, in the site frame, the force the parent (hand) exerts on
        the child (probe) subtree, so F_ext = -R @ reading. Checked against mj_contactForce
        (tests/test_compliance.py): pressing on a plate gives +z here, and in free air the
        reading is the probe's weight, -0.098 N in z.
        """
        R = self.d.site_xmat[self.site].reshape(3, 3)
        return -R @ self.d.sensordata[self.adr:self.adr + 3]

    def read(self):
        f = self.true_force() + self.noise_std * self.rng.standard_normal(3)
        self.f_filt = f if self.f_filt is None else self.f_filt + self.alpha * (f - self.f_filt)
        self.buf.append(self.f_filt.copy())
        return self.buf[0]


# --------------------------------------------------------------------------- admittance

class Admittance:
    """Translational admittance: virtual M_d xdd_r + D_v xd_r + K (x_r - x_0) = F_ext, tracked
    by a stiff task-space inner loop (OSC-style, with x_r's velocity and acceleration as
    feedforward). Orientation is held by the inner loop.
    """

    def __init__(self, model, data, sensor, site="tcp", k=500.0, m_d=2.0, zeta=1.0,
                 kp_inner=3000.0, kp_rot=300.0, kp_null=10.0, dt=None):
        self.arm = _Arm(model, data, site)
        self.sensor = sensor
        self.k, self.m_d = k, m_d
        self.d_v = 2 * zeta * np.sqrt(m_d * k)
        self.kp_in, self.kd_in = kp_inner, 2 * np.sqrt(kp_inner)
        self.kp_rot, self.kd_rot = kp_rot, 2 * np.sqrt(kp_rot)
        self.kp_null, self.kd_null = kp_null, 2 * np.sqrt(kp_null)
        self.dt = model.opt.timestep if dt is None else dt
        self.x_r = self.v_r = None

    @property
    def q_home(self):
        return self.arm.q_home

    def __call__(self, target_pos, target_quat):
        arm, d = self.arm, self.arm.d
        if self.x_r is None:  # start the virtual system where the TCP is
            self.x_r = d.site_xpos[arm.site].copy()
            self.v_r = np.zeros(3)
        f = self.sensor.read()
        a_r = (f - self.d_v * self.v_r - self.k * (self.x_r - target_pos)) / self.m_d
        self.v_r = self.v_r + a_r * self.dt  # semi-implicit Euler
        self.x_r = self.x_r + self.v_r * self.dt

        J, M_inv, Lam, h = arm.dynamics()
        xd = arm.tcp_vel(J)
        e = pose_error(d, arm.site, self.x_r, target_quat)
        acc = np.r_[a_r + self.kp_in * e[:3] + self.kd_in * (self.v_r - xd[:3]),
                    self.kp_rot * e[3:] - self.kd_rot * xd[3:]]
        return J.T @ Lam @ acc + arm.null_torque(J, M_inv, Lam, self.kp_null, self.kd_null) + h


# --------------------------------------------------------------------------- hybrid force/position

class HybridForce:
    """Impedance in x, y and orientation; explicit force control along world z.

    Along z the commanded force is f_des + kp_f (f_des - f) + ki_f * integral, minus damping
    d_z * zd. f_des is the force the probe should push with (positive = pressing down).
    """

    def __init__(self, model, data, sensor, f_des=10.0, kp_f=0.5, ki_f=10.0, d_z=40.0,
                 **impedance_kw):
        self.imp = Impedance(model, data, **impedance_kw)
        self.sensor = sensor
        self.f_des, self.kp_f, self.ki_f, self.d_z = f_des, kp_f, ki_f, d_z
        self.integral = 0.0
        self.dt = model.opt.timestep

    @property
    def q_home(self):
        return self.imp.q_home

    def __call__(self, target_pos, target_quat, target_vel=None):
        arm = self.imp.arm
        J, M_inv, Lam, h = arm.dynamics()
        F = self.imp.wrench(target_pos, target_quat, J, Lam, target_vel)
        f_push = self.sensor.read()[2]  # F_ext_z: the surface pushes up (+z) when we press down
        err = self.f_des - f_push
        self.integral = np.clip(self.integral + err * self.dt, -2.0, 2.0)  # anti-windup
        F[2] = -(self.f_des + self.kp_f * err + self.ki_f * self.integral) \
            - self.d_z * arm.tcp_vel(J)[2]
        return J.T @ F + arm.null_torque(J, M_inv, Lam, self.imp.kp_null, self.imp.kd_null) + h


# --------------------------------------------------------------------------- scene

def contact_scene(k_env=1e4, zeta_env=0.3, plate_gap=0.02, plate_tilt_deg=0.0, friction=0.3,
                  plate_mass=2.0, probe_offset=0.02, probe_radius=0.01, probe_mass=0.01):
    """Panda with a sphere probe on the hand (below the TCP) and a plate under it.

    The environment stiffness is a real spring: the plate rides on a slide joint along its
    normal with stiffness k_env (N/m) and damping ratio zeta_env, gravity compensated, and the
    probe-plate contact itself is made stiff. k_env=None welds the plate to the world ("rigid").
    MuJoCo's own soft-contact stiffness is mass-normalized (solref is an acceleration-level
    spring), so it cannot be set in N/m directly; the effective series stiffness is measured by
    scripts/08 (calibrate()).
    Returns (model, info) with the plate's top height at rest.
    """
    spec = mujoco.MjSpec.from_file(PANDA_XML)
    hand = spec.body("hand")
    tcp_z = 0.1034
    probe = hand.add_body(name="probe", pos=[0, 0, tcp_z + probe_offset])
    probe.add_geom(name="probe", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[probe_radius, 0, 0],
                   mass=probe_mass, rgba=[0.9, 0.6, 0.1, 1], friction=[friction, 0.005, 0.0001],
                   solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    probe.add_site(name="ft", size=[0.005, 0, 0])
    spec.add_sensor(name="ft_force", type=mujoco.mjtSensor.mjSENS_FORCE,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft")
    spec.add_sensor(name="ft_torque", type=mujoco.mjtSensor.mjSENS_TORQUE,
                    objtype=mujoco.mjtObj.mjOBJ_SITE, objname="ft")
    # Fingers off the contact list: only the probe touches the plate
    for b in ("left_finger", "right_finger"):
        for g in spec.body(b).geoms:
            g.contype = g.conaffinity = 0

    # Home TCP is at (0.5545, 0, 0.5211), pointing down; the probe bottom is below it
    probe_bottom = 0.5211 - probe_offset - probe_radius
    top = probe_bottom - plate_gap
    tilt = np.deg2rad(plate_tilt_deg)
    plate = spec.worldbody.add_body(name="plate", pos=[0.5545, 0, top - 0.01],
                                    quat=[np.cos(tilt / 2), np.sin(tilt / 2), 0, 0],
                                    gravcomp=1.0)
    if k_env is not None:
        b_env = 2 * zeta_env * np.sqrt(k_env * plate_mass)
        plate.add_joint(name="plate_z", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1],
                        stiffness=k_env, damping=b_env)
    plate.add_geom(name="plate", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.2, 0.2, 0.01],
                   mass=plate_mass, rgba=[0.4, 0.5, 0.6, 1], friction=[friction, 0.005, 0.0001],
                   solref=[0.004, 1.0], solimp=[0.95, 0.99, 0.001, 0.5, 2])
    spec.worldbody.add_light(pos=[0, 0, 2], dir=[0, 0, -1])
    # The plate joint adds a qpos entry: extend the home keyframe with its rest value 0
    key = spec.key("home")
    key.qpos = list(key.qpos) + ([0.0] if k_env is not None else [])
    model = spec.compile()
    return model, {"top": top, "k_env": k_env}


def reset_home(model, data):
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    mujoco.mj_forward(model, data)


# --------------------------------------------------------------------------- stiffness measurement

def apply_tcp_wrench(model, data, site, wrench):
    """Put a world-frame wrench [f; torque] at the site into qfrc_applied (cleared first)."""
    data.qfrc_applied[:] = 0
    body = model.site_bodyid[site]
    mujoco.mj_applyFT(model, data, wrench[:3], wrench[3:], data.site_xpos[site], body,
                      data.qfrc_applied)


def measure_stiffness(model, data, make_ctrl, q0, force=10.0, torque=1.0, steps=1500):
    """6x6 stiffness the TCP shows against external wrenches, at joint configuration q0.

    For each axis i: reset to q0, hold the current TCP pose as the target, push with a constant
    wrench along axis i, let it settle, and record the displacement dx = x - x_target (6D,
    rotation as axis-angle). K_meas = W dX^-1, so that W = K_meas dX.
    make_ctrl(model, data) returns a controller called as ctrl(target_pos, target_quat).
    """
    site = model.site("tcp").id
    W = np.diag(np.r_[np.full(3, force), np.full(3, torque)])
    dX = np.zeros((6, 6))
    for i in range(6):
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        arm_qpos = [model.joint(f"joint{j}").qposadr[0] for j in range(1, 8)]
        data.qpos[arm_qpos] = q0
        mujoco.mj_forward(model, data)
        ctrl = make_ctrl(model, data)
        ctrl.q_home[:] = q0  # posture target = start, so the null-space torque starts at 0
        target = data.site_xpos[site].copy()
        quat = np.zeros(4)
        mujoco.mju_mat2Quat(quat, data.site_xmat[site])
        for _ in range(steps):
            apply_tcp_wrench(model, data, site, W[:, i])
            data.ctrl[:7] = ctrl(target, quat)
            data.ctrl[7] = 255
            mujoco.mj_step(model, data)
        dX[:, i] = -pose_error(data, site, target, quat)
    data.qfrc_applied[:] = 0
    return W @ np.linalg.inv(dX)


class ImpedanceQP:
    """The impedance law run through QPWBC (xdd_des = Lambda^-1 F), so torque limits still hold.

    Strict mode (w_post=None) reproduces Impedance exactly when no limit is active; the default
    weighted mode only approximates it (its cost is not Lambda-weighted).
    """

    def __init__(self, model, data, k_pos=500.0, k_rot=50.0, zeta=1.0, **wbc_kw):
        from torque_manip.wbc import QPWBC
        self.imp = Impedance(model, data, k_pos=k_pos, k_rot=k_rot, zeta=zeta)
        self.wbc = QPWBC(model, data, **wbc_kw)

    @property
    def q_home(self):
        return self.wbc.q_home

    def __call__(self, target_pos, target_quat):
        return self.wbc(target_pos, target_quat,
                        xdd_des=self.imp.qp_accel(target_pos, target_quat))
