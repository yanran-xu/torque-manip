import mujoco
import numpy as np
import proxsuite

from torque_manip.osc import pose_error


class QPWBC:
    """Whole-body controller: one QP over x = [qdd; tau], with a = xdd_des - Jd qd.

    Strict (w_post=None): the task is a constraint, posture lives in its null space.
        min  1/2 ||qdd - qdd_post||_M^2
        s.t. M qdd - tau = -h,   J qdd = a
        Same torques as OSC with projected posture (tau_null = M qdd_post).
    Weighted (w_post=w): task and posture are both costs, so posture can pull the task.
        min  1/2 ||J qdd - a||^2 + w/2 ||qdd - qdd_post||^2
        s.t. M qdd - tau = -h
    Limits (limits=True), hard in both modes, as l <= C x <= u:
        tau_min <= tau <= tau_max,  and qdd keeps joint velocity and position in range over
        dt_lim, assuming qdd stays constant that long. This is a prediction, not a guarantee:
        the joint can still overshoot slightly (0.12 mrad in scripts/05_qp_vs_osc.py).
    Strict + limits has no solution when the task needs more torque than the limits allow
    (the 30 cm jump in the tests asks for 308 Nm against 87 Nm), so the default is weighted
    with a small w. Weighted mode can still fail if the limits contradict each other, e.g. a
    joint too fast to brake within tau_max before its position limit. There are no slack
    variables: the call raises RuntimeError, and the caller has to handle it.
    The weighted cost mixes units (m/s^2, rad/s^2 for the task; rad/s^2 for posture), so w is
    a tuning number, not a physical ratio.

    Solver: ProxQP, dense. OSQP (first-order) needed up to 20000 iterations here because
    J^T J + w I is ill-conditioned for small w; ProxQP needs at most 17
    (scripts/06_bench_qp_solvers.py).
    """

    def __init__(self, model, data, site="tcp", kp_pos=400.0, kp_rot=150.0, kp_null=10.0,
                 use_jdot=True, w_post=1e-3, limits=True):
        self.m, self.d = model, data
        self.site = model.site(site).id
        # Indices of the 7 arm joints in qvel / columns of J and M
        self.arm_dofs = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        # Indices of the 7 arm joints in qpos
        self.arm_qpos = np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        # Joint ids, for per-joint model arrays such as jnt_range
        joint_ids = np.array([model.joint(f"joint{i}").id for i in range(1, 8)])
        self.q_home = model.key("home").qpos[self.arm_qpos].copy()

        self.kp = np.r_[np.full(3, kp_pos), np.full(3, kp_rot)]
        self.kd = 2.0 * np.sqrt(self.kp)  # critical damping (unit task-space mass, as in OSC)
        self.kp_null = kp_null
        self.kd_null = 2.0 * np.sqrt(kp_null)
        self.use_jdot = use_jdot  # False only to compare with OSC, which omits Jd qd
        self.w_post = w_post  # None: strict priority; a number: weighted (default 1e-3)
        self.limits = limits  # False only for experiments without limits

        # MuJoCo writes into these every step; allocate once
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.jdotp = np.zeros((3, model.nv))
        self.jdotr = np.zeros((3, model.nv))
        self.M_full = np.zeros((model.nv, model.nv))

        # Limits. Torque: the actuator driving each joint (looked up, not assumed to be 0-6).
        # Check the transmission type too: the gripper actuator drives tendon 0, and its
        # trnid (0) would otherwise match joint1's id.
        on_joint = model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT
        acts = [int(np.flatnonzero(on_joint & (model.actuator_trnid[:, 0] == j))[0])
                for j in joint_ids]
        self.tau_min, self.tau_max = model.actuator_ctrlrange[acts].T
        self.q_min, self.q_max = model.jnt_range[joint_ids].T
        self.qd_max = np.array([2.175] * 4 + [2.61] * 3)  # Franka datasheet; not in the model
        self.dt_lim = 0.05  # horizon for the velocity and position limits

    def _dynamics(self):
        """J (6x7), M (7x7), h (7,), Jd qd (6,) at the current state."""
        m, d, dofs = self.m, self.d, self.arm_dofs

        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp, self.jacr])[:, dofs]
        mujoco.mj_fullM(m, d, self.M_full)
        M = self.M_full[np.ix_(dofs, dofs)]
        h = d.qfrc_bias[dofs]  # gravity + Coriolis

        Jdqd = np.zeros(6)
        if self.use_jdot:
            # mj_jacDot takes a world point and its body, not a site id
            mujoco.mj_jacDot(m, d, self.jdotp, self.jdotr,
                             d.site_xpos[self.site], m.site_bodyid[self.site])
            Jdqd = np.vstack([self.jdotp, self.jdotr])[:, dofs] @ d.qvel[dofs]

        return J, M, h, Jdqd

    def _task_accel(self, target_pos, target_quat, J):
        """Desired site acceleration: PD on the pose error."""
        e = pose_error(self.d, self.site, target_pos, target_quat)
        return self.kp * e - self.kd * (J @ self.d.qvel[self.arm_dofs])

    def __call__(self, target_pos, target_quat, xdd_des=None):
        """Torques for the 7 arm joints. xdd_des overrides the task PD (e.g. an impedance law)."""
        J, M, h, Jdqd = self._dynamics()
        if xdd_des is None:
            xdd_des = self._task_accel(target_pos, target_quat, J)
        a = xdd_des - Jdqd
        q, qd = self.d.qpos[self.arm_qpos], self.d.qvel[self.arm_dofs]
        qdd_post = self.kp_null * (self.q_home - q) - self.kd_null * qd  # posture PD
        n = len(self.arm_dofs)
        I, Z = np.eye(n), np.zeros((n, n))
        A, b = np.hstack([M, -I]), -h  # equalities, x = [qdd; tau]. Dynamics: M qdd - tau = -h

        # Cost 1/2 x^T H x + g^T x. tau's block of H stays 0: tau is set by the dynamics.
        if self.w_post is None:
            # Expand 1/2 ||qdd - qdd_post||_M^2: quadratic term M, linear term -M qdd_post
            H, g = M, -M @ qdd_post
            A = np.vstack([A, np.hstack([J, np.zeros((6, n))])])  # + task rows J qdd = a
            b = np.r_[b, a]
        else:
            # Expand 1/2 ||J qdd - a||^2 + w/2 ||qdd - qdd_post||^2
            w = self.w_post
            H, g = J.T @ J + w * I, -(J.T @ a + w * qdd_post)
            # only dynamics: the task moved into the cost

        C = l = u = None  # inequalities l <= C x <= u
        if self.limits:
            dt = self.dt_lim
            C = np.vstack([
                np.hstack([Z, I]),  # torque: [0 I] x = tau
                np.hstack([I, Z]),  # velocity: qd + qdd dt stays within +-qd_max
                np.hstack([I, Z]),  # position: q + qd dt + 1/2 qdd dt^2 stays in [q_min, q_max]
            ])
            # Velocity and position rows both bound qdd; the solver keeps qdd in both
            l = np.r_[self.tau_min,
                      (-self.qd_max - qd) / dt,
                      2 * (self.q_min - q - qd * dt) / dt**2]
            u = np.r_[self.tau_max,
                      (self.qd_max - qd) / dt,
                      2 * (self.q_max - q - qd * dt) / dt**2]

        qp = proxsuite.proxqp.dense.QP(2 * n, len(b), 0 if C is None else len(C))
        qp.settings.eps_abs = 1e-9  # default 1e-5: up to 2.7e-6 Nm off the OSC, the test needs 1e-6
        qp.settings.verbose = False
        qp.init(np.block([[H, Z], [Z, Z]]), np.r_[g, np.zeros(n)], A, b, C, l, u)
        qp.solve()
        status = qp.results.info.status
        if status != proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED:
            raise RuntimeError(f"QP solver failed: {status}")

        return qp.results.x[n:]  # x = [qdd; tau]
