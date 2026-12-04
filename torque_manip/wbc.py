import mujoco
import numpy as np
import osqp
import scipy.sparse as sp

from torque_manip.osc import pose_error


class QPWBC:
    """Whole-body controller: one QP over x = [qdd; tau].

    min  1/2 qdd^T M qdd
    s.t. M qdd - tau = -h               (dynamics)
         J qdd       = xdd_des - Jd qd  (task)
    With only these equalities it gives the same torques as OSC (kp_null=0).
    """

    def __init__(self, model, data, site="tcp", kp_pos=400.0, kp_rot=150.0, use_jdot=True):
        self.m, self.d = model, data
        self.site = model.site(site).id
        # Indices of the 7 arm joints in qvel / columns of J and M
        self.arm_dofs = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        # Indices of the 7 arm joints in qpos
        self.arm_qpos = np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])

        self.kp = np.r_[np.full(3, kp_pos), np.full(3, kp_rot)]
        self.kd = 2.0 * np.sqrt(self.kp)  # critical damping (unit task-space mass, as in OSC)
        self.use_jdot = use_jdot  # False only to compare with OSC, which omits Jd qd

        # MuJoCo writes into these every step; allocate once
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.jdotp = np.zeros((3, model.nv))
        self.jdotr = np.zeros((3, model.nv))
        self.M_full = np.zeros((model.nv, model.nv))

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

    def __call__(self, target_pos, target_quat):
        J, M, h, Jdqd = self._dynamics()
        xdd_des = self._task_accel(target_pos, target_quat, J)
        n = len(self.arm_dofs)
        Z = np.zeros((n, n))

        # Cost: only qdd is penalized (top-left block). OSQP reads the upper triangle.
        P = sp.csc_matrix(np.triu(np.block([[M, Z], [Z, Z]])))
        q = np.zeros(2 * n)

        # Equalities (l = u):  [M  -I] x = -h   and   [J  0] x = xdd_des - Jd qd
        A = sp.csc_matrix(np.block([[M, -np.eye(n)], [J, np.zeros((6, n))]]))
        b = np.r_[-h, xdd_des - Jdqd]

        solver = osqp.OSQP()
        solver.setup(P, q, A, b, b, verbose=False, eps_abs=1e-5, eps_rel=1e-5)
        result = solver.solve()
        if result.info.status != "solved":
            raise RuntimeError(f"QP solver failed: {result.info.status}")

        return result.x[n:]  # x = [qdd; tau]
