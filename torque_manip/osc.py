import mujoco
import numpy as np


def pose_error(data, site, target_pos, target_quat):
    """6D error [position; world-frame axis-angle], matching the rows of mj_jacSite."""
    e_pos = target_pos - data.site_xpos[site]

    # Rotation error = target * current^-1, as a 3D axis-angle vector.
    # Quaternions can't be subtracted: wrong size (4 vs 3) and q, -q are the same rotation.
    cur, cur_inv, err = np.zeros(4), np.zeros(4), np.zeros(4)
    mujoco.mju_mat2Quat(cur, data.site_xmat[site])
    mujoco.mju_negQuat(cur_inv, cur)
    mujoco.mju_mulQuat(err, target_quat, cur_inv)
    e_rot = np.zeros(3)
    mujoco.mju_quat2Vel(e_rot, err, 1.0)

    return np.r_[e_pos, e_rot]


class OSC:
    """Operational space controller: tau = J^T Lam (Kp e - Kd xd) + N tau_null + h."""

    def __init__(self, model, data, site="tcp", kp_pos=400.0, kp_rot=150.0, kp_null=10.0,
                 project_null=True):
        self.m, self.d = model, data
        self.site = model.site(site).id
        # Columns of J / M / qvel (dofadr) and entries of qpos (qposadr) for joint1..7
        self.arm_dofs = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.arm_qpos = np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        self.q_home = model.key("home").qpos[self.arm_qpos].copy()

        # Lam turns the task-space dynamics into unit mass, so kd = 2 sqrt(kp) is critical damping.
        self.kp = np.r_[np.full(3, kp_pos), np.full(3, kp_rot)]
        self.kd = 2.0 * np.sqrt(self.kp)
        self.kp_null = kp_null
        self.kd_null = 2.0 * np.sqrt(kp_null)
        self.project_null = project_null  # False only to show what the projection is for

        # MuJoCo writes into these every step; allocate once (all nv columns, sliced later)
        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.M_full = np.zeros((model.nv, model.nv))

    def __call__(self, target_pos, target_quat):
        m, d, dofs = self.m, self.d, self.arm_dofs
        q, qd = d.qpos[self.arm_qpos], d.qvel[dofs]

        # Jacobian (6x7), joint-space inertia (7x7), task-space inertia Lam (6x6)
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp, self.jacr])[:, dofs]
        mujoco.mj_fullM(m, d, self.M_full)
        M_inv = np.linalg.inv(self.M_full[np.ix_(dofs, dofs)])
        Lam = np.linalg.pinv(J @ M_inv @ J.T, rcond=1e-3)  # rcond guards against singularities

        # Task: PD in task space, scaled by Lam into a force, mapped to joints by J^T
        e = pose_error(d, self.site, target_pos, target_quat)
        tau = J.T @ Lam @ (self.kp * e - self.kd * (J @ qd))

        # Posture: pull toward q_home. N = I - J^T J_bar^T removes any part that would
        # accelerate the site (J_bar = M^-1 J^T Lam is the dynamically consistent inverse).
        tau_null = self.kp_null * (self.q_home - q) - self.kd_null * qd
        if self.project_null:
            J_bar = M_inv @ J.T @ Lam
            tau_null = (np.eye(len(dofs)) - J.T @ J_bar.T) @ tau_null

        return tau + tau_null + d.qfrc_bias[dofs]  # qfrc_bias = h (gravity + Coriolis)
