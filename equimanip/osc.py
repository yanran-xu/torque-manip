import mujoco
import numpy as np


class OSC:
    """Operational space controller: computes arm torques that drive a site to a target pose."""

    def __init__(self, model, data, site="tcp", kp_pos=400.0, kp_rot=150.0, kp_null=10.0,
                 project_null=True):
        self.m, self.d = model, data
        self.site = model.site(site).id
        self.arm_dofs = np.array([model.joint(f"joint{i}").dofadr[0] for i in range(1, 8)])
        self.arm_qpos = np.array([model.joint(f"joint{i}").qposadr[0] for i in range(1, 8)])
        self.q_home = model.key("home").qpos[self.arm_qpos].copy()

        # Critical damping for unit mass: Lambda makes the task-space dynamics unit mass.
        self.kp = np.r_[np.full(3, kp_pos), np.full(3, kp_rot)]
        self.kd = 2.0 * np.sqrt(self.kp)
        self.kp_null = kp_null
        self.kd_null = 2.0 * np.sqrt(kp_null)
        self.project_null = project_null  # False only to show what the projection is for

        self.jacp = np.zeros((3, model.nv))
        self.jacr = np.zeros((3, model.nv))
        self.M_full = np.zeros((model.nv, model.nv))

    def __call__(self, target_pos, target_quat):
        m, d = self.m, self.d
        dofs = self.arm_dofs

        # Jacobian (6 x 7) and task-space inertia (6 x 6)
        mujoco.mj_jacSite(m, d, self.jacp, self.jacr, self.site)
        J = np.vstack([self.jacp, self.jacr])[:, dofs]
        mujoco.mj_fullM(m, d, self.M_full)
        M_inv = np.linalg.inv(self.M_full[np.ix_(dofs, dofs)])
        Lam = np.linalg.pinv(J @ M_inv @ J.T, rcond=1e-3)  # rcond guards against singularities

        # Pose error; orientation as a world-frame axis-angle vector, to match J
        e_pos = target_pos - d.site_xpos[self.site]
        cur_quat, cur_conj, err_quat = np.zeros(4), np.zeros(4), np.zeros(4)
        mujoco.mju_mat2Quat(cur_quat, d.site_xmat[self.site])
        mujoco.mju_negQuat(cur_conj, cur_quat)
        mujoco.mju_mulQuat(err_quat, target_quat, cur_conj)
        e_rot = np.zeros(3)
        mujoco.mju_quat2Vel(e_rot, err_quat, 1.0)
        e = np.r_[e_pos, e_rot]

        # Task torque
        qd = d.qvel[dofs]
        tau = J.T @ Lam @ (self.kp * e - self.kd * (J @ qd))

        # Posture torque, projected so it can't accelerate the site
        q = d.qpos[self.arm_qpos]
        tau_null = self.kp_null * (self.q_home - q) - self.kd_null * qd
        if self.project_null:
            J_bar = M_inv @ J.T @ Lam
            tau_null = (np.eye(len(dofs)) - J.T @ J_bar.T) @ tau_null
        tau += tau_null

        return tau + d.qfrc_bias[dofs]  # gravity and Coriolis compensation
