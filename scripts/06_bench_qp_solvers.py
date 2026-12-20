# Why the QP-WBC uses ProxQP: three solvers on the same weighted QP with limits, for several w.
# Closed loop, the three targets of test_reaches_targets (4500 steps); each solver drives its own
# simulation. About 1 minute. Needs the extras: pip install -e ".[experiments]"
#   OSQP      first-order (ADMM): iterations grow as w shrinks, since cond(J^T J + w I) ~ 1/w
#   ProxQP    dense, Newton-type inner steps: at most ~15 iterations for every w
#   quadprog  dual active-set; needs a positive definite cost, so tau = M qdd + h is substituted
#             and only qdd (7 vars) is left
import time

import mujoco
import numpy as np
import osqp
import proxsuite
import quadprog
import scipy.sparse as sp

from torque_manip.wbc import QPWBC

SCENE = "assets/franka_emika_panda/tabletop.xml"


def build(wbc, target, quat):
    """Pieces shared by all solvers (copied from QPWBC.__call__)."""
    J, M, h, Jdqd = wbc._dynamics()
    a = wbc._task_accel(target, quat, J) - Jdqd
    q, qd = wbc.d.qpos[wbc.arm_qpos], wbc.d.qvel[wbc.arm_dofs]
    qdd_post = wbc.kp_null * (wbc.q_home - q) - wbc.kd_null * qd
    dt = wbc.dt_lim
    lo_vel, hi_vel = (-wbc.qd_max - qd) / dt, (wbc.qd_max - qd) / dt
    lo_pos, hi_pos = 2 * (wbc.q_min - q - qd * dt) / dt**2, 2 * (wbc.q_max - q - qd * dt) / dt**2
    return J, M, h, a, qdd_post, lo_vel, hi_vel, lo_pos, hi_pos


def solve_osqp(wbc, p, w, max_iter):
    J, M, h, a, qp_, lv, hv, lp, hp = p
    n = 7
    I, Z = np.eye(n), np.zeros((n, n))
    H, g = J.T @ J + w * I, -(J.T @ a + w * qp_)
    A = np.vstack([np.hstack([M, -I]), np.hstack([Z, I]), np.hstack([I, Z]), np.hstack([I, Z])])
    l = np.r_[-h, wbc.tau_min, lv, lp]
    u = np.r_[-h, wbc.tau_max, hv, hp]
    P = sp.csc_matrix(np.triu(np.block([[H, Z], [Z, Z]])))
    s = osqp.OSQP()
    s.setup(P, np.r_[g, np.zeros(n)], sp.csc_matrix(A), l, u, verbose=False,
            eps_abs=1e-5, eps_rel=1e-5, max_iter=max_iter)
    r = s.solve(raise_error=False)
    return r.x[n:], r.info.status == "solved", r.info.iter


def solve_proxqp(wbc, p, w):
    J, M, h, a, qp_, lv, hv, lp, hp = p
    n = 7
    I, Z = np.eye(n), np.zeros((n, n))
    H = np.block([[J.T @ J + w * I, Z], [Z, Z]])
    g = np.r_[-(J.T @ a + w * qp_), np.zeros(n)]
    Aeq, beq = np.hstack([M, -I]), -h
    C = np.vstack([np.hstack([Z, I]), np.hstack([I, Z]), np.hstack([I, Z])])
    l = np.r_[wbc.tau_min, lv, lp]
    u = np.r_[wbc.tau_max, hv, hp]
    qp = proxsuite.proxqp.dense.QP(2 * n, n, 3 * n)
    qp.settings.eps_abs = 1e-9  # same as QPWBC
    qp.settings.verbose = False
    qp.init(H, g, Aeq, beq, C, l, u)
    qp.solve()
    ok = qp.results.info.status == proxsuite.proxqp.QPSolverOutput.PROXQP_SOLVED
    return qp.results.x[n:], ok, qp.results.info.iter


def solve_quadprog(wbc, p, w):
    """7 vars: tau = M qdd + h substituted. quadprog: min 1/2 x'Gx - a'x s.t. C'x >= b."""
    J, M, h, a, qp_, lv, hv, lp, hp = p
    n = 7
    I = np.eye(n)
    G = J.T @ J + w * I
    av = J.T @ a + w * qp_
    # each two-sided bound lo <= R x <= hi becomes R x >= lo and -R x >= -hi
    R = np.vstack([M, -M, I, -I, I, -I])
    b = np.r_[wbc.tau_min - h, -wbc.tau_max + h, lv, -hv, lp, -hp]
    try:
        qdd, _, _, it, _, _ = quadprog.solve_qp(G, av, R.T, b, 0)
    except ValueError:  # "constraints are inconsistent, no solution"
        return np.zeros(n), False, 0
    return M @ qdd + h, True, int(it[0])  # it = [iterations, constraints dropped]


def run(name, solve, w):
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    wbc = QPWBC(m, d, w_post=w)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])
    start = d.site_xpos[wbc.site].copy()
    times, iters, fails, errs = [], [], 0, []
    tau_ratio, qd_ratio = 0.0, 0.0
    for target in [start + [0, 0.15, -0.1], start + [0.1, -0.1, -0.2], start]:
        for _ in range(1500):
            p = build(wbc, target, quat)
            t0 = time.perf_counter()
            tau, ok, it = solve(wbc, p, w)
            times.append(time.perf_counter() - t0)
            iters.append(it)
            fails += not ok
            tau_ratio = max(tau_ratio, np.max(np.abs(tau) / wbc.tau_max))
            d.ctrl[:7] = tau
            d.ctrl[7] = 255
            mujoco.mj_step(m, d)
            qd_ratio = max(qd_ratio, np.max(np.abs(d.qvel[wbc.arm_dofs]) / wbc.qd_max))
        errs.append(1e3 * np.linalg.norm(target - d.site_xpos[wbc.site]))
    t = 1e6 * np.array(times)
    print(f"{name:16s} w={w:<7g} fail={fails:4d}/4500  iter max={max(iters):6d}  "
          f"t mean={t.mean():7.1f}us max={t.max():8.1f}us  "
          f"err(mm)={' '.join(f'{e:.2f}' for e in errs)}  "
          f"|tau|/max={tau_ratio:.3f}  |qd|/max={qd_ratio:.3f}")


if __name__ == "__main__":
    print("fail: steps where the solver did not converge. err: TCP error after each 3 s target.")
    for w in [1e-1, 1e-2, 1e-3, 1e-4]:
        run("osqp 4000", lambda wb, p, w: solve_osqp(wb, p, w, 4000), w)
        run("osqp 20000", lambda wb, p, w: solve_osqp(wb, p, w, 20000), w)
        run("proxqp dense", solve_proxqp, w)
        run("quadprog (7)", solve_quadprog, w)
        print()
