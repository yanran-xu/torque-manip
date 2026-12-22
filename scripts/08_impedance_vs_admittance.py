# E2: impedance vs admittance in contact. The probe is commanded 1 cm into a plate whose
# stiffness we set (spring-mounted plate, 1e3 / 1e4 / 1e5 N/m, or welded = "rigid"), and we
# sweep the controller stiffness K. Headless, about 15 s.
#   Impedance: torque = J^T (K e - D xd) + ...; no force sensor needed.
#   Admittance: the force sensor drives a virtual mass-spring-damper, a stiff inner loop
#   tracks it. Swept: virtual mass m_d, inner gain, sensor delay.
# A run counts as stable if, over the last second, the force std is < 5% of its mean and the
# probe never leaves the plate. Expected steady force: series springs K k_env / (K + k_env) * 1 cm.
# Known false alarm: Impedance K=100 on the 1e5 plate shows 2 um, 250 Hz chatter (the Nyquist
# frequency of the 2 ms step, i.e. an integrator artifact) that dies out by about 9 s.
import mujoco
import numpy as np

from torque_manip.compliance import Admittance, ForceSensor, Impedance, contact_scene, reset_home

DEPTH = 0.01            # commanded penetration below the plate top (m)
TIP = 0.03              # probe tip below the TCP: probe_offset + probe_radius
K_ENVS = [1e3, 1e4, 1e5, None]
K_CTRL = [100, 300, 1000, 3000]
T, RAMP = 4.0, 1.0      # run length and approach ramp (s)
ADMITTANCE = [          # (label, m_d, kp_inner, delay steps of 2 ms)
    ("m_d=2, kp_in=300", 2.0, 300.0, 0),
    ("m_d=2, kp_in=3000", 2.0, 3000.0, 0),
    ("m_d=10, kp_in=300", 10.0, 300.0, 0),
    ("m_d=10, kp_in=3000", 10.0, 3000.0, 0),
    ("m_d=10, kp_in=3000, 40 ms delay", 10.0, 3000.0, 20),  # 20 ms: still all stable
]


def press(k_env, make, depth=DEPTH):
    """Run one press. Returns (force trace, TCP z trace), force = what the plate pushes up with."""
    m, info = contact_scene(k_env=k_env)
    d = mujoco.MjData(m)
    reset_home(m, d)
    site = m.site("tcp").id
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    start = d.site_xpos[site].copy()
    goal = start.copy()
    goal[2] = info["top"] + TIP - depth
    sensor = ForceSensor(m, d)
    ctrl = make(m, d, sensor)
    n, n_ramp = int(T / m.opt.timestep), int(RAMP / m.opt.timestep)
    f, z = np.empty(n), np.empty(n)
    for i in range(n):
        target = start + min(1.0, (i + 1) / n_ramp) * (goal - start)
        d.ctrl[:7] = ctrl(target, quat)
        mujoco.mj_step(m, d)
        if not np.isfinite(d.qpos).all():
            return None, None
        f[i], z[i] = sensor.true_force()[2], d.site_xpos[site][2]
    return f, z


def verdict(f, dt=0.002):
    if f is None:
        return dict(mean=np.nan, rel_std=np.inf, stable=False)
    last = f[-int(1.0 / dt):]
    mean = last.mean()
    rel_std = last.std() / max(abs(mean), 1e-9)
    return dict(mean=mean, rel_std=rel_std, stable=rel_std < 0.05 and last.min() > 0)


def calibrate(k_env):
    """Effective plate stiffness seen at the probe: dF / dz between 5 mm and 10 mm presses."""
    make = lambda m, d, s: Impedance(m, d, k_pos=1000)
    (f1, z1), (f2, z2) = press(k_env, make, 0.005), press(k_env, make, 0.010)
    return (f2[-1] - f1[-1]) / (z1[-1] - z2[-1])


def expected(K, k_env):
    k = K if k_env is None else K * k_env / (K + k_env)
    return k * DEPTH


def sweep():
    rows = {"Impedance": lambda K: (lambda m, d, s: Impedance(m, d, k_pos=K))}
    for label, m_d, kp, delay in ADMITTANCE:
        def adm(K, m_d=m_d, kp=kp, delay=delay):
            def make(m, d, _):
                return Admittance(m, d, ForceSensor(m, d, delay_steps=delay), k=K, m_d=m_d,
                                  kp_inner=kp)
            return make
        rows["Admittance " + label] = adm
    return {name: [[verdict(press(k_env, f(K))[0]) for k_env in K_ENVS] for K in K_CTRL]
            for name, f in rows.items()}


def env_name(k):
    return "rigid" if k is None else f"{k:.0e}"


def main():
    print("Plate stiffness seen by the probe (N/m):")
    for k in K_ENVS:
        print(f"  set {env_name(k):>6}: measured {calibrate(k):.3g}")

    res = sweep()
    for name, grid in res.items():
        print(f"\n{name}   (cell: steady force N / expected N, std/mean, ok or X)")
        print("  K \\ k_env " + "".join(f"{env_name(k):>24}" for k in K_ENVS))
        for K, row in zip(K_CTRL, grid):
            cells = "".join(f"{r['mean']:7.2f}/{expected(K, k):5.2f} {r['rel_std']:6.3f} "
                            f"{'ok' if r['stable'] else 'X ':>2}  " for r, k in zip(row, K_ENVS))
            print(f"  {K:>8}  {cells}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5), sharex=True, sharey=True)
    for ax, (name, grid) in zip(axes.flat, res.items()):
        rel = np.array([[min(r["rel_std"], 10.0) for r in row] for row in grid])
        ax.imshow(np.log10(np.maximum(rel, 1e-4)), cmap="RdYlGn_r", vmin=-4, vmax=1)
        for i, row in enumerate(grid):
            for j, r in enumerate(row):
                ax.text(j, i, "stable" if r["stable"] else f"{r['rel_std']:.2f}",
                        ha="center", va="center", fontsize=8)
        ax.set_title(name.replace("Admittance ", "Admittance\n"), fontsize=9)
        ax.set_xticks(range(len(K_ENVS)), [env_name(k) for k in K_ENVS])
        ax.set_yticks(range(len(K_CTRL)), K_CTRL)
    for ax in axes[-1]:
        ax.set_xlabel("environment stiffness (N/m)")
    for ax in axes[:, 0]:
        ax.set_ylabel("controller K (N/m)")
    fig.suptitle("Pressing 1 cm into a plate: force std / mean over the last second "
                 "(stable = < 5% and no lift-off)")
    fig.tight_layout()
    fig.savefig("docs/impedance_vs_admittance.png", dpi=110)
    print("\nsaved docs/impedance_vs_admittance.png")


if __name__ == "__main__":
    main()
