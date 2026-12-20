# OSC vs QP-WBC: the two B3 experiments. Prints the tables in the README and saves
# docs/qp_vs_osc.png. Headless, about 2 s.
#   1. The target jumps 30 cm: OSC asks for 3.5x the torque limit, the QP stays within it.
#   2. The posture task drives joint 1 into a limit: with limits the QP brakes before it.
import mujoco
import numpy as np

from torque_manip.osc import OSC
from torque_manip.wbc import QPWBC

SCENE = "assets/franka_emika_panda/tabletop.xml"
DT = 0.002  # MuJoCo timestep in the scene


def load():
    m = mujoco.MjModel.from_xml_path(SCENE)
    d = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    return m, d


def jump(make, steps=1000):
    """Experiment 1. Logs TCP error, path deviation from the straight line, commanded torque."""
    m, d = load()
    ctrl = make(m, d)
    site = m.site("tcp").id
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    start = d.site_xpos[site].copy()
    target = start + [0, 0.3, 0]
    line = (target - start) / np.linalg.norm(target - start)
    tau_max = m.actuator_ctrlrange[:7, 1]
    log = {"err": [], "dev": [], "tau_ratio": []}
    try:
        for _ in range(steps):
            tau = ctrl(target, quat)
            d.ctrl[:7] = tau  # MuJoCo clips this to ctrlrange
            d.ctrl[7] = 255
            mujoco.mj_step(m, d)
            p = d.site_xpos[site] - start
            log["err"].append(np.linalg.norm(target - d.site_xpos[site]))
            log["dev"].append(np.linalg.norm(p - (p @ line) * line))
            log["tau_ratio"].append(np.max(np.abs(tau) / tau_max))  # commanded, before clipping
    except RuntimeError as e:
        return {"fail": str(e)}
    return {k: np.array(v) for k, v in log.items()}


def joint_limit(dt_lim, limits=True, steps=1500):
    """Experiment 2. Joint 1's limit moved to 0.1 rad above start, posture target 0.5 rad above."""
    m, d = load()
    wbc = QPWBC(m, d, kp_null=100.0, limits=limits)
    wbc.dt_lim = dt_lim
    q1 = d.qpos[wbc.arm_qpos[0]]
    wbc.q_max[0] = m.jnt_range[0, 1] = q1 + 0.10  # QP limit and MuJoCo's joint stop
    wbc.q_home[0] += 0.5
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[wbc.site])
    start = d.site_xpos[wbc.site].copy()
    q, stop = [], []
    for _ in range(steps):
        d.ctrl[:7] = wbc(start, quat)
        d.ctrl[7] = 255
        mujoco.mj_step(m, d)
        q.append(d.qpos[wbc.arm_qpos[0]] - q1)
        stop.append(abs(d.qfrc_constraint[wbc.arm_dofs[0]]))  # torque from MuJoCo's joint stop
    q = np.array(q)
    return {"q": q, "over": max(0.0, (q - 0.10).max()), "qd": np.abs(np.diff(q)).max() / DT,
            "stop": max(stop)}


def main():
    runs = {
        "OSC": lambda m, d: OSC(m, d),
        "QP strict, no limits, no Jd qd": lambda m, d: QPWBC(m, d, w_post=None, limits=False,
                                                              use_jdot=False),
        "QP strict, no limits": lambda m, d: QPWBC(m, d, w_post=None, limits=False),
        "QP strict + limits": lambda m, d: QPWBC(m, d, w_post=None),
        "QP weighted + limits": lambda m, d: QPWBC(m, d),
    }
    print("Experiment 1: target jumps 30 cm (1000 steps, 2 s)")
    print(f"{'controller':34s} {'steps over':>10s} {'peak |tau|/limit':>17s} "
          f"{'path dev (mm)':>14s} {'final err (mm)':>15s}")
    res = {}
    for name, make in runs.items():
        r = res[name] = jump(make)
        if "fail" in r:
            print(f"{name:34s} fails at step 0: {r['fail']}")
            continue
        print(f"{name:34s} {np.sum(r['tau_ratio'] > 1 + 1e-6):10d} {r['tau_ratio'].max():17.2f} "
              f"{1e3 * r['dev'].max():14.1f} {1e3 * r['err'][-1]:15.2f}")

    print("\nExperiment 2: joint 1 driven into a limit 0.1 rad away (1500 steps, 3 s)")
    print(f"{'setting':16s} {'overshoot (mrad)':>17s} {'peak qd (rad/s)':>16s} {'stop torque (Nm)':>17s}")
    sweep = {"no limits": joint_limit(0.05, limits=False)}
    for dt_lim in [0.002, 0.01, 0.05, 0.1, 0.2]:
        sweep[f"dt = {dt_lim}"] = joint_limit(dt_lim)
    for name, r in sweep.items():
        print(f"{name:16s} {1e3 * r['over']:17.2f} {r['qd']:16.2f} {r['stop']:17.1f}")

    plot(res, sweep)


def plot(res, sweep):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(11, 7), constrained_layout=True)
    t1 = DT * np.arange(1000)
    # OSC and the strict QP without limits send the same torques (up to Jd qd): dashed on top
    show = {"OSC": ("C0", "-"), "QP strict, no limits": ("C2", "--"),
            "QP weighted + limits": ("C3", "-")}
    for name, (color, ls) in show.items():
        r = res[name]
        ax[0, 0].plot(t1, r["tau_ratio"], color=color, ls=ls, label=name)
        ax[0, 1].plot(t1, 1e3 * r["dev"], color=color, ls=ls, label=name)
    ax[0, 0].axhline(1, color="k", ls="--", lw=1, label="torque limit")
    ax[0, 0].set(xlim=(0, 0.3), xlabel="time (s)", ylabel="max_i |tau_i| / limit_i",
                 title="30 cm jump: commanded torque")
    ax[0, 1].set(xlim=(0, 1), xlabel="time (s)", ylabel="mm",
                 title="30 cm jump: TCP distance from the straight line")
    ax[0, 0].legend()
    ax[0, 1].legend()

    t2 = DT * np.arange(1500)
    for i, (name, r) in enumerate(sweep.items()):
        ax[1, 0].plot(t2, 1e3 * (r["q"] - 0.10), color=f"C{i}", label=name)
    ax[1, 0].axhline(0, color="k", ls="--", lw=1, label="joint limit")
    ax[1, 0].set(xlim=(0, 1.5), ylim=(-30, 8), xlabel="time (s)", ylabel="mrad",
                 title="Joint 1 position relative to its limit")
    ax[1, 0].legend(fontsize=8)

    names = list(sweep)
    ax[1, 1].bar(names, [r["qd"] for r in sweep.values()], color=[f"C{i}" for i in range(len(names))])
    ax[1, 1].set(ylabel="rad/s", title="Joint 1 peak speed: a longer dt brakes earlier")
    ax[1, 1].tick_params(axis="x", rotation=30)

    fig.savefig("docs/qp_vs_osc.png", dpi=120)
    print("\nsaved docs/qp_vs_osc.png")


if __name__ == "__main__":
    main()
