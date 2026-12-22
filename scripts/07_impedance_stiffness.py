# E1: is the TCP stiffness the one we asked for? Push the TCP with known wrenches (10 N, 1 Nm)
# at 5 arm configurations and measure the 6x6 stiffness. Headless, about 15 s.
#   OSC (Kp = 400 N/m, 150 Nm/rad): stiffness is Lambda Kp, configuration dependent and asymmetric
#   Impedance (K = the same numbers): stiffness is K
#   Impedance through the QP: strict mode = K; weighted mode (the default) approximately K
import mujoco
import numpy as np

from torque_manip.compliance import PANDA_XML, Impedance, ImpedanceQP, _Arm, measure_stiffness
from torque_manip.osc import OSC

K_SET = np.diag([400.0] * 3 + [150.0] * 3)
CONTROLLERS = {
    "OSC": lambda m, d: OSC(m, d),
    "Impedance": lambda m, d: Impedance(m, d, k_pos=400, k_rot=150),
    "Impedance via QP, strict": lambda m, d: ImpedanceQP(m, d, k_pos=400, k_rot=150, w_post=None,
                                                         limits=False),
    "Impedance via QP, weighted": lambda m, d: ImpedanceQP(m, d, k_pos=400, k_rot=150),
}


def configs(m, d, n=5, seed=0):
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    q_home = d.qpos[:7].copy()
    rng = np.random.default_rng(seed)
    return [q_home] + [q_home + rng.uniform(-0.3, 0.3, 7) for _ in range(n - 1)]


def summarize(K):
    """Diagonal ratio to the set value, worst off-diagonal coupling, asymmetry."""
    ratio = np.diag(K) / np.diag(K_SET)
    off = K - np.diag(np.diag(K))
    coupling = np.max(np.abs(off) / np.sqrt(np.outer(np.abs(np.diag(K)), np.abs(np.diag(K)))))
    asym = np.linalg.norm(K - K.T) / np.linalg.norm(K)
    return ratio, coupling, asym


def main():
    m = mujoco.MjModel.from_xml_path(PANDA_XML)
    d = mujoco.MjData(m)
    qs = configs(m, d)
    print("Stiffness measured / set, per axis [x y z rx ry rz]; worst coupling; asymmetry")
    rows = {name: [] for name in CONTROLLERS}
    for k, q0 in enumerate(qs):
        print(f"\nconfiguration {k}" + (" (home)" if k == 0 else ""))
        for name, make in CONTROLLERS.items():
            K = measure_stiffness(m, d, make, q0)
            ratio, coupling, asym = summarize(K)
            rows[name].append((ratio, coupling, asym))
            print(f"  {name:28s} {np.array2string(ratio, precision=2, floatmode='fixed')}"
                  f"  coupling {coupling:5.2f}  asym {asym:5.2f}")
        # Prediction for the OSC: Lambda Kp at q0
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        d.qpos[:7] = q0
        mujoco.mj_forward(m, d)
        _, _, Lam, _ = _Arm(m, d).dynamics()
        print(f"  {'(OSC predicted: Lambda Kp)':28s} "
              f"{np.array2string(np.diag(Lam @ K_SET) / np.diag(K_SET), precision=2, floatmode='fixed')}")

    print("\nOver all configurations:")
    for name, r in rows.items():
        ratios = np.array([x[0] for x in r])
        print(f"  {name:28s} measured/set from {ratios.min():.2f} to {ratios.max():.2f}, "
              f"worst coupling {max(x[1] for x in r):.2f}, worst asymmetry {max(x[2] for x in r):.2f}")


if __name__ == "__main__":
    main()
