# E3: wipe a surface with a constant 10 N while sliding 10 cm, when the surface is not where we
# think it is (height off by -2 / 0 / +2 mm, plate tilted 0 or 1 degree along the wipe).
# Headless, about 5 s.
#   Impedance: press the target f_des / K below the estimated surface. The force is
#   K x (real depth), so every mm of height error is K x 1 mm of force error.
#   Hybrid: impedance in x, y and orientation, PI on the measured force along z.
# Both approach and press with the same impedance controller; hybrid takes over once in contact.
# Contact chatter (simulator, open issue): while sliding with friction, the contact fires in
# one 2 ms step out of four with a ~40 N pulse and is off in between, for either controller and
# any probe shape (sphere, box, cylinder); it goes away with friction off. Only the average force
# means anything, so, as with a real F/T sensor, the hybrid loop reads a 30 Hz low-pass and the
# numbers below use a 100 ms moving average (a whole number of pulses: a 20 ms window catches 2
# or 3 of them and fakes a +-2 N swing).
import mujoco
import numpy as np

from torque_manip.compliance import ForceSensor, HybridForce, Impedance, contact_scene, reset_home

F_DES = 10.0
K = 1000.0                       # impedance translational stiffness (N/m)
TIP = 0.03                       # probe tip below the TCP
Y0, Y1 = -0.05, 0.05             # wipe from Y0 to Y1 ...
T_APPROACH, T_PRESS, T_WIPE, T_HOLD = 1.5, 1.0, 4.0, 1.0   # ... in T_WIPE seconds
T_SWITCH = T_APPROACH + 0.7      # hybrid takes over (the impedance press ramp ends at +0.5)
AVG = 0.1                        # force averaging window (s)
HEIGHT_ERR = [-0.002, 0.0, 0.002]  # true surface minus the height we believe (m)
TILT = [0.0, 1.0]                  # degrees, about world x: the surface rises along +y


def wipe(kind, height_err, tilt_deg, k_env=None):
    """Returns time, measured normal force, and the wipe-phase mask."""
    m, info = contact_scene(k_env=k_env, plate_gap=0.02 + height_err, plate_tilt_deg=tilt_deg)
    d = mujoco.MjData(m)
    reset_home(m, d)
    dt = m.opt.timestep
    site = m.site("tcp").id
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, d.site_xmat[site])
    start = d.site_xpos[site].copy()
    believed_top = info["top"] - height_err

    imp = Impedance(m, d, k_pos=K)
    sensor = ForceSensor(m, d, cutoff_hz=30.0)
    hyb = HybridForce(m, d, sensor, f_des=F_DES, k_pos=K)
    above = np.array([start[0], Y0, believed_top + TIP + 0.003])     # 3 mm above, at the start
    pressed = above - [0, 0, 0.003 + F_DES / K]                     # impedance press target

    t_end = T_APPROACH + T_PRESS + T_WIPE + T_HOLD
    n = int(t_end / dt)
    t, f = np.arange(n) * dt, np.empty(n)
    v_wipe = np.array([0, (Y1 - Y0) / T_WIPE, 0])
    twist = np.r_[v_wipe, 0, 0, 0]                                   # target_vel is 6D
    for i in range(n):
        ti = t[i]
        vel = None
        if ti < T_APPROACH:
            target = start + min(1.0, ti / 1.0) * (above - start)
        elif ti < T_APPROACH + T_PRESS:
            target = above + min(1.0, (ti - T_APPROACH) / 0.5) * (pressed - above)
        elif ti < T_APPROACH + T_PRESS + T_WIPE:
            target = pressed + (ti - T_APPROACH - T_PRESS) * v_wipe
            vel = twist
        else:
            target = pressed + T_WIPE * v_wipe
        if kind == "hybrid" and ti >= T_SWITCH:
            d.ctrl[:7] = hyb(target, quat, vel)
        else:
            d.ctrl[:7] = imp(target, quat, vel)
        mujoco.mj_step(m, d)
        f[i] = sensor.true_force()[2]
    wiping = (t >= T_APPROACH + T_PRESS) & (t < T_APPROACH + T_PRESS + T_WIPE)
    return t, smooth(f, int(round(AVG / dt))), wiping


def smooth(x, n):
    """Trailing moving average over n samples (the first n-1 use what is there)."""
    c = np.cumsum(np.r_[0.0, x])
    i = np.arange(1, len(x) + 1)
    return (c[i] - c[np.maximum(i - n, 0)]) / np.minimum(i, n)


def main():
    results = {}
    print(f"Force error while wiping (target {F_DES:.0f} N, {AVG * 1e3:.0f} ms average), "
          "RMS / max |f - f_des| in N")
    print(f"{'height err':>11} {'tilt':>5}   {'impedance':>15}   {'hybrid':>15}")
    for tilt in TILT:
        for dh in HEIGHT_ERR:
            row = []
            for kind in ("impedance", "hybrid"):
                t, f, w = wipe(kind, dh, tilt)
                err = f[w] - F_DES
                results[kind, dh, tilt] = (t, f)
                row.append(f"{np.sqrt(np.mean(err ** 2)):6.2f} / {np.max(np.abs(err)):5.2f}")
            print(f"{dh * 1e3:+8.0f} mm {tilt:4.0f}°   {row[0]:>15}   {row[1]:>15}")

    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=True)
    for ax, kind in zip(axes, ("impedance", "hybrid")):
        for (k, dh, tilt), (t, f) in results.items():
            if k != kind:
                continue
            ax.plot(t, f, lw=1, ls="-" if tilt == 0 else "--",
                    label=f"height {dh * 1e3:+.0f} mm, tilt {tilt:.0f}°")
        ax.axhline(F_DES, color="k", lw=0.8)
        ax.axvspan(T_APPROACH + T_PRESS, T_APPROACH + T_PRESS + T_WIPE, color="0.92")
        ax.set_title({"impedance": f"Impedance (K = {K:.0f} N/m)",
                      "hybrid": "Hybrid: PI on measured force along z"}[kind])
        ax.set_xlabel(f"time (s); grey = wiping 10 cm; force = {AVG * 1e3:.0f} ms average")
        ax.set_ylim(0, 20)
    axes[0].set_ylabel("normal force (N)")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("docs/hybrid_wipe.png", dpi=110)
    print("saved docs/hybrid_wipe.png")


if __name__ == "__main__":
    main()
