# torque-manip

A manipulation stack for a torque-controlled Franka Panda in MuJoCo, written from the torque level up: a hand-written operational space controller, QP whole-body control with torque and joint limits, a safety filter, scripted-expert data collection, an imitation-learning policy, and success rates measured over 100 random scenes.

![Scripted pick-and-place, 2x speed](docs/demo.gif)

Every layer is implemented in this repo rather than taken from a library, and every layer has a number attached to it.

## Status

| Stage | What it shows | Result | State |
|---|---|---|---|
| Operational space control | Rigid-body dynamics, task-space inertia, critically damped PD, gravity and Coriolis compensation | Reaches 3 target poses to within 1 mm | Done |
| Null-space posture control | Dynamically consistent projection for the redundant 7th joint | Elbow swings 0.25 rad while the gripper drifts 0.03 mm; without the projection it drifts 2.1 mm | Done |
| Scripted pick-and-place | Waypoint sequencing, target ramping, grasping | Cube placed on target to within 1 mm in xy | Done |
| Random scene generation | Seeded randomization of shape, color, material, friction and obstacles | 20 seeds verified collision-free and stable | Done |
| QP whole-body control | The OSC rewritten as a QP over joint accelerations and torques; posture as a second task; torque and joint limits as hard constraints | With the task as a hard equality and no limits or posture, gives the OSC's torques to 1e-6 Nm. On a 30 cm target jump the OSC commands 3.5x the torque limit; the QP never exceeds it and still reaches the target | Done |
| Compliant control | Impedance (natural inertia), admittance, hybrid force/position control; a wrist force sensor; environments of known stiffness | Measured TCP stiffness equals the commanded K (OSC's is off by 0.1x to 18x); stability maps for impedance vs admittance; 10 N wipe held to 0.4 N RMS with a 2 mm surface error, where impedance is off by 2 N | Done |
| Scripted expert and evaluation | Expert on random scenes, headless evaluation harness | Success, collision and breakage rates over 100 seeds | Planned |
| Safety constraints | CBF obstacle avoidance and a grasp-force limit, added to the QP | Collision rate, glass breakage rate | Planned |
| Imitation learning | Dataset of expert episodes, policy trained on it, outputs fed to the controller | Policy success rate over 100 seeds | Planned |
| Language-specified tasks | "Put the red glass block on the target" parsed into an object and a force limit | Success rate by instruction type | Planned |
| Mobile base and whole-body control | Arm on a wheeled base, one controller for both | | Stretch |

## How it fits together

```
task (target pose, later a language instruction)
        │
        ▼
policy: scripted expert → learned policy     outputs a target pose and a gripper command
        │
        ▼
QP whole-body controller                     turns the pose target into 7 joint torques, while
                                             respecting torque, joint, obstacle and grasp-force limits
        │
        ▼
MuJoCo: Panda with torque motors, random tabletop scene
```

The learned policy never outputs torques. It outputs pose targets, and the controller below it stays the same whether the targets come from a script or a network. The operational space controller is the special case of the QP with one task and no limits active.

## Layout

| Path | Contents |
|---|---|
| `torque_manip/osc.py` | Operational space controller |
| `torque_manip/wbc.py` | QP whole-body controller |
| `torque_manip/compliance.py` | Impedance, admittance, hybrid force control, force sensor, contact test scene |
| `torque_manip/scene_gen.py` | Random scene generator: `make_scene(seed)` returns a compiled model and a description of what is in it |
| `scripts/01_gravity_comp.py` | Joint-space PD with gravity compensation |
| `scripts/02_osc_reach.py` | Drag a target in the viewer and the gripper follows |
| `scripts/03_pick_place.py` | Scripted pick-and-place |
| `scripts/04_view_random_scene.py` | View the scene for a given seed |
| `scripts/05_qp_vs_osc.py` | OSC vs QP-WBC: the target-jump and joint-limit experiments, and the figure below |
| `scripts/06_bench_qp_solvers.py` | OSQP vs ProxQP vs quadprog on the same QP |
| `scripts/07_impedance_stiffness.py` | Measured 6x6 TCP stiffness: OSC vs impedance vs impedance through the QP |
| `scripts/08_impedance_vs_admittance.py` | Pressing into plates of known stiffness: stability maps |
| `scripts/09_hybrid_wipe.py` | Constant-force wipe with a misestimated surface: impedance vs hybrid |
| `tests/` | Reach accuracy, null-space projection, QP = OSC, torque and joint limits, scene determinism and stability, impedance stiffness, force-sensor sign, admittance and hybrid force control |

## Running it

Requires Python 3.13 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

pytest -q                                   # run the tests
mjpython scripts/02_osc_reach.py            # drag the green sphere
mjpython scripts/03_pick_place.py           # pick-and-place; press Enter to run it again
mjpython scripts/04_view_random_scene.py 3  # random scene, seed 3

pip install -e ".[experiments]"             # matplotlib, and the solvers compared in script 06
python scripts/05_qp_vs_osc.py              # prints the tables below, saves docs/qp_vs_osc.png
python scripts/06_bench_qp_solvers.py       # solver comparison, about 1 minute
python scripts/07_impedance_stiffness.py    # stiffness table, about 15 s
python scripts/08_impedance_vs_admittance.py  # stability maps, about 15 s
python scripts/09_hybrid_wipe.py            # wipe table and figure, about 5 s
```

On macOS the viewer scripts need `mjpython`, which is installed with MuJoCo. On Linux, use `python`.

## Notes on the controller

- The task-space inertia is `Λ = (J M⁻¹ Jᵀ)⁻¹`, computed with a pseudo-inverse that drops singular values below a threshold, so the controller stays bounded near singularities.
- Damping is `kd = 2√kp`. This is critical damping because `Λ` makes the task-space dynamics behave like a unit mass.
- Orientation error is the world-frame axis-angle of `target ⊗ conj(current)`, which matches the frame of the rotational Jacobian.
- The posture torque is projected through `N = I − Jᵀ J̄ᵀ` with `J̄ = M⁻¹ Jᵀ Λ`, so it cannot accelerate the gripper.

## Notes on the QP whole-body controller

![OSC vs QP-WBC](docs/qp_vs_osc.png)

One QP per control step (500 Hz), over `x = [q̈; τ]` (14 variables):

```
min   ½‖J q̈ − a‖² + (w/2)‖q̈ − q̈_post‖²        task and posture, both as costs
s.t.  M q̈ − τ = −h                              rigid-body dynamics
      −τ_max ≤ τ ≤ τ_max                         torque limits
      q̈ keeps q̇ within ±q̇_max and q within [q_min, q_max] over the next Δt
```

where `a = Kp e − Kd ẋ − J̇q̇` is the desired task acceleration and `q̈_post` is a joint-space PD toward the home posture.

- **Why τ stays a variable.** With a fixed base, τ could be eliminated (`τ = M q̈ + h`) and the QP would have 7 variables. Keeping it makes the torque limits plain bounds and keeps the same form for a floating base, where the dynamics have rows with no actuator.
- **Why the task is a cost, not a constraint.** With the task as an equality (strict priority, the OSC special case) and torque limits on, the 30 cm jump has no solution at the first step: the task asks for 308 Nm on joints 1 and 3, whose limit is 87 Nm. As a cost, the QP gets as close as the limits allow. The price is that the posture task pulls on the TCP, and the steady-state error scales with `w` (30 cm jump, after 3 s): 10 mm at `w = 0.1`, 1.3 mm at `1e-2`, 0.13 mm at `1e-3` (the default), 0.013 mm at `1e-4`.
- **What the straighter path comes from.** The OSC omits `J̇q̇`; the QP includes it. With `J̇q̇` off, the QP's path is identical to the OSC's (11.5 mm off the line); with it on, 1.8 mm. During the jump `‖J̇q̇‖` peaks at 8 m/s², four times the task acceleration at that moment. The QP formulation itself does not straighten the path.
- **Joint limits as a braking horizon.** Requiring `q + q̇Δt + ½q̈Δt² ≤ q_max` turns a position limit into a bound on q̈. It predicts one horizon ahead with constant q̈, so it is not a guarantee (hence the small overshoot below), and all limits are hard: if they contradict each other the QP has no solution and the controller raises an error rather than relaxing one. Δt trades overshoot against how early the joint brakes:

| Joint 1 driven into a limit | Overshoot | Peak speed | Joint-stop torque |
|---|---|---|---|
| No limits in the QP | 4.5 mrad | 0.72 rad/s | 13.7 Nm |
| Δt = 0.002 s | 0.03 mrad | 0.72 rad/s | 0 |
| Δt = 0.05 s (default) | 0.12 mrad | 0.72 rad/s | 0.2 Nm |
| Δt = 0.2 s | 0 | 0.22 rad/s | 0 |

- **Why ProxQP and not OSQP.** The cost Hessian `JᵀJ + wI` has a condition number of about `3.4 / w`. OSQP, a first-order (ADMM) method, needs more iterations as `w` shrinks; ProxQP takes Newton-type steps and does not. Same closed-loop run (the three targets of `test_reaches_targets`, 4500 QPs) for each solver; ProxQP at the controller's tolerance (`eps_abs = 1e-9`), OSQP at 1e-5:

| w | OSQP: max iterations (failed QPs at the default 4000 cap) | ProxQP: max iterations | ProxQP: mean time |
|---|---|---|---|
| 1e-1 | 225 (0) | 11 | 31 µs |
| 1e-2 | 1075 (0) | 14 | 31 µs |
| 1e-3 | 7200 (2) | 17 | 31 µs |
| 1e-4 | over 20000 (6) | 16 | 31 µs |

quadprog, a dual active-set solver, takes 15 µs, but it needs a strictly convex cost, so τ has to be eliminated first. ProxQP accepts the 14-variable form as it is.

## Notes on compliant control

All three controllers make the TCP behave like a spring-damper against the force `F_ext` the environment puts on it. They differ in what they need and where they fail.

| | Law | Needs a force sensor | Stiffness against `F_ext` |
|---|---|---|---|
| OSC (above) | `Jᵀ Λ (Kp e − Kd ẋ)` | No | `Λ Kp`: changes with the configuration |
| Impedance | `Jᵀ (K e − D ẋ)`, `D` from `Λ` so each mode is critically damped | No | `K` |
| Admittance | sensor drives `M_d ẍ_r + D ẋ_r + K (x_r − x₀) = F_ext`, a stiff inner loop tracks `x_r` | Yes | `K`, if the inner loop keeps up |
| Hybrid | impedance in x, y and rotation; PI on the measured force along z | Yes | Force, not position, along z |

**The OSC is not an impedance controller.** Pushing the TCP with known wrenches (10 N, 1 Nm) at five arm configurations and measuring the 6x6 stiffness, against a commanded 400 N/m and 150 Nm/rad:

| Controller | Measured / commanded (diagonal) | Largest cross-coupling | Asymmetry |
|---|---|---|---|
| OSC | 0.11 to 18.1 | 1.37 | 0.30 |
| Impedance | 1.00 | 0.00 | 0.00 |
| Impedance through the QP, task as equality | 1.00 | 0.00 | 0.00 |
| Impedance through the QP, task as cost (`w = 1e-3`) | 0.95 to 1.03 | 0.10 | 0.11 |

The OSC's numbers follow `Λ Kp`: Λ is the task-space inertia, which is 14 kg along x and much less in rotation at the home pose, so the same gains give stiffnesses that differ by two orders of magnitude.

![Impedance vs admittance](docs/impedance_vs_admittance.png)

**Impedance vs admittance, pressing 1 cm into a plate.** The plate rides on a spring of set stiffness (MuJoCo's own contact softness is normalized by mass and cannot be set in N/m; measured through the probe, the plate is 1.00e3, 1.00e4 and 0.997e5 N/m, and 1.3e8 N/m when welded). A run counts as stable if the force varies by less than 5% over the last second and the probe never leaves the plate.

- Impedance is stable on every plate and every K, and settles within 0.1 N of the series-spring force `K k_env / (K + k_env) × 1 cm` (the 0.1 N is the probe's weight). The one red cell is a 2 µm, 250 Hz integrator artifact that dies out by 9 s.
- Admittance is stable or not depending on the virtual mass `M_d`, not on the plate. With `M_d = 2 kg` it chatters on 13 of 16 cells (inner gain 300) or 16 of 16 (inner gain 3000); with `M_d = 10 kg` it is stable on all 16 with either. The TCP's own apparent mass along z is 4.6 to 7 kg, and asking an admittance controller to show less mass than the robot has is what breaks it.
- A soft inner loop costs accuracy: with inner gain 300 the steady force at K = 1000 on the rigid plate is 6.0 N instead of 10, because the contact force pushes the TCP off the reference.
- Sensor delay of 20 ms changes nothing. At 40 ms, 6 of 16 cells stay stable, and they are the soft plates: delay breaks admittance on stiff surfaces first.

![Hybrid vs impedance wipe](docs/hybrid_wipe.png)

**Wiping with 10 N when the surface is not where we think.** The probe slides 10 cm in 4 s. Impedance presses `10 N / K` below the estimated surface, so its force is only as good as that estimate; the hybrid controller closes a PI loop on the measured force.

| Surface height error | Tilt | Impedance: RMS / max force error | Hybrid: RMS / max force error |
|---|---|---|---|
| −2 mm | 0° | 2.11 / 2.79 N | 0.39 / 0.68 N |
| 0 | 0° | 0.40 / 0.71 N | 0.39 / 0.67 N |
| +2 mm | 0° | 1.90 / 2.65 N | 0.39 / 0.67 N |
| −2 mm | 1° | 2.18 / 3.44 N | 0.39 / 0.68 N |
| 0 | 1° | 0.65 / 1.47 N | 0.39 / 0.68 N |
| +2 mm | 1° | 1.98 / 3.56 N | 0.39 / 0.68 N |

Impedance is off by `K × height error` (1000 N/m × 2 mm = 2 N) and drifts by about 1.7 N along the tilted plate; the hybrid controller does not care. Its 0.4 N floor comes from the simulator: while sliding with friction, the rigid contact fires in one 2 ms step out of four with a ~40 N pulse and is off in between, for either controller and any probe shape, and goes away with friction off. Only the average force is meaningful, so the hybrid loop reads the sensor through a 30 Hz low-pass and the table uses a 100 ms moving average. The cause of the pulsing is not yet understood.

## Credits

The Panda model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), modified to use torque motors. Its license is in `assets/franka_emika_panda/LICENSE`.
