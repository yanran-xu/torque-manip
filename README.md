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
| QP whole-body control | The OSC rewritten as a QP over joint accelerations and torques; posture as a second task; torque and joint limits as constraints | Matches the OSC exactly when no limit is active; torques never exceed the limits | Next |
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
| `torque_manip/scene_gen.py` | Random scene generator: `make_scene(seed)` returns a compiled model and a description of what is in it |
| `scripts/01_gravity_comp.py` | Joint-space PD with gravity compensation |
| `scripts/02_osc_reach.py` | Drag a target in the viewer and the gripper follows |
| `scripts/03_pick_place.py` | Scripted pick-and-place |
| `scripts/04_view_random_scene.py` | View the scene for a given seed |
| `tests/` | Reach accuracy, null-space projection, scene determinism and scene stability |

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
```

On macOS the viewer scripts need `mjpython`, which is installed with MuJoCo. On Linux, use `python`.

## Notes on the controller

- The task-space inertia is `Λ = (J M⁻¹ Jᵀ)⁻¹`, computed with a pseudo-inverse that drops singular values below a threshold, so the controller stays bounded near singularities.
- Damping is `kd = 2√kp`. This is critical damping because `Λ` makes the task-space dynamics behave like a unit mass.
- Orientation error is the world-frame axis-angle of `target ⊗ conj(current)`, which matches the frame of the rotational Jacobian.
- The posture torque is projected through `N = I − Jᵀ J̄ᵀ` with `J̄ = M⁻¹ Jᵀ Λ`, so it cannot accelerate the gripper.

## Credits

The Panda model is from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie), modified to use torque motors. Its license is in `assets/franka_emika_panda/LICENSE`.
