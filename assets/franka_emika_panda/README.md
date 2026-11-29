# Franka Emika Panda

From [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/main/franka_emika_panda), licensed under Apache-2.0 (see `LICENSE`).

Changes made in this repo:

- `panda.xml`: the seven arm actuators are torque motors (±87 Nm for joints 1–4, ±12 Nm for joints 5–7) in place of the original position servos. A `tcp` site is added between the fingertips.
- `tabletop.xml`: new. The robot with a floor, a cube and a draggable target.
- `tabletop_empty.xml`: new. The robot and floor only, used by the random scene generator.
- The other Menagerie variants (MJX, no-hand, standalone scene) are not included.
