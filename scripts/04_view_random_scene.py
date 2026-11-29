# View a random tabletop scene: mjpython scripts/04_view_random_scene.py <seed>
import sys
import time

import mujoco
import mujoco.viewer
import numpy as np

from torque_manip.scene_gen import make_scene

seed = int(sys.argv[1]) if len(sys.argv) > 1 else 0
m, info = make_scene(seed)
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)

print(f"seed {seed}")
for obj in info["objects"]:
    print(f"  {obj['name']}: {obj['color']} {obj['material']} {obj['shape']}, half size {obj['size'] * 100:.1f} cm")
for obs in info["obstacles"]:
    print(f"  {obs['name']}: pillar at ({obs['pos'][0]:.2f}, {obs['pos'][1]:.2f}), height {obs['height']:.2f} m")

# Hold the arm at home (joint PD + gravity compensation) so it doesn't fall onto the scene.
arm_dofs = [m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
arm_qpos = [m.joint(f"joint{i}").qposadr[0] for i in range(1, 8)]
q_home = m.key("home").qpos[arm_qpos]
kp = np.array([100, 100, 100, 100, 30, 30, 30])
kd = np.array([10, 10, 10, 10, 3, 3, 3])

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        t0 = time.time()
        d.ctrl[:7] = kp * (q_home - d.qpos[arm_qpos]) - kd * d.qvel[arm_dofs] + d.qfrc_bias[arm_dofs]
        d.ctrl[7] = 255
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(max(0, m.opt.timestep - (time.time() - t0)))
