# The gripper follows the green target. Drag the target in the viewer:
# double-click it, then Ctrl + right-drag.
import time

import mujoco
import mujoco.viewer
import numpy as np

from torque_manip.osc import OSC

m = mujoco.MjModel.from_xml_path("assets/franka_emika_panda/tabletop.xml")
d = mujoco.MjData(m)
mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
mujoco.mj_forward(m, d)

osc = OSC(m, d)
tcp_id = m.site("tcp").id
target_id = m.site("target").id
target_quat = np.zeros(4)  # keep the starting orientation
mujoco.mju_mat2Quat(target_quat, d.site_xmat[tcp_id])
OFFSET = np.array([0, 0, 0.05])  # stay 5 cm above the target so the fingers don't hit the floor

with mujoco.viewer.launch_passive(m, d) as viewer:
    while viewer.is_running():
        t0 = time.time()
        d.ctrl[:7] = osc(d.site_xpos[target_id] + OFFSET, target_quat)
        d.ctrl[7] = 255  # gripper open
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(max(0, m.opt.timestep - (time.time() - t0)))
