# Scripted pick-and-place: move the cube onto the green target using OSC.
# Press Enter in the viewer to reset the scene and run it again.
import time

import mujoco
import mujoco.viewer
import numpy as np

from torque_manip.osc import OSC

OPEN, CLOSED = 255, 0
HOVER = np.array([0, 0, 0.15])
LIFT = np.array([0, 0, 0.2])
ENTER = 257  # GLFW key code

m = mujoco.MjModel.from_xml_path("assets/franka_emika_panda/tabletop.xml")
d = mujoco.MjData(m)
osc = OSC(m, d)
tcp_id = m.site("tcp").id
grasp_quat = np.zeros(4)  # keeps the gripper pointing down; set on reset
rerun = False


def reset():
    mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
    mujoco.mj_forward(m, d)
    mujoco.mju_mat2Quat(grasp_quat, d.site_xmat[tcp_id])


def on_key(keycode):
    global rerun
    if keycode == ENTER:
        rerun = True


def go(goal, grip, seconds):
    start = d.site_xpos[tcp_id].copy()
    n_steps = int(seconds / m.opt.timestep)
    for i in range(n_steps):
        t0 = time.time()
        # Ramp the target over 80% of the time, then settle; a sudden jump drops the cube.
        alpha = min(1.0, (i + 1) / (0.8 * n_steps))
        d.ctrl[:7] = osc(start + alpha * (goal - start), grasp_quat)
        d.ctrl[7] = grip
        mujoco.mj_step(m, d)
        viewer.sync()
        time.sleep(max(0, m.opt.timestep - (time.time() - t0)))


def pick_and_place():
    cube_pos = d.xpos[m.body("cube").id].copy()
    place_pos = d.site_xpos[m.site("target").id].copy()
    go(cube_pos + HOVER, OPEN, 2.0)
    go(cube_pos, OPEN, 2.0)
    go(cube_pos, CLOSED, 1.0)
    go(cube_pos + LIFT, CLOSED, 2.0)
    go(place_pos + HOVER, CLOSED, 5.0)
    go(place_pos, CLOSED, 2.0)
    go(place_pos, OPEN, 1.0)
    go(place_pos + LIFT, OPEN, 3.0)
    return place_pos + LIFT


with mujoco.viewer.launch_passive(m, d, key_callback=on_key) as viewer:
    while viewer.is_running():
        reset()
        rest_pos = pick_and_place()
        rerun = False
        while viewer.is_running() and not rerun:  # hold until Enter or the window closes
            go(rest_pos, OPEN, 0.1)
