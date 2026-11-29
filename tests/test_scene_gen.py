import mujoco
import numpy as np
from torque_manip.scene_gen import make_scene


def test_same_seed_same_scene():
    _, a = make_scene(0)
    _, b = make_scene(0)
    _, c = make_scene(1)
    assert a == b
    assert a != c


def test_info_uses_plain_strings():
    _, info = make_scene(0)
    for obj in info["objects"]:
        for key in ("shape", "color", "material"):
            assert type(obj[key]) is str


def test_scene_is_stable():
    for seed in range(20):
        m, info = make_scene(seed)
        d = mujoco.MjData(m)
        mujoco.mj_resetDataKeyframe(m, d, m.key("home").id)
        mujoco.mj_forward(m, d)
        bodies = [m.body(o["name"]).id for o in info["objects"]]
        start = d.xpos[bodies].copy()

        # nothing touches at the start except objects resting on the floor
        floor = m.geom("floor").id
        for c in d.contact[: d.ncon]:
            assert floor in (c.geom1, c.geom2), f"seed {seed}: overlapping geoms at start"

        arm_dofs = [m.joint(f"joint{i}").dofadr[0] for i in range(1, 8)]
        for _ in range(500):  # 1 s with the arm held by gravity compensation
            d.ctrl[:7] = d.qfrc_bias[arm_dofs]
            mujoco.mj_step(m, d)
        moved = np.linalg.norm(d.xpos[bodies] - start, axis=1).max()
        assert moved < 0.005, f"seed {seed}: an object moved {moved * 1000:.1f} mm"
