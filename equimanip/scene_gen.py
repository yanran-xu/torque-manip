import mujoco
import numpy as np

SCENE_XML = "assets/franka_emika_panda/tabletop_empty.xml"

SHAPES = {
    "box": mujoco.mjtGeom.mjGEOM_BOX,
    "cylinder": mujoco.mjtGeom.mjGEOM_CYLINDER,
    "sphere": mujoco.mjtGeom.mjGEOM_SPHERE,
}
COLORS = {
    "red": [0.9, 0.2, 0.2, 1],
    "green": [0.2, 0.8, 0.3, 1],
    "blue": [0.2, 0.4, 0.9, 1],
    "yellow": [0.95, 0.85, 0.2, 1],
}
# density (kg/m^3), sliding friction, break force (N; inf = unbreakable)
MATERIALS = {
    "wood": (600, 0.8, np.inf),
    "steel": (7800, 0.5, np.inf),
    "glass": (2500, 0.4, 25.0),
    "soap": (1000, 0.2, np.inf),
}

X_RANGE = (0.35, 0.65)
Y_RANGE = (-0.3, 0.3)
HALF_SIZE_RANGE = (0.02, 0.03)  # graspable: the open gripper spans 8 cm
OBSTACLE_RADIUS = 0.03
OBSTACLE_HEIGHT_RANGE = (0.15, 0.3)
GAP = 0.02  # minimum clearance between footprints


def _sample_free_xy(rng, radius, placed):
    """Rejection-sample an (x, y) whose footprint circle clears every placed one."""
    for _ in range(1000):
        xy = rng.uniform([X_RANGE[0], Y_RANGE[0]], [X_RANGE[1], Y_RANGE[1]])
        if all(np.linalg.norm(xy - p) >= radius + r + GAP for p, r in placed):
            placed.append((xy, radius))
            return xy
    raise RuntimeError("could not place every item without overlap; reduce the item count")


def make_scene(seed, n_objects=3, n_obstacles=2):
    """Build a random tabletop scene. The same seed always gives the same scene."""
    rng = np.random.default_rng(seed)
    spec = mujoco.MjSpec.from_file(SCENE_XML)
    placed = []  # (xy, footprint radius) of everything on the table
    info = {"objects": [], "obstacles": []}

    for i in range(n_obstacles):
        height = float(rng.uniform(*OBSTACLE_HEIGHT_RANGE))
        x, y = _sample_free_xy(rng, OBSTACLE_RADIUS, placed)
        spec.worldbody.add_geom(
            name=f"obstacle{i}", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[OBSTACLE_RADIUS, height / 2, 0], pos=[x, y, height / 2],
            rgba=[0.5, 0.5, 0.5, 1])
        info["obstacles"].append({"name": f"obstacle{i}", "pos": [float(x), float(y)], "height": height})

    for i in range(n_objects):
        shape = str(rng.choice(list(SHAPES)))
        color = str(rng.choice(list(COLORS)))
        material = str(rng.choice(list(MATERIALS)))
        density, friction, break_force = MATERIALS[material]
        h = float(rng.uniform(*HALF_SIZE_RANGE))
        # A box's corners reach h * sqrt(2) from its center in the xy plane.
        footprint = h * np.sqrt(2) if shape == "box" else h
        x, y = _sample_free_xy(rng, footprint, placed)

        body = spec.worldbody.add_body(name=f"obj{i}", pos=[x, y, h])
        body.add_freejoint()
        body.add_geom(
            name=f"obj{i}", type=SHAPES[shape], size=[h, h, h], rgba=COLORS[color],
            density=density, friction=[friction, 0.005, 0.0001])
        info["objects"].append({
            "name": f"obj{i}", "shape": shape, "color": color, "material": material,
            "size": h, "density": density, "friction": friction, "break_force": break_force,
        })

    return spec.compile(), info
