import numpy as np
import pytest

from humanoid_skill_lab.integrations.tabletop import ASSETS, CENTER, FRAME, HALF_SIZE, layout, resolve_pick, vertices
from humanoid_skill_lab.perception.tabletop import estimate


def test_catalog_commands_and_metric_meshes():
    for name, asset in ASSETS.items():
        assert resolve_pick(f"Pick the {name} from the desk.") == (name, "office_desk")
        assert np.allclose(np.ptp(vertices(name), axis=0), asset.dimensions)
    with pytest.raises(ValueError, match="catalog"):
        resolve_pick("pick the missing asset from the desk")
    assert resolve_pick("push") is None


def test_seeded_support_contains_both_assets():
    for seed in range(12):
        _, *positions = layout(seed)
        for position in positions:
            local = FRAME.inv().apply(position - np.r_[CENTER, .74])
            for asset in ASSETS.values():
                assert np.all(np.abs(local[:2]) + np.linalg.norm(asset.dimensions[:2])/2 < HALF_SIZE)
    assert not np.allclose(layout(0)[1], layout(1)[1])


def test_depth_grounding_rejects_missing_and_table_only():
    depth = np.full((40, 40), .4)
    box = [400, 400, 600, 600]
    view = np.eye(3)
    position = np.array([0, 0, 1.14])
    assert estimate(depth, None, position, view, 70, .74) is None
    assert estimate(depth, box, position, view, 70, .74) is None
    depth[16:24, 16:24] = .35
    center, _ = estimate(depth, box, position, view, 70, .74)
    assert np.allclose(center, [0, 0, .79])
    assert estimate(depth, box, position, view, 70, .74, np.zeros_like(depth, dtype=bool)) is None


def test_settle_requires_contact_with_the_registered_surface(tmp_path):
    import mujoco
    from types import SimpleNamespace
    from humanoid_skill_lab.integrations.tabletop import add_asset, settle

    spec = mujoco.MjSpec()
    robot = spec.worldbody.add_body(name="robot", pos=[0, 0, 1])
    robot.add_freejoint()
    robot.add_geom(type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[.1, 0, 0])
    spec.worldbody.add_geom(name="env_calibrated_desk_top", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[*CENTER, .72], size=[.4, .8, .02])
    source = np.r_[CENTER, .74]
    add_asset(spec, "apple", source, tmp_path)
    piece = SimpleNamespace(name="apple", body="env_pick_apple", source=source)
    model = spec.compile()
    settle(model, mujoco.MjData(model), [piece], 0, np.array([], dtype=int))
    spec.worldbody.add_geom(name="env_obstruction", type=mujoco.mjtGeom.mjGEOM_BOX,
                            pos=[*CENTER, .77], size=[.12, .12, .03])
    model = spec.compile()
    with pytest.raises(ValueError, match="Placement blocked"):
        settle(model, mujoco.MjData(model), [piece], 0, np.array([], dtype=int))
