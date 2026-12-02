import numpy as np

from humanoid_skill_lab.perception.gaussian_rgb import composite_rgb
from humanoid_skill_lab.symbolic.execution import execute
from humanoid_skill_lab.symbolic.planner import Operator
from humanoid_skill_lab.symbolic.tasks import screen_task
from humanoid_skill_lab.types import Truth


def test_composition_checks_observed_effects_before_continuing():
    source = "object_in_region(block,source)"
    holding = "holding(right,block)"
    goal = "object_in_region(block,destination)"
    pick = Operator("pick", 1, (), frozenset([source]), frozenset([holding]), frozenset([source]))
    place = Operator("place", 1, (), frozenset([holding]), frozenset([goal]), frozenset([holding]))
    operators = [pick, place]
    initial = {source: Truth.TRUE}
    state = initial.copy()
    calls = []

    def invoke(operator):
        calls.append(operator.skill)
        state.update(dict.fromkeys(operator.add, Truth.TRUE))
        return True

    task = {"instruction": "Transfer the block", "goals": [goal], "ordered_goals": [[holding]]}
    assert screen_task(task, initial, operators) == {"status": "feasible", "steps": 2}
    report = execute(state.copy, invoke, [goal], operators)
    assert report["status"] == "effect_unverified"
    assert calls == ["pick"]

    state = initial.copy()
    calls.clear()

    def verified_invoke(operator):
        state.update(dict.fromkeys(operator.delete, Truth.FALSE))
        return invoke(operator)

    report = execute(state.copy, verified_invoke, [goal], operators, ordered_goals=[[holding]])
    assert report["status"] == "success"
    assert calls == ["pick", "place"]


def test_gaussian_composite_keeps_foreground_only_when_visible():
    background = np.zeros((1, 3, 3), dtype=np.uint8)
    foreground = np.full_like(background, 255)
    rgb, depth = composite_rgb(background, np.array([[1., 1., np.nan]]), foreground,
                               np.array([[0.5, 2., 2.]]), np.array([[True, True, True]]))
    np.testing.assert_array_equal(rgb[0, :, 0], [255, 0, 255])
    np.testing.assert_array_equal(depth, [[0.5, 1., 2.]])


def test_dex3_camera_attaches_to_fixed_head_frame():
    import mujoco

    from humanoid_skill_lab.perception.head_mount import add_dex3_head_camera

    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="torso_link")
    before = spec.compile()
    add_dex3_head_camera(spec)
    model = spec.compile()
    camera = model.camera("head_rgbd")
    assert model.body(int(camera.bodyid[0])).name == "head_link"
    assert (model.nq, model.nv) == (before.nq, before.nv)
