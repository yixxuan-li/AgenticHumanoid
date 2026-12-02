import json
from types import SimpleNamespace

import mujoco
import numpy as np
from PIL import Image
import pytest

from humanoid_skill_lab.exploration.gpt_client import GPTClient, GPTError
from humanoid_skill_lab.instructions import TASKS
from humanoid_skill_lab.integrations.tabletop import ASSETS, SURFACES
from humanoid_skill_lab.perception.robot_visuals import enhance_robot_and_lighting
from humanoid_skill_lab.perception.tabletop import ground
from humanoid_skill_lab.provenance import ROOT
from humanoid_skill_lab.symbolic.openai_planner import (
    generate_symbolic_task,
    plan_instruction,
    validate_instruction_plan,
)
from humanoid_skill_lab.symbolic.planner import Operator
from humanoid_skill_lab.types import Truth


def _fake_client(payload_text, *, config=None):
    seen = {}

    def create(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(
            usage=SimpleNamespace(model_dump=lambda: {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20}),
            choices=[SimpleNamespace(message=SimpleNamespace(content=payload_text))],
        )

    client = object.__new__(GPTClient)
    client.key = "fixture-not-a-credential"
    client.model = "gpt-6.2"
    client.config = config or {"max_output_tokens": 256, "reasoning_effort": "low"}
    client.client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    return client, seen


def test_default_llm_config_uses_gpt_6_2():
    cfg = json.loads((ROOT / "humanoid_skill_lab/configs/llm.json").read_text())
    assert cfg["model"] == "gpt-6.2"
    assert cfg["key_env"] == "OPENAI_API_KEY"


def test_gpt_client_perceive_plan_and_select(tmp_path):
    frame = tmp_path / "head.png"
    Image.new("RGB", (32, 24), (210, 40, 20)).save(frame)

    client, seen = _fake_client('{"box": [250, 250, 750, 750]}')
    result = client.perceive("Locate the apple.", {"target": "apple"}, [frame], tmp_path / "perceive")
    assert result == {"box": [250, 250, 750, 750]}
    assert seen["model"] == "gpt-6.2"
    assert seen["messages"][1]["content"][1]["image_url"]["detail"] == "high"
    meta = json.loads((tmp_path / "perceive/call.json").read_text())
    assert meta["mode"] == "perceive" and len(meta["input_image_sha256"]) == 1

    client_plan, _ = _fake_client('{"supported": true, "mode": "tabletop_pick", "object": "apple", "surface": "office_desk"}')
    planned = client_plan.plan("Plan task.", {"instruction": "pick apple"}, [frame], tmp_path / "plan")
    assert planned["mode"] == "tabletop_pick"
    assert json.loads((tmp_path / "plan/call.json").read_text())["mode"] == "plan"

    alternatives = [{"id": 1}, {"id": 2}]
    client_sel, _ = _fake_client('{"choice": "B", "reason": "better clearance"}')
    chosen = client_sel.select("Pick option.", {"ctx": 1}, [frame], tmp_path / "select", alternatives)
    assert chosen == {"id": 2}
    saved = json.loads((tmp_path / "select/response.json").read_text())
    assert saved["choice"] == "B" and saved["selected"] == {"id": 2}

    client_bad, _ = _fake_client('{"choice": "Z"}')
    with pytest.raises(GPTError, match="invalid choice"):
        client_bad.select("Pick option.", {}, [], tmp_path / "select_bad", alternatives)


def test_tabletop_ground_uses_openai_worker_and_handles_abstention(tmp_path, monkeypatch):
    image = tmp_path / "head.png"
    rgb = np.full((40, 40, 3), 20, dtype=np.uint8)
    rgb[16:24, 16:24] = [200, 40, 20]
    Image.fromarray(rgb).save(image)
    depth = np.full((40, 40), 0.40, dtype=np.float32)
    depth[16:24, 16:24] = 0.35
    view = SimpleNamespace(xpos=np.array([0.0, 0.0, 1.14]), xmat=np.eye(3).ravel())

    captured = {}

    def fake_worker(mode, payload, llm_config, output, **kwargs):
        captured["mode"] = mode
        captured["payload"] = payload
        return {"box": [350, 350, 650, 650]}

    monkeypatch.setattr("humanoid_skill_lab.perception.tabletop.invoke_worker", fake_worker)
    grounded = ground(image, rgb, depth, view, 70.0, "apple", 0.74, ASSETS["apple"].color, tmp_path / "ev1")
    assert captured["mode"] == "perceive"
    assert captured["payload"]["image_detail"] == "high"
    assert grounded is not None
    center, _ = grounded
    assert np.allclose(center, [0.0, 0.0, 0.79], atol=1e-3)

    # Hidden-target negative control: OpenAI returns {"box": null}
    monkeypatch.setattr(
        "humanoid_skill_lab.perception.tabletop.invoke_worker",
        lambda *a, **k: {"box": None},
    )
    assert ground(image, rgb, depth, view, 70.0, "apple", 0.74, ASSETS["apple"].color, tmp_path / "ev2") is None

    # Region grounding works without chroma filtering on flat desk surfaces.
    region_depth = np.full((40, 40), 0.40, dtype=np.float32)
    monkeypatch.setattr(
        "humanoid_skill_lab.perception.tabletop.invoke_worker",
        lambda *a, **k: {"box": [350, 350, 650, 650]},
    )
    region = ground(
        image,
        rgb,
        region_depth,
        view,
        70.0,
        "tray",
        0.74,
        None,
        tmp_path / "ev3",
        target_kind="region",
    )
    assert region is not None
    assert np.allclose(region[0][2], 0.74, atol=1e-3)


def test_tabletop_ground_keeps_local_qwen_ablation(tmp_path, monkeypatch):
    image = tmp_path / "head.png"
    rgb = np.full((40, 40, 3), 20, dtype=np.uint8)
    rgb[16:24, 16:24] = [200, 40, 20]
    Image.fromarray(rgb).save(image)
    depth = np.full((40, 40), 0.40, dtype=np.float32)
    depth[16:24, 16:24] = 0.35
    view = SimpleNamespace(xpos=np.array([0.0, 0.0, 1.14]), xmat=np.eye(3).ravel())

    called = {}

    def fake_predict(snapshot, prompt, context, images, output):
        called["snapshot"] = snapshot
        return {"box": [350, 350, 650, 650]}

    monkeypatch.setattr("humanoid_skill_lab.exploration.local_vision.predict", fake_predict)
    res = ground(
        image, rgb, depth, view, 70.0, "apple", 0.74, ASSETS["apple"].color, tmp_path / "ev_qwen",
        snapshot=tmp_path / "qwen_snap",
    )
    assert called["snapshot"] == tmp_path / "qwen_snap"
    assert res is not None


def test_instruction_planner_validation_and_symbolic_generation(tmp_path, monkeypatch):
    assert validate_instruction_plan(
        {"supported": True, "mode": "tabletop_pick", "object": "Apple", "surface": "desk", "rationale": "ok"},
        catalog=ASSETS,
        surfaces=SURFACES,
        skill_tasks=TASKS,
    )["surface"] == "office_desk"

    assert validate_instruction_plan(
        {"supported": False, "reason": "No fridge in scene"},
        catalog=ASSETS,
        surfaces=SURFACES,
        skill_tasks=TASKS,
    ) == {"supported": False, "reason": "No fridge in scene"}

    with pytest.raises(ValueError, match="unregistered object"):
        validate_instruction_plan(
            {"supported": True, "mode": "tabletop_pick", "object": "mug", "surface": "office_desk"},
            catalog=ASSETS,
            surfaces=SURFACES,
            skill_tasks=TASKS,
        )

    with pytest.raises(ValueError, match="unsupported skill"):
        validate_instruction_plan(
            {"supported": True, "mode": "skill_task", "task": "backflip"},
            catalog=ASSETS,
            surfaces=SURFACES,
            skill_tasks=TASKS,
        )

    monkeypatch.setattr(
        "humanoid_skill_lab.symbolic.openai_planner.invoke_worker",
        lambda mode, payload, cfg, out, **kw: (
            (out.mkdir(parents=True, exist_ok=True) or None)
            or {"supported": True, "mode": "tabletop_pick", "object": "banana", "surface": "office_desk", "rationale": "matched"}
        ),
    )
    planned = plan_instruction(
        "grab the yellow fruit on the desk",
        catalog=ASSETS,
        surfaces=SURFACES,
        skill_tasks=TASKS,
        output=tmp_path / "inst_plan",
    )
    assert planned["mode"] == "tabletop_pick" and planned["object"] == "banana"
    assert planned["planner_backend"] == "openai_api"

    # Test symbolic task generation fallback from invalid free-form to bounded OpenAI select.
    operators = [
        Operator("pick", 1, (), frozenset({"visible(cube)", "hand_free(right)"}),
                 frozenset({"holding(right,cube)"}), frozenset({"hand_free(right)"})),
        Operator("place", 1, (), frozenset({"holding(right,cube)", "visible(pad)"}),
                 frozenset({"object_in_region(cube,pad)", "hand_free(right)"}), frozenset({"holding(right,cube)"})),
    ]
    initial = {a: Truth.TRUE for a in ("visible(cube)", "visible(pad)", "hand_free(right)")}
    choices = [{"instruction": "Place the red cube on the cyan pad.", "goals": ["object_in_region(cube,pad)"], "ordered_goals": []}]

    def fake_sym_worker(mode, payload, cfg, out, **kw):
        if mode == "plan":
            return {"bad": True}
        assert mode == "select"
        return {"choice": "A", "selected": choices[0]}

    monkeypatch.setattr("humanoid_skill_lab.symbolic.openai_planner.invoke_worker", fake_sym_worker)
    task, assessment, method, backend = generate_symbolic_task(
        "Generate task", {}, initial, operators, tmp_path / "sym",
        choices=choices,
        validator=lambda cand: "instruction" in cand and "goals" in cand,
    )
    assert backend == "openai_api" and method == "constrained_choice"
    assert assessment["status"] == "feasible" and assessment["steps"] == 2
    assert task == choices[0]


def test_realistic_robot_visuals_preserves_physics_and_clears_flat_emission():
    robot_xml = ROOT / "vendor/ScaleBFM/ScaleBridge/scalebridge/data/robot/g1_29dof/g1_29dof_dex3.xml"
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    for mesh in spec.meshes:
        if mesh.file:
            mesh.file = str(robot_xml.parent / "meshes" / mesh.file)
    spec.meshdir = ""
    before_collision_count = sum(1 for g in spec.geoms if g.parent.name != "world" and (g.contype or g.conaffinity))
    enhance_robot_and_lighting(spec)
    after_collision_count = sum(1 for g in spec.geoms if g.parent.name != "world" and (g.contype or g.conaffinity))
    assert before_collision_count == after_collision_count
    assert spec.visual.headlight.active == 1
    assert {"indoor_key_light", "indoor_fill_light", "indoor_rim_light"} <= {l.name for l in spec.lights}
    # All robot collision duplicates moved off RGB group 0 into collision-only group 3.
    robot_group0 = [g for g in spec.geoms if g.parent.name != "world" and g.group == 0]
    assert robot_group0 == []
    # Visual group 1 geoms use physically shaded non-emissive materials with sentinel geom rgba.
    mats = {m.name: m for m in spec.materials}
    visual_geoms = [g for g in spec.geoms if g.parent.name != "world" and g.group == 1]
    assert visual_geoms
    for geom in visual_geoms:
        assert geom.material in {"g1_shell_metal", "g1_dark_chassis", "g1_dex3_palm", "g1_dex3_grip"}
        assert mats[geom.material].emission == 0.0
        assert np.allclose(geom.rgba, [0.5, 0.5, 0.5, 1.0])
    # Must compile cleanly.
    spec.compile()


def test_phase4_expanded_tabletop_catalog_trays_and_program_schema(tmp_path):
    from humanoid_skill_lab.integrations.tabletop import ASSETS, TRAYS, task_layout, vertices
    from humanoid_skill_lab.skills.dex3_transfer import check_program

    assert {"apple", "banana", "orange", "can", "carton"} <= set(ASSETS)
    assert {"tray", "tray2"} <= set(TRAYS)
    for name, asset in ASSETS.items():
        pts = vertices(name)
        assert np.allclose(np.ptp(pts, axis=0), asset.dimensions, atol=1e-5)

    for task_type in ("pick", "pick_place", "ordered_sort"):
        office = task_layout(7, task_type)
        assert len(office["objects"]) == 2
        assert len(office["trays"]) == {"pick": 0, "pick_place": 1, "ordered_sort": 2}[task_type]
        unseen = task_layout(
            7,
            task_type,
            workcell_placement={"position": [5.16, 0.88, 0.76], "yaw": 1.5708},
        )
        assert unseen["support_height"] == 0.69
        assert len(unseen["trays"]) == len(office["trays"])

    prog = check_program(
        {
            "version": 2,
            "pick": {
                "forward_offset_m": 0.11,
                "height_offset_m": 0.06,
                "lateral_offset_m": 0.0,
                "lift_m": 0.18,
                "surface_bias_scale": 0.35,
                "contact_retry": {"setback_delta_m": 0.02, "height_delta_m": -0.01},
                "object_overrides": {
                    "banana": {"forward_offset_m": 0.14},
                    "can": {"forward_offset_m": 0.12, "height_offset_m": 0.065},
                },
            },
            "place": {
                "release_clearance_m": 0.027,
                "lateral_adjustment_m": -0.012,
                "carry_seconds": 3.0,
            },
        }
    )
    assert prog["pick"]["surface_bias_scale"] == 0.35

    assert validate_instruction_plan(
        {"supported": True, "mode": "tabletop_place", "object": "orange", "surface": "desk", "destination": "tray"},
        catalog=ASSETS,
        surfaces=SURFACES,
        skill_tasks=TASKS,
    )["destination"] == "tray"

    assert validate_instruction_plan(
        {"supported": True, "mode": "tabletop_sort", "objects": ["apple", "carton"]},
        catalog=ASSETS,
        surfaces=SURFACES,
        skill_tasks=TASKS,
    )["objects"] == ["apple", "carton"]
