"""Tests for Robot Skill Protocol v2.0 (situation robustness, multi-skill extensibility, and demo harness)."""
import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

from humanoid_skill_lab.exploration.demo_harness import (
    export_improved_dex3_package,
    extract_demonstration_cues,
    generate_llm_tasks,
)
from humanoid_skill_lab.exploration.demonstration import write_demonstration_manifest
from humanoid_skill_lab.exploration.demonstration_providers import retrieve_local_demonstration
from humanoid_skill_lab.provenance import canonical_hash
from humanoid_skill_lab.skills.protocol import (
    Assessment,
    SkillAdapter,
    composite_contract,
    dex3_contract,
    export_skill_package,
    load_package,
    navigation_contract,
    register_adapter,
    run,
)
from humanoid_skill_lab.types import BeliefState, Pose, Truth


class MultiSkillHost:
    def __init__(self, *, root_xy=(0.0, 0.0), object_pos=(0.5, 0.0, 0.75), precondition=Truth.TRUE, success=Truth.TRUE):
        self.provider = self
        self.t = 0.0
        self.root_xy = list(root_xy)
        self.object_pos = list(object_pos)
        self.precondition = precondition
        self.success = success
        self.stopped = False
        self.cancel_at = float("inf")
        self.checked_conditions = []
        self.assessed_calls = []
        self.nav_calls = []
        self.dex3_calls = []
        self.custom_calls = []
        self.route_blocked = False

    def now(self):
        return self.t

    def observe(self):
        poses = {
            "robot_root": Pose(np.array([self.root_xy[0], self.root_xy[1], 0.76]), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "proprioception"),
            "apple": Pose(np.array(self.object_pos), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "camera"),
            "orange": Pose(np.array(self.object_pos), np.array([1.0, 0.0, 0.0, 0.0]), "world", self.t, "camera"),
        }
        return BeliefState(self.t, poses, {})

    def check(self, condition, belief):
        self.checked_conditions.append(condition)
        return self.precondition

    def cancelled(self):
        return self.t >= self.cancel_at

    def advance(self):
        self.t += 0.1

    def plan_navigation(self, inputs, program):
        if self.route_blocked:
            return None
        return [list(self.root_xy), list(inputs["goal_xy"])]

    def execute_navigation(self, route, program, inputs):
        self.nav_calls.append((route, program["planner"], inputs))
        self.root_xy = list(route[-1])
        self.t += 2.0
        return "completed"

    def execute_dex3(self, program, inputs):
        self.dex3_calls.append((program["version"], inputs))
        self.t += 5.0
        return "completed"

    def assess(self, criterion, finish_config=None):
        self.assessed_calls.append((criterion, finish_config))
        return Assessment(self.success, {"criterion": criterion}, ["metrics.json"])

    def stop(self):
        self.stopped = True


def _sample_dex3_program():
    return {
        "version": 2,
        "pick": {
            "forward_offset_m": 0.11,
            "height_offset_m": 0.06,
            "lateral_offset_m": 0.0,
            "lift_m": 0.18,
            "contact_retry": {"setback_delta_m": 0.02, "height_delta_m": -0.01},
        },
        "place": {"release_clearance_m": 0.025, "lateral_adjustment_m": 0.0, "carry_seconds": 3.0},
    }


def _sample_nav_program():
    return {
        "name": "navigate_corridor",
        "version": 1,
        "planner": "astar_grid",
        "max_speed_m_s": 0.22,
        "goal_tolerance_m": 0.15,
        "clearance_radius_m": 0.32,
    }


def test_protocol_v2_situation_robustness_envelopes_and_finish_modes(tmp_path):
    pkg = tmp_path / "dex3_pkg"
    program = _sample_dex3_program()
    contract = dex3_contract(
        program,
        name="dex3_tabletop",
        description="Parameterized Dex3 tabletop pick/place",
        validation={"status": "validated", "evidence": ["summary.json"]},
        allowed_objects=["apple", "orange", "carton"],
        allowed_destinations=["tray", "tray2"],
    )
    export_skill_package(pkg, contract, program)

    # 1. Dynamic object + destination + finish_config + within-envelope start/object offsets succeed.
    host = MultiSkillHost(root_xy=(0.0, 0.0), object_pos=(0.55, 0.0, 0.75))
    res = run(
        host,
        {
            "object": "orange",
            "destination": "tray2",
            "start_offset_se2": [0.05, -0.04, 0.12],
            "object_offset_xy": [0.04, -0.03],
            "finish_config": {"mode": "hold", "min_lift_m": 0.075, "hold_s": 0.75},
        },
        package=pkg,
    )
    assert res.status == "success"
    assert "visible(orange)" in host.checked_conditions
    assert host.assessed_calls[-1] == ("dex3_hold", {"mode": "hold", "min_lift_m": 0.075, "hold_s": 0.75})

    # 2. Out-of-envelope robot start offset refuses cleanly before executing motion.
    host2 = MultiSkillHost()
    res_bad_start = run(
        host2,
        {"object": "apple", "destination": "tray", "start_offset_se2": [0.50, 0.0, 0.0]},
        package=pkg,
    )
    assert res_bad_start.status == "situation_out_of_envelope"
    assert "start_xy_offset_exceeded" in res_bad_start.reason
    assert host2.dex3_calls == [] and host2.stopped

    # 3. Object beyond reach envelope refuses cleanly before motion.
    host3 = MultiSkillHost(root_xy=(0.0, 0.0), object_pos=(1.50, 0.0, 0.75))
    res_far = run(host3, {"object": "apple", "destination": "tray"}, package=pkg)
    assert res_far.status == "situation_out_of_envelope"
    assert "object_beyond_reach" in res_far.reason
    assert host3.dex3_calls == []

    # 4. Unsupported finish mode raises before motion.
    with pytest.raises(ValueError, match="Finish mode"):
        run(host, {"object": "apple", "finish_config": {"mode": "throw_into_bin"}}, package=pkg)


def test_protocol_v2_navigation_composite_and_custom_extension(tmp_path):
    nav_pkg = tmp_path / "nav_skill"
    nav_prog = _sample_nav_program()
    export_skill_package(
        nav_pkg,
        navigation_contract(
            nav_prog,
            name="navigate_corridor",
            description="Map-conditioned humanoid corridor navigation",
            validation={"status": "validated", "evidence": []},
        ),
        nav_prog,
    )
    dex_pkg = tmp_path / "dex_skill"
    dex_prog = _sample_dex3_program()
    export_skill_package(
        dex_pkg,
        dex3_contract(
            dex_prog,
            name="dex3_tabletop",
            description="Dex3 manipulation",
            validation={"status": "validated", "evidence": []},
            allowed_objects=["apple", "orange"],
            allowed_destinations=["tray"],
        ),
        dex_prog,
    )

    # Navigation skill succeeds and blocks when route is obstructed.
    host = MultiSkillHost()
    nav_res = run(host, {"goal_xy": [2.0, 1.5]}, package=nav_pkg)
    assert nav_res.status == "success"
    assert host.root_xy == [2.0, 1.5]

    host.route_blocked = True
    blocked = run(host, {"goal_xy": [2.0, 1.5]}, package=nav_pkg)
    assert blocked.status == "precondition_unmet" and blocked.reason == "navigation_route_blocked"

    # Composite skill chains navigation -> dex3_manipulation seamlessly.
    comp_pkg = tmp_path / "nav_and_pick"
    comp_prog = {
        "name": "nav_and_place",
        "version": 1,
        "steps": [
            {"package": "../nav_skill", "input_map": {"goal_xy": "$goal_xy"}},
            {"package": "../dex_skill", "input_map": {"object": "$object", "destination": "$destination"}},
        ],
    }
    export_skill_package(
        comp_pkg,
        composite_contract(
            comp_prog,
            name="nav_and_place",
            version=1,
            description="Navigate to desk then pick and place object",
            inputs={
                "goal_xy": {"type": "pose_xy"},
                "object": {"type": "binding", "enum": ["apple", "orange"]},
                "destination": {"type": "binding", "enum": ["tray"]},
            },
            validation={"status": "validated", "evidence": []},
        ),
        comp_prog,
    )
    host_comp = MultiSkillHost(root_xy=(0.0, 0.0), object_pos=(1.5, 1.0, 0.75))
    comp_res = run(host_comp, {"goal_xy": [1.0, 1.0], "object": "apple", "destination": "tray"}, package=comp_pkg)
    assert comp_res.status == "success"
    assert len(host_comp.nav_calls) == 1 and len(host_comp.dex3_calls) == 1

    # Registering a brand-new external skill family requires zero changes to protocol.py.
    def _val_drawer(prog, contract):
        assert "pull_distance_m" in prog
        return prog

    def _exec_drawer(ctx, contract, prog, inputs, make_result):
        ctx.custom_calls.append((prog["pull_distance_m"], inputs))
        ctx.t += 1.0
        a = ctx.assess(contract["success_criterion"])
        return make_result("success" if a.success == Truth.TRUE else "failure", "ok", assessment=a)

    register_adapter(SkillAdapter("articulated_drawer_skill", _val_drawer, _exec_drawer))
    drawer_pkg = tmp_path / "drawer_skill"
    drawer_prog = {"version": 1, "pull_distance_m": 0.25}
    drawer_contract = {
        "protocol_version": "2.0",
        "name": "open_drawer",
        "skill_version": 1,
        "description": "Custom articulated drawer opening skill",
        "implementation": {
            "kind": "articulated_drawer_skill",
            "path": "skill.json",
            "schema_version": 1,
            "sha256": canonical_hash(drawer_prog),
        },
        "inputs": {"drawer": {"type": "binding"}},
        "coordinates": {"pose_frame": "world", "offset_frame": "workcell", "length": "m", "time": "s", "quaternion": "wxyz"},
        "requirements": ["Dex3"],
        "preconditions": ["robot_ready"],
        "execution": {"entrypoint": "humanoid_skill_lab.skills.protocol:run", "timeout_s": 20.0},
        "success_criterion": "drawer_open",
        "declared_effects": ["drawer_open({drawer})"],
        "validation": {"status": "experimental", "evidence": []},
    }
    export_skill_package(drawer_pkg, drawer_contract, drawer_prog)
    drawer_res = run(host_comp, {"drawer": "top_desk_drawer"}, package=drawer_pkg)
    assert drawer_res.status == "success"
    assert host_comp.custom_calls == [(0.25, {"drawer": "top_desk_drawer"})]


def test_demo_retrieval_llm_task_generation_and_package_export(tmp_path, monkeypatch):
    # Create a mock local demonstration library and verify retrieval + provenance preservation.
    img = tmp_path / "src_frame.png"
    Image.new("RGB", (64, 48), (120, 180, 90)).save(img)
    lib_dir = tmp_path / "demo_lib" / "pick_apple_demo"
    write_demonstration_manifest(
        lib_dir,
        kind="generated_video",
        task="Pick red apple from office desk and place into cyan tray",
        scene="Captured office desk",
        source="wan2.6-i2v",
        frames=[img, img, img],
        provenance={"test": True},
    )
    retrieved_manifest = retrieve_local_demonstration(
        "place the red apple into the cyan tray", [tmp_path / "demo_lib"], tmp_path / "retrieved"
    )
    assert retrieved_manifest.is_file()
    loaded = json.loads(retrieved_manifest.read_text())
    assert loaded["kind"] == "generated_video" and len(loaded["frames"]) == 3

    # Verify LLM task generator screens free-form output and falls back cleanly via bounded select.
    monkeypatch.setattr(
        "humanoid_skill_lab.exploration.demo_harness._run_vlm_json",
        lambda *a, **k: (
            {
                "tasks": [
                    {
                        "id": "t1",
                        "instruction": "Pick the orange fruit and place it inside the cyan tray.",
                        "task_type": "pick_place",
                        "objects": ["orange"],
                        "destinations": ["tray"],
                    },
                    {
                        "id": "t_bad",
                        "instruction": "Fly to the moon",
                        "task_type": "fly",
                        "objects": ["rocket"],
                    },
                ]
            },
            "openai_api",
        ),
    )
    monkeypatch.setattr(
        "humanoid_skill_lab.exploration.demo_harness._run_vlm_select",
        lambda prompt, ctx, imgs, out, alts, **kw: (alts[0], "openai_api"),
    )
    generated = generate_llm_tasks(
        "office", ["apple", "banana", "orange", "can", "carton"], ["tray", "tray2"], tmp_path / "gen", count=3
    )
    assert len(generated["tasks"]) == 3
    assert generated["free_form_accepted"] == 1 and generated["constrained_selected"] == 2
    assert all(t["task_type"] in {"pick", "pick_place", "ordered_sort", "navigate_and_place"} for t in generated["tasks"])

    # Verify cue extraction & Protocol v2.0 skill package export with demo provenance.
    demo_record = {**loaded, "image_paths": [str((retrieved_manifest.parent / f["path"]).resolve()) for f in loaded["frames"]]}
    cues = extract_demonstration_cues(demo_record, "place apple on tray", tmp_path / "cues")
    assert cues["usage"] == "advisory_only" and "cues" in cues

    exported = export_improved_dex3_package(
        tmp_path / "exported_dex3_v2",
        _sample_dex3_program(),
        name="dex3_tabletop_v2",
        description="Demo-guided Dex3 skill",
        validation_summary={"status": "validated", "evidence": ["summary.json"]},
        allowed_objects=["apple", "orange"],
        allowed_destinations=["tray"],
        demo_records=[demo_record],
    )
    contract, prog = load_package(exported)
    assert contract["protocol_version"] == "2.0"
    assert contract["demonstration_provenance"][0]["usage"] == "advisory_only"
    assert prog["version"] == 2


def test_generated_tasks_respect_scene_catalog_without_trays(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "humanoid_skill_lab.exploration.demo_harness._run_vlm_json",
        lambda *args, **kwargs: ({
            "tasks": [
                {"task_type": [], "objects": ["banana"], "instruction": "Pick the banana."},
                {"task_type": "pick", "objects": ["banana"], "instruction": "Pick the banana.",
                 "finish_mode": "place_in_region"},
                {"task_type": "pick_place", "objects": ["banana"], "instruction": "Place the banana."},
            ],
        }, "openai_api"),
    )

    def select(prompt, context, images, output, alternatives, **kwargs):
        assert [task["objects"] for task in alternatives] == [["banana"]]
        assert alternatives[0]["destinations"] == []
        return alternatives[0], "openai_api"

    monkeypatch.setattr("humanoid_skill_lab.exploration.demo_harness._run_vlm_select", select)
    generated = generate_llm_tasks("office", iter(["banana"]), [], tmp_path, count=3)
    assert generated["free_form_accepted"] == 0
    assert generated["constrained_selected"] == 1
    assert [task["task_type"] for task in generated["tasks"]] == ["pick"]
