"""Generate and screen a grounded task from frozen Dex3 operators."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from humanoid_skill_lab.exploration.local_vision import predict, select
from humanoid_skill_lab.provenance import canonical_hash, digest
from humanoid_skill_lab.skills.dex3_transfer import check_program
from humanoid_skill_lab.symbolic.dex3_execution import transfer_operators
from humanoid_skill_lab.symbolic.tasks import screen_task
from humanoid_skill_lab.types import Truth


def instruction_complete(text, keywords, family, first, protected):
    if not isinstance(text, str) or not 4 <= len(text.strip()) <= 400:
        return False
    text = text.casefold()
    if any(word not in text for word in keywords):
        return False
    if family == "ordered_stow":
        earlier, later = ("red", "blue") if first == "cube" else ("blue", "red")
        if text.find(earlier) >= text.find(later) or not any(word in text for word in ("then", "next", "follow")):
            return False
    if family == "cross_workcell" and not (any(word in text for word in ("table", "workcell"))
                                            and any(word in text for word in ("other", "second", "across"))):
        return False
    if protected and not any(word in text for word in ("leave", "keep", "untouched", "unchanged")):
        return False
    return True


def task_choices(goals, milestones, family, protected):
    colors = {"object_in_region(cube,pad)": ("red", "cyan"),
              "object_in_region(cube2,pad2)": ("blue", "yellow")}
    first = milestones[0] if milestones else []
    ordered = first + [goal for goal in goals if goal not in first]
    options = []
    for verb in ("Place", "Put", "Move"):
        clauses = []
        for goal in ordered:
            cube, pad = colors[goal]
            destination = f"the {pad} pad"
            if family == "cross_workcell":
                destination += " on the other worktable"
            clauses.append(f"{verb} the {cube} cube on {destination}")
        if milestones:
            instruction = "First, " + clauses[0].lower() + ", then " + clauses[1].lower() + "."
        else:
            instruction = " and ".join([clauses[0], *[clause.lower() for clause in clauses[1:]]]) + "."
        if protected:
            color = "red" if protected[0] == "cube" else "blue"
            instruction += f" Leave the {color} cube unchanged."
        options.append({"instruction": instruction, "goals": goals, "ordered_goals": milestones})
    return options


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", required=True, type=Path)
    parser.add_argument("--program", required=True, type=Path)
    parser.add_argument("--knowledge", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--family", choices=("transfer", "sort", "ordered_stow", "cross_workcell"), default="transfer")
    parser.add_argument("--first", choices=("cube", "cube2"), default="cube")
    parser.add_argument("--goal-object", choices=("cube", "cube2"))
    args = parser.parse_args()
    program = check_program(json.loads(args.program.read_text()))
    knowledge = json.loads(args.knowledge.read_text())
    second = args.family in ("sort", "ordered_stow")
    pairs = (("cube", "pad"), ("cube2", "pad2")) if second else (("cube", "pad"),)
    cross = args.family == "cross_workcell"
    operators = transfer_operators(knowledge, program, pairs, cross_workcell=cross)
    region_goals = sorted({atom for operator in operators for atom in operator.add
                           if atom.startswith("object_in_region(")})
    if args.goal_object:
        if args.family != "sort":
            parser.error("A single-object sorting goal requires the two-object layout")
        region_goals = [goal for goal in region_goals if goal.startswith(f"object_in_region({args.goal_object},")]
    if not region_goals:
        parser.error("A validated placement operator is required")
    initial = {atom: Truth.TRUE for atom in ("visible(cube)", "visible(pad)", "hand_free(right)")}
    if second:
        initial.update({"visible(cube2)": Truth.TRUE, "visible(pad2)": Truth.TRUE})
    if cross:
        initial.pop("visible(pad)")
        initial["robot_at(source)"] = Truth.TRUE
    workspace = {"cube": "small red cube on the worktable", "pad": "cyan destination"}
    if second:
        workspace.update(cube2="small blue cube", pad2="yellow destination")
    if cross:
        workspace["pad"] = "cyan destination on the other worktable, beyond the screened base corridor"
    milestones = [[next(goal for goal in region_goals if goal.startswith(f"object_in_region({args.first},"))]] if args.family == "ordered_stow" else []
    keywords = []
    for goal in region_goals:
        keywords.extend(("red", "cyan") if goal.startswith("object_in_region(cube,") else ("blue", "yellow"))
    protected = [item for item, _ in pairs if args.goal_object and item != args.goal_object]
    if protected:
        keywords.extend("red" if item == "cube" else "blue" for item in protected)
    context = {
        "scene": args.scene.parent.parent.name,
        "scene_manifest_sha256": digest(args.scene.parent / "manifest.json"),
        "family": args.family,
        "workspace": workspace,
        "eligible_goals": region_goals,
        "required_ordered_goals": milestones,
        "untouched_objects": protected,
        "required_instruction_words": keywords,
        "response_shape": {"instruction": "<your natural-language task>", "goals": region_goals,
                           "ordered_goals": milestones},
        "validated_operators": [{"skill": op.skill, "version": op.version,
                                 "preconditions": sorted(op.preconditions), "effects": sorted(op.add)}
                                for op in operators],
        "initial_declared_predicates": list(initial),
    }
    prompt = (
                   "Generate one manipulation task grounded in the supplied scene and validated operators. "
                   "Return JSON with exactly instruction, goals and ordered_goals. Include every eligible goal "
                   "in goals and copy required_ordered_goals into ordered_goals. Replace the placeholder in "
                   "response_shape with a brief request that reflects the scene's objects, destinations and "
                   "ordering. Include every required instruction word and mention each requested transfer. "
                   "For ordered stowing use 'then' between the two steps. Mention untouched objects when "
                   "requested. Output the completed response object by itself.")
    images = [args.image] if args.image else []
    attempt = args.output / "free_form"
    try:
        task = predict(args.model, prompt, context, images, attempt)
    except ValueError:
        task = None
    generation_method = "free_form"
    if task is not None:
        try:
            task = normalize_task(task, region_goals, milestones, args.output)
        except ValueError:
            task = None
    if task is None or not instruction_complete(task["instruction"], keywords, args.family, args.first, protected):
        generation_method = "constrained_choice"
        task = select(args.model,
                      "Choose a task for this scene that uses the validated operators and covers the requested goals.",
                      context, images, args.output / "constrained", task_choices(
                          region_goals, milestones, args.family, protected))
    assessment = screen_task(task, initial, operators)
    (args.output / "screen.json").write_text(json.dumps({
        **assessment, "task_sha256": canonical_hash(task), "knowledge_sha256": knowledge["sha256"],
        "scene_manifest_sha256": context["scene_manifest_sha256"],
        "generation_method": generation_method}, indent=2) + "\n")
    if assessment["status"] != "feasible":
        raise ValueError("The proposed task failed the symbolic screen")
    (args.output / "task.json").write_text(json.dumps(task, indent=2) + "\n")


def normalize_task(task, region_goals, milestones, output):
    if not isinstance(task, dict) or set(task) != {"instruction", "goals", "ordered_goals"}:
        raise ValueError("Task fields do not match the contract")
    raw_order = task["ordered_goals"]
    if not isinstance(raw_order, list):
        raise ValueError("Ordered goals must be a list")
    if not milestones and raw_order == ["pick(cube)", "place(cube,pad)"] and len(region_goals) == 1:
        task["ordered_goals"] = []
    elif raw_order and all(isinstance(goal, str) for goal in raw_order):
        task["ordered_goals"] = [raw_order] if not milestones else [[goal] for goal in raw_order]
    if task["ordered_goals"] and task["ordered_goals"][-1] == task["goals"]:
        task["ordered_goals"] = task["ordered_goals"][:-1]
    if task["ordered_goals"] != raw_order:
        (output / "normalization.json").write_text(json.dumps({
            "raw_order": raw_order, "ordered_goals": task["ordered_goals"],
            "reason": "Canonicalize milestone groups and omit action hints implied by the goal"}, indent=2) + "\n")
    if task["ordered_goals"] != milestones or sorted(task["goals"]) != region_goals:
        raise ValueError("Task goals do not cover the requested family")
    return task


if __name__ == "__main__":
    main()
