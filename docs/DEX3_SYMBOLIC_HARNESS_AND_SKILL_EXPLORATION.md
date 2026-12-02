# Dex3 symbolic execution and skill exploration

The Dex3 system has two loops. The execution harness runs a structured task with validated, versioned skills in one continuous MuJoCo Warp episode. The exploration loop uses results from separate episodes to propose and test skill revisions. A revised skill enters the execution harness after independent effect and precondition checks bind the rules to its action hash.

```mermaid
flowchart LR
    A["Scene and task request"] --> B["Structured task and feasibility screen"]
    B --> C["Grounded planner and checked execution"]
    C --> D["RGB-D guided Dex3 control in Warp"]
    D --> E["Independent physical measurements"]
    E --> C
    E --> F["Development feedback"]
    F --> G["LVLM proposes bounded action parameters"]
    G --> H["Paired development trials"]
    H --> I["Independent validation and contrastive trials"]
    I --> J["Versioned program and rules"]
    J --> C
    J --> K["Frozen held-out evaluation"]
```

## Symbolic execution harness

1. **Generate and screen the task.** A task contains `instruction`, `goals` and `ordered_goals`. The generator gives Qwen the scene vocabulary and validated operators. It supports free-form proposals and a constrained choice over grounded task specifications. The screen checks goal consistency and reachability in the symbolic model. [Task generator](../scripts/generate_dex3_task.py) · [Task screen](../humanoid_skill_lab/symbolic/tasks.py)
2. **Bind skills to the scene.** The Dex3 adapter checks the rule snapshot digest and each rule's action hash. It grounds validated rules over the available cube and pad pairs. The planner searches for a route to each ordered milestone and then the terminal goal. It distinguishes observed truth, falsity and uncertainty. [Planner](../humanoid_skill_lab/symbolic/planner.py) · [Dex3 adapter](../humanoid_skill_lab/symbolic/dex3_execution.py)
3. **Dispatch and verify in one world.** Before dispatch, the harness rechecks each action's prerequisites. After dispatch, it checks the independent physical result and the observed add and delete effects. It stops at an unmet prerequisite, failed action, unverified effect or unverified goal and records the action trace. [Execution harness](../humanoid_skill_lab/symbolic/execution.py) · [Simulation host](../scripts/run_pick.py)

| Skill | Key prerequisite | Effect verified at runtime |
| --- | --- | --- |
| `pick` | Cube visible | Opposed-finger contact is maintained while the cube lifts. The right hand transitions to holding the cube. |
| `place` | Cube held and pad visible | The cube rests stably on the destination and the right hand is free. Cross-workcell placement also requires arrival at the destination workcell. |
| `carry` | Cube held | The base reaches the destination workcell and the grasp is maintained during movement. |

The policy localizes the cube and pad from head RGB-D. ScaleBFM tracks body and wrist references, and torque-limited finger control closes and opens the hand. The harness uses recent camera detections for visibility and simulator telemetry for contact, object motion, support, base arrival and safety checks. For example, the lift gate requires opposed contact and more than 7.5 cm of lift for 0.12 s. The terminal placement gate requires at least 0.75 s of stable support with the hand clear. The safety gate checks falls, finite telemetry and a 150 N limit on unintended contact. [RGB-D localization](../humanoid_skill_lab/perception/dex3_workcell.py) · [Independent evaluator](../humanoid_skill_lab/evaluation/dex3_transfer.py)

A transfer with a grasp checkpoint uses an explicit holding milestone. After confirming the grasp, the planner continues from the observed holding state in the same episode.

```json
{
  "instruction": "Confirm a secure grasp on the red cube, then place it on the cyan pad.",
  "ordered_goals": [["holding(right,cube)"]],
  "goals": ["object_in_region(cube,pad)"]
}
```

## Skill improvement in exploration

1. **Start with a baseline and a task.** Acquisition can begin with an empty program. Revision can start from a frozen program and run it on a new development split. The episodic feedback includes the first failed gate, contact links, wrist error, safety outcome and camera images.
2. **Propose a bounded change.** The local Qwen vision-language model scores candidate action parameters from real trial feedback and optional demonstration frames. Retrieved videos and generated keyframes can inform the choice. The program schema bounds wrist offsets, lift height, placement clearance and timing.
3. **Test the candidate.** The independent evaluator measures every candidate under the same physical gates. Compare complete-task success and stage progress on matched layouts. Keep the baseline available for a paired check on fresh configurations.
4. **Validate and bind the rule.** The Dex3 workflow uses independent positive trials and matched negative controls such as hidden markers or an empty grasp. A rule becomes eligible for planning when the evidence supports its effects and distinguishes its prerequisites. The rule records the exact action hash and version.
5. **Freeze and evaluate.** Save code, controller weights, model identity, program, rules, scene assets and task configurations before held-out evaluation. Record the denominator, success, first failed stage and safety for every case. A held-out result stays part of that evaluation record. [Acquisition implementation](../scripts/acquire_dex3_transfer.py) · [Recheck](../scripts/recheck_dex3_reference.py) · [Versioned program schema](../humanoid_skill_lab/skills/dex3_transfer.py) · [Rule validation](../humanoid_skill_lab/symbolic/knowledge.py) · [Frozen benchmark](../scripts/benchmark_dex3_transfer.py)

## Results and scope

A development failure exposed corrupted cube heights when the hand occluded the cube. The perception revision checks the visible top surface against the workcell geometry and takes the median of recent valid fits. That revision improved complete symbolic dispatch from **1/3 to 3/3 on matched development layouts** and passed the four reference task families. [Implementation and acceptance record](../reports/gaussian_manipulation_status.md)

The frozen Round 2 program then completed **24/40** single-object transfers across five scenes. Thirteen first failures occurred at lift and three at carry. All 40 passed the simulator safety checks. The held-out results motivated a new wrist-offset exploration round on separate development configurations. [Frozen same-task report](../results/dex3/same_task_40/report.md) · [Wrist-offset exploration evidence](../results/dex3/lift_exploration/development.json)

| Development program | Wrist setback / height | Lift gate | Complete transfer |
| --- | ---: | ---: | ---: |
| Frozen baseline | 100 / 70 mm | 1/3 | 1/3 |
| Candidate 1 | 100 / 58 mm | 0/3 | 0/3 |
| Candidate 2 | 115 / 68 mm | 1/3 | 1/3 |
| Candidate 3 | 135 / 73 mm | 1/3 | 1/3 |
| Candidate 4 | 120 / 60 mm | 2/3 | 1/3 |

Candidate 4 advanced to a paired check on four fresh configurations. It passed the lift gate in **3/4**, compared with **2/4** for the baseline. Both completed **2/4** transfers, and all eight confirmation trials passed the safety gate. The candidate gained successes in Urban and Freiburg desk while losing the baseline successes in Coastal and Freiburg office. The frozen baseline remains the validated program. [Paired confirmation results](../results/dex3/lift_exploration/summary_followup.json) · [Trial results and model proposals](../results/dex3/lift_exploration/)

## Implemented contact guided grasp recovery

The fixed pickup clock can complete even after the cube slips. In the frozen 40-trial benchmark, 15 of the 16 failed transfers lacked opposing contact at the lift-to-carry boundary. The new version checks for six consecutive contact samples before advancing. If that check fails, it opens the hand, relocalizes the cube with RGB-D and attempts one revised approach in the same episode. The program bounds the retry offsets, and the symbolic dispatcher waits for its physical outcome before executing place.

Failure-focused repeats improved from 2/6 to 6/6 complete transfers. On eight fresh paired layouts, complete transfers improved from 3/8 to 7/8. All trials passed the simulator safety checks. The recovered grasps used a 20 mm increase in wrist setback and a 10 mm reduction in wrist height. The retry takes an additional 15 simulated seconds. One fresh trial recovered lift and carry and missed the release tolerance by about 0.45 mm.

The revised pick and place rules passed independent and contrastive revalidation. A structured trial exercised the retry and verified the final goal. The simulator supplies the opposing-contact signal. A physical robot would require a corresponding tactile or joint-effort measurement. [Recovery implementation](../scripts/run_pick.py) · [Recovery evidence and validation](../results/dex3/contact_recovery/report.md)

Across the original 40 configurations, the archived baseline completed 24 transfers and the recovery replay completed 37. All 40 recovery trials passed lift and the simulator safety checks. This replay revisited the six diagnostic layouts. The separate eight-layout comparison provides the fresh paired check. [Matched replay](../results/dex3/contact_recovery/repeat40/metrics.json)
