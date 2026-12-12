# Robot Skill Protocol v1

Status: project-local protocol 1.0, not an external robotics standard.

A robot skill is a versioned, reusable behavior with explicit inputs, observation
requirements, execution logic, termination conditions and measured outcomes.
The protocol separates that contract from its implementation. The current adapter
executes bounded JSON stage programs; Python controllers or learned policies may
use future adapters with the same outcome semantics. They are not supported by
the current adapter merely by changing a metadata field.

## Package contract

Each package contains `skill.contract.json`, its implementation, documentation,
and validation evidence. JSON was chosen to use the existing registry and export
tools without adding another serialization format. `skill.json` remains the
existing executable stage program; it is not the package contract.

Required contract fields:

| Field | Meaning |
| --- | --- |
| `protocol_version` | Exact supported interface version, currently `1.0` |
| `name`, `skill_version`, `description` | Behavior identity and purpose |
| `implementation` | Adapter kind, package-relative path and canonical program SHA-256 |
| `inputs` | Typed bindings and restrictions; current adapter requires fixed `const` bindings |
| `coordinates` | Pose and offset frames, units and quaternion convention |
| `requirements` | Robot, controller, sensing and environment assumptions |
| `preconditions` | Host checks using true / false / unknown |
| `execution` | Entry point and positive finite simulation deadline, at most 240 seconds |
| `success_criterion` | Named host-owned assessment combining goal and execution constraints |
| `declared_effects` | Intended effects, not established symbolic facts |
| `validation` | Status, tested scope, acquisition type, evidence paths and evaluation results |

The loader checks version, implementation kind, path containment, program schema,
identity, digest and deadline. This is a trusted local package format, not a
complete validator for arbitrary untrusted metadata or executable Python.

`implementation.schema_version` versions the executable stage format separately
from the protocol and behavior version. Missing means legacy version 1. Version 2
adds bounded pose snapshots, goal-frame offsets, waypoint bindings, observation
guards and upright root-yaw references, with up to 32 stages/64 transitions and
the same 240-second worst-case bound. Unsupported payload versions are rejected
before execution. This separation lets the implementation evolve while callers
keep the same protocol interface.

## Scene independence for every skill

This requirement applies to every skill and every component acting on its
behalf, including experimental controllers, learned policies, prompts,
fallbacks and recovery. Given identical task intent, onboard observations,
calibration and control history, changing the fixture name or asset path
must have no effect on the commands, stopping rules or scoring thresholds.
A change motivated by one failed trial must apply to all scenes in the next
version. Never dispatch to a per-scene configuration or infer a scene label
to select a grasp, gait, timing profile or route.

A skill version must use the same executable behavior, parameters, recovery,
and success criteria across scenes. Skill inputs may express intent, target
identity, and user-specified goals. Perception, planning, and control must resolve
geometry, clearance, and motion from permitted onboard observations and calibration.
Scene identifiers, reconstructed geometry, authored routes, and simulator state
belong to fixture setup and independent evaluation. They must never enter inference,
directly or through derived features or configurations.

Use only current head RGB-D, calibrated camera and robot kinematics,
encoder readings, timing and explicit task intent. Rebuild clearance on
each observation. Discard old maps and object locations, subject only to
the bounded final-grasp exception in [AGENTS.md](../AGENTS.md). When mobile
endpoints are omitted, choose them deterministically from observed free
space. Check the swept robot and payload footprints and both manipulation
endpoints. If no candidate passes, return `no_feasible_corridor` before
moving. A safe refusal counts separately from a completed task.

Compare revisions on matched development trials with unchanged physical
criteria. Freeze code, prompts and parameters before transfer testing.
For ground pickup, bimanual carry and handoff, include Coastal, Urban and
at least one additional reconstructed scene in the same frozen evaluation.
Report failures and unsupported cases alongside successes. A pass in one
scene gives no guarantee of success in unseen environments.

Vary object instances and layouts independently where possible. Include
hidden-target or blocked-route controls as applicable. Record the exact
version, evaluated scope and first failed phase. Promote only the scope that
passes the independent physical criteria. A balance stop ends the attempt.
Report it separately from recovery to stable standing.

## Execution interface

The executable adapter and typed host interface are in
[`protocol.py`](../humanoid_skill_lab/skills/protocol.py).

```python
from humanoid_skill_lab.skills.protocol import run

result = run(
    ctx,
    {"object": "object", "target": "target"},
    package="skill_library/push_camera_20261124",
)
```

`ctx` is supplied by the embedding host, not created by this call. It provides:

| Member | Host responsibility |
| --- | --- |
| `provider` | Existing motion reference provider used by the stage runtime |
| `now()` | Finite monotonic simulation time in seconds |
| `observe()` | Timestamped `BeliefState`, refreshed from permitted observations |
| `check(condition, belief)` | `Truth.TRUE`, `FALSE` or `UNKNOWN`; unknown never permits entry |
| `advance()` | One bounded simulation tick that advances the clock |
| `cancelled()` | Cancellation flag checked before entry and every tick |
| `assess(criterion)` | Independent `Assessment` with tri-state success, measurements and evidence paths |
| `stop()` | Clear pending motion and establish a host-appropriate stable hold on every exit |

Each check must reject stale/future observations. For this push package,
`fresh_pose(object)` and `fresh_pose(target)` require world-frame camera poses
no older than 0.25 seconds. `visible(object)` requires a fresh true predicate.
`benchmark_setup_valid` must check the controlled tabletop setup, object geometry,
target availability, permitted motion envelope and readiness of the right hand.
It must return unknown if those facts cannot be established. A new host must
implement these checks explicitly rather than treating unknown names as true.

An active-perception implementation may begin without object visibility when its
guarded observation stages acquire fresh poses before hand motion. Such a package
requires `robot_ready`, `collision_free_start` and `benchmark_setup_valid` at entry
instead of an initial visibility requirement. This permits bounded body scanning;
it does not permit a blind hand motion. The concrete program and its observation
policy must be reviewed together; metadata alone does not prove that property.

`benchmark_push_and_retreat` must include the benchmark's object-region, hand
retreat, stability and forbidden-contact constraints, using independent task
measurements. Unsupported or unavailable assessment yields unknown, never success.
Evaluation-only ground truth may measure success but must not become agent input.
`benchmark_ordered_push_and_retreat` additionally requires every declared waypoint
in order for at least 0.2 seconds in the same continuous episode, followed by the
final hold. Reaching only the final region cannot establish composition success.

Results have `status`, `reason`, `measurements`, `evidence`, and runtime `events`.
Statuses are `success`, `failure`, `precondition_unmet`, `timeout`, `cancelled`.
Finishing all stages is only execution completion; success requires an affirmative
host assessment. Invalid inputs/packages raise before motion. Host errors propagate
after `stop()` instead of becoming task successes. Host calls must return promptly;
the adapter cannot interrupt a blocked simulator call.

The existing `humanoid-lab run --skill .../skill.json` command remains the legacy
benchmark runner. It does not invoke this package adapter. The new adapter is an
embedding API; wiring a simulator host to it is separate from packaging a skill.

## Evidence and evolution

1. Create a candidate revision without overwriting the selected package.
2. Revise the implementation and its contract together; increment the skill version
   for behavior changes and regenerate the digest. Keep protocol version separate.
3. Validate on development episodes against the current selected baseline.
4. Promote only under a recorded acceptance policy. Preserve rejected candidates.
5. Freeze the selected program before held-out evaluation. Do not tune on those runs.
6. Export the selected pair, contract and evidence together using
   `scripts/save_explored_skill.py`.

Packaging is not evidence of improved behavior. Statuses such as
`unvalidated_baseline` and `validation_selected` retain their existing meanings.
A future `verified` designation requires an explicit acceptance policy, its version,
test conditions and supporting runs; this protocol supplies no automatic promotion.
Intended symbolic effects remain candidate rules until separately validated.

The migrated push skill retains the original program, version, evidence and
selection status: parameter refinement, 1/2 held-out successes, and unvalidated
symbolic rules. Its fixed object/target bindings and tabletop assumptions do not
establish general object manipulation or reconstructed-scene transfer.

## Difference from agent skills and why use both

| | Agent skill (`SKILL.md`) | Robot skill package |
| --- | --- | --- |
| Consumer | Coding/reasoning agent | Execution host and evaluator |
| Content | Instructions, workflow and supporting tools | Behavior contract, implementation and evidence |
| Execution | Agent interprets instructions and selects actions | Host invokes a bounded implementation |
| Outcome | Completion judged according to the workflow | Structured status and independent measurements |
| Example | Reconstruct a captured scene; develop and validate robot skills | Push a particular object into a target region |

Agent skills can teach an agent to discover, invoke and improve robot packages.
The package protocol gives those behaviors stable interfaces, explicit assumptions,
compatible failure reporting and traceable evidence. It lets us replace the JSON
implementation later without changing every caller, and prevents successful file
export or completed motion from being mistaken for demonstrated task capability.
It does not itself improve the controller or guarantee successful manipulation.

## Required coverage tracking

Every generalization claim must reference a coverage report for the exact program
digest, evaluator version, simulator/controller assets, scene identities and
dataset split. Record attempted, executed, blocked and successful episodes
separately. A blocked layout is not a successful skill refusal or a physics run.

Coverage dimensions must distinguish:

- Global translation/rotation of the whole robot/workcell arrangement.
- Independent robot start translation and heading with the workcell fixed.
- Object/goal positions and goal directions relative to the robot and each other.
- Object geometry, orientation, mass, friction and distractor placement.
- Observation mode, occlusion, pose age and sensing/localization assumptions.
- Ordered task horizon and intermediate goal completion in continuous physics.
- Authored workcells, placements inside the same reconstructed room, and genuinely
  different source captures. These are different kinds of scene variation.

Report failures and untested dimensions alongside successes. Training/selection
uses development and validation only. Freeze before evaluating held-out starts,
props and scenes; test results cannot silently become proposal feedback.
`scripts/report_skill_coverage.py` aggregates this evidence without changing any
skill's status. Coverage is not automatically a verification policy.

The extended stage runtime supports explicit camera pose snapshots with original
timestamps and source labels. Only snapshot aliases may use a declared memory age
up to 30 seconds; live pose freshness remains 0.25 seconds. A snapshot is a past
estimate, not current visibility. Goal-aligned offsets use the observed direction
between two named poses, independently of the robot's start heading. These are
representation candidates whose practical suitability must be measured.

## Adaptive stage programs

Stage payload schema version 3 adds an allowlisted adaptive action. A skill
package carries its versioned program, declared inputs, deadline, assessment
criterion and evidence under the existing protocol envelope. The host supplies
timestamped world-frame root proprioception, camera poses and bounded movement
commands. Runtime decisions and their targets are saved in the episode event log.

The tabletop pilot uses `adapt_push_stance` to estimate the planned push
endpoint from fresh object and goal poses and compare it with a nominal wrist
endpoint relative to the measured root. Within the deadband it holds position.
Otherwise it sends one pelvis reference with bounded gain and an episode-frame
target limited to 6 cm backward, 3 cm forward and 5.5 cm laterally. The skill
then checks visibility and captures new poses before sending hand commands.
The reach estimate is a heuristic for this workcell. It has no IK or swept
collision check. MuJoCo contacts and the independent task evaluator determine
whether a trial succeeded.

Ordered programs may bind the stance action to the current intermediate marker
and specify a nominal forward stance up to 20 cm. Each phase re-acquires the
object and its own marker. The independent evaluator checks ordered region holds
in continuous physics. Schema validation permits up to 40 stages and retains
the 64-transition and 240-second worst-case bounds.

The non-manipulation `orient_to_pose` action uses fresh camera and root
measurements to point the pelvis toward a declared landmark, with a bounded
episode-relative yaw. Its probe checks heading error against the simulator
landmark and monitors horizontal drift, falls and forbidden contacts.

The `navigate_waypoint` primitive accepts episode-relative XY waypoints on a
route screened by the host. The runtime limits reference speed to 0.22 m/s.
The MuJoCo probe checks each independent waypoint in order, a one-second
terminal hold within 15 cm, and contact, fall and timeout outcomes. The
navigation sweep obtains its short routes from reconstructed collision
geometry and nearby observed floor points. A scene without a clear route
is recorded as blocked before rollout. The experiment uses the simulator's
scene map and initial pose, so the results cover map-conditioned navigation.

Exploration can propose changes to the stance parameters and the surrounding
stage program through the existing validated proposal interface. The pilot's
reproducible parameter search ranks candidates on development rollouts, checks
the selected revision against the current skill on paired validation layouts,
and freezes its hash before testing on new layouts. The existing registry
promotes a revision only after a strict success gain with no lost baseline
successes, candidate falls, forbidden contacts or timeouts on validation.
The pilot also tests rejected candidates to measure their behavior on the
frozen diagnostic comparison.

Pass `--synthetic-demonstration PATH` to `explore` to include a storyboard
image or the first and last frames of a generated video in the proposal
prompt. The run records the source hash and labels the frames as advisory.
Promotion still depends on the paired simulation results.

```bash
.venv-skill-lab/bin/python scripts/evaluate_hybrid_skill.py \
  --output outputs/hybrid_reconstructed_20261126/selection
```

Development, validation and frozen testing default to screened workcells in
three different reconstructed captures. The archived authored-tabletop results
can be replayed with `--authored-reference`.
