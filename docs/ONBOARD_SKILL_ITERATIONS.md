# Onboard-only skill iterations

## Acceptance status

| Check | Result |
| --- | --- |
| Skill-lab regression suite | 140 passed |
| Hidden-object manipulation control | Stopped before grasp with zero lift and zero release |
| Fixed-base in-place pick-and-place | Lift and hold observed. Both visible layouts still require a confirmed release and settled placement. |
| Free-standing in-place pick-and-place | Upright lift and hold observed in both visible layouts. Both still require confirmed release and settled placement. |
| Straight and off-axis navigation | The robot entered the arrival region in both layouts in separate trials. Neither layout has passed the settled arrival requirement. |
| Blocked navigation control | Passed with zero wall contact in the recent comparison runs. |

Each experiment uses the same controller configuration across its layouts.
The simulator independently scores contacts, falls, and final outcomes.

## Input boundary and stationary reach

- Inputs are the current head-camera RGB-D frame, frame timestamp, camera
  calibration, and joint encoder positions. The planner uses a robot-relative
  reference frame.
- The image estimator and stationary reach planner reject world-frame camera
  transforms and oracle poses. The reach planner requires a rigid camera mount
  attached to the robot in the calibrated kinematic model.
- The integration test replays identical observations after changing the
  hidden simulator root position. The commanded wrist target is identical.
  A second check injects a world-frame camera transform and verifies rejection.
- The legacy pick runner stops before motion because its controller requires
  simulator localization. The independent physical pick-and-place harness
  below evaluates contact, lift, and placement using onboard control.
- The legacy mobile runner stops before motion without an onboard corridor.
  The navigation harness below measures physical walking and settled
  arrival under onboard control, alongside an obstacle-stop control.

## Fixed-base Dex3 physical baseline

- Added `scripts/test_onboard_stationary_pick.py`. The arm uses the current
  head-camera RGB-D and joint encoders for damped kinematic updates. The pelvis
  is mounted to a fixture. The cube moves under contact physics.
- V1 ran all five phases. Maximum lift was 0 m, hold time was 0 s, and final
  placement error was 0.150 m.
- V2 added independent contact scoring and logged the reach tracking error.
  First failed gate was hand–object contact, with zero contact steps and
  0.0862 m last reach error. Lift, hold, and placement results were unchanged.
- Next iteration should reduce the persistent wrist error before changing
  finger closure or lift. The full humanoid test suite passed 107 tests.
- V3 integrated bounded joint commands and added damping estimated from
  successive encoder readings. Final reach error fell from 0.0862 m to
  0.0506 m and the evaluator recorded eight contact steps. The first failure
  moved to loss of RGB-D object detection during lift. Peak lift was 0.0422 m,
  hold was 0 s, and the final cube-to-marker error was 0.777 m. The cube
  moved substantially, so contact by itself did not establish a grasp.
- V4 added wrist orientation tracking, a descending approach, and a 0.65 s
  finger closure ramp. The rollout still lost the object during lift. It
  recorded seven contact steps, 0.0499 m peak lift, no hold time, and
  0.720 m placement error. Final reach error increased from 0.0506 m to
  0.1179 m, so V4 is an experiment and does not supersede V3. Measure
  wrist tracking per axis and joint saturation before choosing which
  orientation constraint to retain.
- V5 solved a bounded wrist pose in an independent kinematic state at each
  frame, then rate-limited the joint references. At the final reach update,
  measured error was 0.166 m, dominated by +0.165 m along base X. The
  kinematic solution's residual was 0.042 m with no arm joint within 2 mrad
  of its limit. This points to a physical tracking or collision constraint
  as well as a nonzero IK residual. There were ten contact steps, 0.0125 m
  peak lift, and no hold. The cube ended 0.0176 m from the marker after being
  displaced along the table. It failed at loss of the object in lift and
  does not count as placement or supersede V3.
- V6 instrumentation reproduced V5. The joint-reference rate limiter had
  zero final gap. Wrist yaw saturated for 108 steps, and the index and
  middle fingertips hit the table for 296 and 294 of 400 reach steps.
- V7 raised the commanded wrist by 45 mm during approach. Table contacts
  persisted for 300 and 298 steps, respectively. Lift peaked at 0.0176 m.
- V8 added rigid-body gravity compensation computed from joint encoders in
  the independent kinematic state. Wrist yaw saturation dropped to 56
  steps and hip self-contact disappeared. Table contact persisted. Lift
  peaked at 0.0125 m with zero hold, and the placement marker subsequently
  became invisible. The next experiment must give the fingertips clearance
  over the table edge before horizontal motion, using a pregrasp trajectory
  verified against current RGB-D.
- V9 split the approach into lifting, advancing above the cube, and
  descending. It had no measured table collision before stopping because
  the camera could no longer detect the cube during the advance.
- V10 added a lateral standoff during the first two phases and preserved
  visibility through reach. There were 137 hand–object contact steps and
  65 thumb–table contact steps, with no reach torque saturation. The wrist
  roll reached its joint limit. Peak lift was 0.0107 m with zero hold, and
  the cube was lost during lift.
- V11 reduced the orientation weight to test whether relaxing palm alignment
  would resolve the wrist limit. Reach error grew to 0.618 m and the cube
  ended 0.649 m from the marker. The change was reverted to V10.
- V12 swept palm yaw at −35°, +35°, and +70° using the same fixture. The
  −35° run cleared the table and joint limits, reached an IK residual of
  0.00062 m, and registered 217 contact steps. The physical wrist still
  overshot the command along base X by 0.067 m and the cube never lifted.
  At +35° and +70° the cube became invisible during descent and advance,
  respectively.
- V13 increased wrist standoff from 0.10 m to 0.15 m at −35°. The cube
  ended closer to the marker than in V12, but became invisible during
  reach and never lifted. Neither experiment changes the baseline defaults.
- V14 slowed the descent, allowed up to four seconds to reach, and required
  four consecutive RGB-D updates with wrist error at most 0.025 m and arm
  encoder speed norm at most 0.20 rad/s. The −35° run recorded zero settled
  frames and stopped before closure with `reach:not_settled`. The hand
  still pushed the cube before closure, with 380 contact steps. Final wrist
  error was 0.141 m. The settling gate prevents a premature grasp but does
  not solve fingertip clearance during descent. Next, plan against the
  fingertip envelope and the observed object surface instead of only a
  wrist offset.
- V15 computed the wrist offset from the calibrated Dex3 pinch geometry at
  half closure and aimed that point at the current RGB-D detection. Both
  tested palm yaws had zero table contact and no reach joint or torque
  saturation. At −35°, measured reach error fell from V14's 0.141 m to
  0.081 m with 23 hand–object contact steps. At 0°, reach error was 0.131 m
  with 75 contact steps. Both stopped on missing RGB-D detection before
  closure. Next, use evaluation-only instance visibility to distinguish
  hand occlusion from the cube leaving the field of view or a detector miss.
- V16 repeated the −35° fingertip trial with evaluator-only segmentation
  after motion stopped. The cube center was inside the frame but only eight
  cube pixels were visible, below the 15-pixel detector minimum. The loss
  came from limited visible surface rather than the cube leaving the image.
- V17 doubled RGB-D resolution to 640 × 480. Detection lasted through the
  reach window, but the wrist never settled. Final tracking error was
  0.0694 m, mostly lateral, against a 0.0045 m IK residual. The thumb
  contacted the table for 205 reach steps. No lift or closure occurred.
  Higher resolution addresses the immediate dropout but exposes the need
  for clearance over the observed table during descent.
- V18 estimated the support height from the current depth image and
  bounded the wrist target using the open thumb mesh and a 15 mm margin.
  This removed all 205 reach-phase table contact steps observed in V17.
  Final wrist error fell from 0.0694 m to 0.0326 m, with 0.0320 m along
  base Y. IK residual was 0.000011 m, and the joint command was 0.137 rad
  behind the solution. The wrist still did not satisfy the 0.025 m settling
  criterion, so closure remained disabled. No lift occurred. Next, reduce
  lateral tracking lag without relaxing the settling threshold.
- V19 raised the reach command cap from 0.025 to 0.040 and 0.060 rad
  per RGB-D update. At 0.040 rad, wrist error was 0.0346 m with no table
  contacts and the reach did not settle. At 0.060 rad, the final error
  reached 0.0182 m, but the detector lost the partially occluded cube
  before the settling window. That run recorded 12 table contact steps.
- V20 repeated 0.060 rad with a 25 mm thumb margin instead of 15 mm.
  Table contacts disappeared and the cube stayed detectable, but final
  wrist error grew to 0.0963 m and the reach never settled. The larger
  margin was reverted. Improve the tracking of the active setpoint while
  preserving clearance and the required consecutive observations.
- V21 swept arm gains at 55 and 75 with velocity damping scaled to match.
  Both avoided table contact. Final error was 0.0303 and 0.0256 m,
  respectively. The higher gain saturated wrist yaw for 189 steps and
  neither run settled or lifted. The default gain remains 35.
- V22 seeded each reach solve with the commanded joint pose after measuring
  the physical error from encoders. At gain 55, the final reference gap
  improved from 0.193 to 0.133 rad, while physical tracking worsened from
  0.0303 to 0.0368 m. This variant was reverted. The tests point to
  unsteady target and contact geometry, not just insufficient joint gain.

## Current-frame navigation

- Added a scene-independent, single-frame local planner that transforms
  RGB-D into the robot frame using calibration and encoders, estimates floor
  height, and checks observed ground coverage and obstacle returns in short
  swept footprints. No map or spatial memory is used.
- Synthetic tests authorize an open step, stop for a wall, and stop when
  floor coverage is missing. In a full G1 render, the open fixture also
  stopped: the depth returns inside the forward envelope included 4,885
  above-floor samples. The next experiment must identify robot self-returns
  and use calibrated robot geometry to remove them while retaining the
  unknown-ground stop. Physical walking has not been attempted.
- Navigation self-filtering now ray casts only the calibrated robot model
  positioned by the encoder readings. It removes depth within 15 mm of
  a predicted robot surface and treats those pixels as unknown floor.
  The open fixture lost 7,379 self-matching pixels. Above-floor returns
  in the straight swept footprint fell from 4,885 to 76 in the open
  layout and from 6,443 to 1,634 with the wall. Both layouts still stop.
  Widening the tolerance to 25 mm did not clear the open fixture and
  was reverted. The next diagnostic is to label the residual returns
  after stopping and check whether they follow model silhouettes.
- Evaluation-only segmentation attributed all 76 open-fixture residuals
  to the two thumb links. A wall added 1,558 external returns. Matching
  a one-pixel neighborhood of ray predictions did not clear the fixture.
  Replacing the ray query with calibrated robot-only depth rendering removed
  the silhouette mismatch. The open layout now returns `step`; the wall
  layout retains a visible goal and returns `no_observed_clearance`.
  The planner rejects calibration models containing world or scene geoms.
  This verifies the local command on rendered RGB-D, before actuation.
- Physical navigation V1 exercised ScaleBFM mode 0 with local references
  and a fixed upright attitude assumption. The robot fell before any
  step command. This preliminary run still used the legacy servo's
  simulator joint velocities and is excluded from encoder-only evidence.
- Physical navigation V2 replaced the servo velocities with encoder
  differences and started planning from the first frame. The open
  fixture authorized 20 policy ticks of stepping, then stopped for
  insufficient clearance and fell. It ended 1.693 m from the goal.
  The blocked fixture authorized zero step ticks and touched no wall,
  but fell while trying to stand. Both cases show that the fixed upright
  assumption and neutral references are insufficient for balance. Test
  RGB-D ground-normal attitude and body height before increasing step
  amplitude or relaxing the clearance gate.
- Physical navigation V3 estimated a broad support plane from current
  RGB-D and encoder-calibrated camera geometry, then used the plane normal
  and height to transform gait references. Angular rate used differences
  of successive normals. The rendered fixture verified height within
  15 mm and normal within 0.02 per axis. The open case stepped for 20
  policy ticks, displaced 0.548 m, and fell 1.331 m from the goal. The
  blocked case requested zero steps but still drifted 1.369 m before the
  estimate was lost. Neither case touched the wall. Zero step commands
  do not yet yield stationary support. Test a different standing reference
  or standing controller before treating the blocked layout as safe.
- Physical navigation V4 initialized a standing posture from the supplied
  motion clip and used the full-body tracking mode whenever no step was
  authorized. Both runs fell. The blocked case issued no steps but made
  13 wall contacts. The open case ended 2.771 m from the goal.
- V5 held the same encoder-space standing pose directly during denied
  steps. Neither run reached the fall threshold before the floor estimate
  was lost, but the blocked case drifted 0.540 m and registered two wall
  contacts. The open case ended 1.462 m from the goal. Neither qualifies
  as a safe stop or navigation success. Standing needs a feedback
  controller that stabilizes the base over its support, not just a static
  joint target.
- Physical navigation V6 added ankle corrections from RGB-D body tilt and
  its rate while the planner requested a stop. In the blocked case there
  were zero step commands, 23 wall contact samples, and a fall. The open
  case lost floor visibility after 20 step-policy ticks.
- V7 set the initial pelvis height from calibrated sole geometry and used a
  symmetric nominal stance. The blocked fixture still drifted about 0.54 m
  with joint hold and 0.56 m with ankle feedback. Neither was a safe stop.
- V8 added model-based gravity compensation from encoder positions and
  estimated tilt. It prolonged floor tracking from 14 to 26 updates in
  the blocked fixture but still fell and registered 64 wall contact samples.
  The next controller needs support-aware joint coordination. Ankle tilt
  alone and unconstrained inverse dynamics did not stabilize the stop.
- Physical navigation V9 solved nonnegative vertical support forces at
  the calibrated sole points, then subtracted their joint-space effect
  from the standing gravity compensation. Foot and center-of-mass poses
  came from encoder kinematics and RGB-D attitude. The blocked case
  issued zero step commands, stayed upright for all five seconds,
  contacted no wall, and drifted only 4.75 mm. The open case took 20
  step-policy ticks and moved 0.405 m toward the goal, then lost the
  floor estimate and stopped 0.645 m away. The blocked stop passed in
  this fixture. Open navigation remains outside the 0.30 m criterion.
- Physical navigation V10 shortened planning periods to eight policy
  ticks and tried 0.12 and 0.20 m/s. Both authorized only the first eight
  ticks, then withdrew clearance and eventually lost the floor estimate.
  The final goal distances were 1.315 and 1.299 m, respectively.
- V11 blended support torque into the first 20 consecutive cleared gait
  ticks, with immediate return to standing when clearance was withdrawn.
  The open case authorized 32 gait ticks in total and moved 0.490 m
  toward the goal. It retained the floor estimate but fell 0.561 m from
  the target. The ramp stays optional. This shows that a direct return
  to double support is insufficient after a step has started.
- Physical navigation V12 blended from the observed joint pose after a
  step was denied, and limited assumed support to sole points within
  25 mm of the lowest estimated point during recovery. Without the
  startup ramp it fell after eight gait ticks and ended 1.326 m from
  the goal. With the ramp it moved 0.403 m toward the goal, then fell
  0.648 m short. Neither touched a wall or lost the floor estimate.
  Support selection and joint blending alone do not place the swing
  foot. A follow-up should command a bounded landing pose using
  encoder FK and the observed floor, rather than only changing hold
  torques.
- Physical navigation V13 commanded vertical swing-foot landing when
  encoder FK and the visible floor put one foot more than 25 mm above
  support. Without a ramp the swing foot was 0.171 m up at the transition.
  The controller issued 26 landing updates, but the robot fell and ended
  1.398 m from the goal. With the ramp both feet were within 1.4 mm of
  the floor at each stop transition, so landing was never requested.
  It reproduced V12 and fell 0.648 m short. No wall contact or floor
  loss occurred. The ramped failure calls for arresting momentum over
  planted feet, not further changes to vertical landing.
- Physical navigation V14 estimated center-of-mass motion relative to the
  inferred foot support and shifted the support wrench to brake after a
  step. At eight-tick replanning, the open layout remained upright for
  the entire five seconds with no floor loss, but advanced only 0.056 m.
  The blocked layout retained the V9 stop result, with no steps or contact
  and 4.75 mm drift.
- V15 extended each planning interval to 20 ticks with the same brake.
  It advanced 0.416 m but fell 0.634 m short. The brake is effective only
  with small disturbances in these trials. Open navigation needs an
  explicit gait phase and a viable foot placement for each short command.
- Physical navigation V16 added a 0.48 s swing trajectory with a 55 mm
  lift, up to 0.10 m forward placement, and a lateral pelvis shift.
  ScaleBFM tracked pelvis, wrists, and ankles during the step. At 20-tick
  replanning the robot remained clear of the wall but fell 0.613 m short.
  At eight ticks it stood throughout the rollout and advanced only 0.013 m.
- V17 leveled the depth and goal coordinates using the current estimated
  floor normal before checking the path. The eight-tick case still
  withdrew clearance repeatedly and advanced only 0.011 m. It did not
  fall or lose the floor estimate. The three focused navigation tests
  passed. Capture the first withdrawal in motion and distinguish missing
  floor tiles from above-floor depth returns before tuning gait again.
- V18 saved the head-camera frame and decision diagnostics at tick 8.
  Each candidate was rejected for above-floor returns. V19 scored the
  same pixels after the decision and identified only wrist and knee
  geometry, confirming a self-filter mismatch during motion.
- V20 refreshed MuJoCo camera and geometry transforms before rendering
  so depth aligned with the sampled encoders. The open trial authorized
  104 policy ticks in a row instead of stopping after eight. Its first
  stop was now due to missing ground tiles, with no obstacle returns.
  It displaced 0.623 m and fell 0.564 m from the goal with no wall
  contact. Eight focused tests passed. Clearance is now limited by
  actual camera coverage during this rollout, and the moving stop
  still needs work.
- V21 alternated the swing references across consecutive cleared gait
  phases instead of holding the first swing endpoint. Open navigation
  authorized 120 ticks, then lost ground coverage in one or two tiles per
  heading and fell 0.765 m from the goal.
- V22 tried smaller candidate steps when the longer swept footprint lacked
  ground tile returns. The full forward obstacle check stayed in force.
  The open rollout reached 140 consecutive walking ticks with no
  clearance rejection or wall contact, but stopped on a lost floor
  estimate, 0.891 m from the goal. Total displacement was 0.383 m.
  Ground visibility and path alignment remain limiting. Four focused
  navigation tests passed, including a short-step fallback case.
- V23 captured the floor-loss frame. It still contained 822 candidate
  depth points, but no plane near horizontal in the base frame. Scoring
  recorded final roll 30.5°, pitch 37.6°, yaw 97.4°, and only 0.217 m
  forward progress versus −0.316 m lateral drift. Loss of a usable plane
  coincided with large body rotation.
- V24 capped applied yaw references at 0° and approximately 5.7°.
  Final yaw stayed within 10° in both runs, but pitch exceeded 47°.
  One run fell and the other stopped after floor loss. V25 combined
  the 5.7° cap with a 0.22 rad tilt cutoff. It still fell after
  60 step-policy ticks, 0.793 m from the goal. A tilt cutoff alone
  did not stabilize the transition. Retain these as optional trials.
- Fixed-base V26 repeated the RGB-D clearance reach after synchronizing
  capture with encoders. It remained free of table collisions but ended
  with 0.0385 m wrist error and stopped before closure.
- V27 tested pre-shaped fingers at 20% and 35% of closure, updating the
  thumb clearance bound for the chosen shape. Both avoided table contact
  but pushed the cube during descent. The 20% trial stopped with 0.0957 m
  wrist error. The 35% trial stopped after losing the observed support
  surface near the cube, with 0.0508 m wrist error. Neither lifted.
  Keep open fingers as the baseline. Improve the RGB-D grasp point so
  the approach lines up with the actual visible faces instead of a
  median surface sample. All 111 tests passed.
- Fixed-base V28 fitted a rectangle to the visible top face from current
  RGB-D and estimated the cube center halfway between the top and the
  observed support. At −35° and 0° yaw it produced 76 and 80 valid
  updates, respectively. Both stopped when the top was occluded.
- V29 allowed a partial-face estimate from the current depth sample,
  with an 18 mm inset along the camera ray. At 0° it reduced final
  wrist error to 0.0236 m without touching the table. It had only two
  partial-face updates before losing the cube; evaluation showed four
  visible pixels. No consecutive settling window or lift occurred.
  These variants remain optional. The next approach should preserve
  the camera's sightline as the gripper descends.
- Fixed-base V30 swept oblique palm yaw with the current-frame top and
  partial-face estimates. At −25° the cube became occluded during reach.
  At +25° the wrist settled for all four required frames with 0.0114 m
  error, and the run completed finger closure. It then lost sight of the
  cube during lift. Peak object lift was 0.0113 m.
- V31 used the encoder-derived wrist position at closure to start a
  bounded 0.12 m lift command. It required a fresh RGB-D marker detection
  for placement and cached no object pose. The sequence ran through
  release and recorded 422 contact steps, but object lift remained
  0.0113 m and hold time was zero. This isolates the next failure to
  grasp formation rather than lost object visibility in the lift phase.
- V32 added evaluator-only finger-contact counts by phase. The baseline
  had 20 steps with both the thumb and another finger touching during
  closure, and none during lift. The thumb touched the cube throughout
  the late reach. The lift exposed loss of the opposing grasp.
- V33 delayed thumb closure by 0.25 s so the index and middle fingers
  could close first. Opposed contact increased to 110 closure steps
  and 30 lift steps, but peak object lift was still only 0.0102 m with
  no hold. Next, measure contact normals and test a slower load transfer
  to distinguish slip from the fingers pushing on the same side.
- V34 measured the dot product between thumb and finger contact
  normals on the cube. In both the immediate and 1.5 s ramped lift,
  the best dot was approximately zero in closure and lift. The fingers
  contacted adjacent faces, so the earlier simultaneous contact counts
  did not establish an opposing pinch. The slower lift increased
  simultaneous thumb/finger contact from 30 to 44 steps but reduced
  peak lift from 0.0102 m to 0.0062 m. Neither held the cube.
  Next, use the RGB-D face axes to align the finger closure direction
  across opposite faces while preserving the camera sightline.
- V35 aligned the kinematic thumb-to-finger axis with the nearest cube
  edge axis in each valid RGB-D top fit. At −25° the cube was occluded
  in reach. At +25° the wrist never settled, ending with 0.100 m error
  and a 0.889 rad command gap. Neither reached closure.
- V36 slew-limited the commanded orientation and held that wrist
  orientation during partial-face frames. At +25° wrist error fell
  to 0.043 m, but the thumb touched the cube for 226 reach steps and
  the detector stopped with only ten visible pixels. The open-hand
  sweep still intersects the cube before closure. A better candidate
  should be screened using the swept finger geometry before descent.
- V37 screened candidate vertical descents by sampling the calibrated
  open-hand surface against the current RGB-D cube estimate. The
  fixed-orientation run made no reach-phase cube contact but stopped
  when the top geometry became incomplete. The fitted-orientation run
  still made 205 thumb contact steps, showing that screening the ideal
  vertical path missed motion introduced by the arm's joint trajectory.
- V38 also screened four encoder-to-command joint interpolants.
  It rejected the fourth descent update with
  `reach:joint_sweep_intersects_cube`, before any physical cube contact.
  It did not settle, close, or lift. The next iteration should search
  for a collision-free intermediate joint target when this check
  rejects the direct descent.
- V39 tested smaller joint increments and locally redundant joint
  candidates when the direct sweep was blocked. It found one alternate
  update before stopping on the next blocked sweep, with no cube contact.
- V40 also tested short vertical and lateral retreats generated from
  current encoder kinematics. It found 15 alternate updates and reduced
  final wrist error to 0.0315 m. The thumb touched the cube for nine
  steps despite the sampled model check. The run stopped when the top
  geometry became insufficient. The open-hand screen is an approximation
  and does not establish collision-free execution. Next, use uncertainty
  bounds for the partial-face estimate and account for finger shape and
  motion between the sampled joint positions.
- V41 added benchmark fixtures shifting the cube or the marker laterally
  by 45 mm and a hidden-cube control. Every run used the same controller
  settings. The hidden control passed at simulation time 0 with no motion.
  The shifted cube became occluded before settling. The shifted-marker run
  produced facing contacts for 117 closure and 65 lift steps and lifted
  0.0554 m, but held above threshold for only 0.070 s. It then stopped
  because only four marker pixels were visible. This is the first
  measured lift above 0.05 m, with no hold or placement pass. The scorer
  now checks that the whole projected cube footprint comes to rest within
  the marker for the final 0.25 s after release. No acceptance threshold
  was relaxed.
- V42 used a 0.75 s encoder-based lift ramp on both nominal and shifted
  marker fixtures. The shifted-marker lift reached 0.0609 m and held
  above threshold for 0.10 s. The nominal cube lifted only 0.0068 m.
  Both placement attempts initially had zero visible marker pixels.
- V43 added a bounded lateral wrist command from the current encoder pose
  to reveal the occluded marker, then required a fresh RGB-D detection.
  The shifted-marker run reacquired it after three search updates and
  completed 200 release steps. It still failed the hold gate at 0.10 s,
  and placement rest time was zero with 0.207 m final error. Visibility
  recovery works in this fixture, but it cannot recover a slipping cube.
- V44 changed the thumb-base closure target by ±0.15 rad with existing
  torque limits. The positive variant reached 0.0055 m position error
  but never settled. The negative variant settled and completed the
  sequence, but touched adjacent faces and lifted only 0.0039 m. Keep
  zero thumb-base offset as the baseline.
- V45 repeated the best shifted-marker case with evaluator-only wrist
  and contact-force measurements. The wrist rose 0.140 m while the cube
  peaked at 0.061 m and held for 0.10 s. Peak normal loads during lift
  were 9.23 N on the thumb and 9.05 N on the middle finger. This
  confirms that the wrist did lift and that peak load alone was not
  enough to retain the object. Next, log the duration and contact
  positions of the opposing forces to identify how the grasp opens.
- V46 logged cube-relative contact positions and normal force during
  lift. Both pinch partners supplied force for 0.445 s. The middle
  finger contacted the upper edge about 31 mm above the thumb. Just
  before separation its normal turned mostly downward in the cube
  frame. The cube peaked at 0.061 m after both contacts were gone,
  consistent with release from an edge pinch rather than a retained lift.
- V47 pitched the hand 0.15 rad to lower the middle finger relative to
  the thumb. It saturated wrist pitch and reached the wrist roll
  limit before grasping. V48 extended the tabletop bound to the thumb,
  index, and middle fingertip meshes under the commanded orientation.
  The result was unchanged, with 800 steps of middle finger contact
  against the table. The commanded orientation and actual trackable
  orientation differ under this posture. Keep zero pitch as the baseline.
- V49 changed middle-finger curl only after approach and compared
  scales 0.75 and 1.25 within the original joint and motor limits.
  In the shifted-marker case, 1.25 raised the cube 0.159 m and
  held it above 0.05 m for 1.92 s, passing lift and hold. The
  thumb and middle finger had facing contact through all 400 lift
  and 400 place steps. Final placement error was 0.0495 m, with
  no in-region rest. The 0.75 variant did not lift.
- V50 reproduced the hold pass and measured the cube at release.
  It started release 0.0586 m short along base X, 0.0136 m lateral,
  and 0.0593 m above the marker. These are evaluator-only measurements.
  The same 1.25 setting did not pass lift in the nominal fixture.
  Next, servo the currently visible held cube relative to the marker
  before release and keep testing the nominal grasp independently.
- V51 used fresh simultaneous RGB-D detections of the held cube and
  the marker to command bounded wrist corrections. It required four
  consecutive aligned frames before release. The shifted-marker case
  kept a grip through 740 placement steps, held above the lift threshold
  for 1.99 s, and finished 0.0204 m from the marker. It did not release:
  the final visible-surface alignment error was 0.0286 m in XY, beyond
  the 0.015 m gate.
- V52 attempted an additional top-face fit for the held cube. It worked
  on only 17 of 74 usable placement frames and ended 0.0370 m from the
  marker without release. Alternating between visible-surface and
  top-fit estimates did not improve the control signal. Keep the visual
  release gate. Next, make the held-object center estimate consistent
  under partial views and use the calibrated pinch geometry as a prior.
- V53 blended the current RGB-D cube surface with the encoder-predicted
  midpoint of the thumb and middle-finger geometries when those estimates
  were within 85 mm. The blend was used for 63 of 72 placement updates.
  The cube still held for 1.99 s but final marker error grew from the
  V51 baseline's 0.0204 m to 0.0911 m. It did not release. The midpoint
  of the finger meshes is not a reliable cube center for this grasp.
  Keep the RGB-D-only placement estimate as the baseline. Next, measure
  whether error comes from the held cube or from a partially visible
  marker before adding another bias correction.
- V54 logged evaluator-only errors for both simultaneously observed
  targets. Median XY error was 45.5 mm for the held cube's visible
  surface and 57.0 mm for the marker pixel median.
- V55 fit the outline of the marker on the RGB-D plane and used the fit
  in 66 of 79 updates. Median marker error fell to 14.5 mm, while cube
  error remained 49.4 mm. Final physical alignment worsened to 48.7 mm
  and the release gate stayed closed. Correcting the marker removed
  some cancellation between the two biased observations. The held
  cube's visible face remains the larger estimation error. All 111
  humanoid tests passed.
- V56 fit a visible side plane and estimated its inward offset from
  the projected separation of the two grasping fingers. It accepted
  20 of 77 visual placement updates. Peak object lift remained 0.159 m
  and hold 1.99 s, but final marker error was 0.0490 m with no release,
  effectively unchanged from fitting the marker alone. A narrow
  visible patch often could not establish a reliable face normal.
  The next experiment should actively improve the view of the held
  cube before trying to servo it into the target.
- V57 moved the closed gripper to a bounded encoder-relative inspection
  pose after lift. The cube remained held during all 200 inspection
  steps, increasing continuous time above the lift threshold to 2.905 s.
  The placement marker was visible without a reveal move. The chosen
  view did not yield a usable held-face fit, and the cube lost grip
  within the first 52 placement contact steps. Final error was 0.119 m
  and release remained gated. Keep the inspection move optional. The
  successful hold gives a usable stationary view interval for testing
  point-cloud registration and choosing an observation pose based on
  fit quality before starting placement.
- V58 registered an upright cuboid of nominal 80 mm edge length to the
  current RGB-D rays, rejecting fits with a large depth residual. It
  accepted 45 of 66 frames, but final marker error grew to 0.111 m.
- V59 allowed roll and pitch in the same registration. It accepted 67 of
  72 frames and improved final physical marker error to 0.0156 m while
  retaining the lift and hold pass. Estimated XY error at the final
  update was 0.0170 m, just outside the unchanged 0.015 m release gate,
  and no consecutive aligned frames were recorded. The hand did not
  retain contact throughout placement. Next, assess fit uncertainty
  and cube-to-wrist motion while descending, before authorizing release.
  Median evaluator XY center error was 0.0163 m upright and 0.0037 m
  with tilt enabled.
- V60 separated horizontal alignment from descent and reduced each
  Cartesian correction. The controller never entered descent. It lost
  the cube while still aligning, with 0.375 m peak cube-to-wrist movement
  after separation, 0.060 m final marker error, and no release.
- V61 reproduced V60 and compared servo position residuals against
  evaluator contact labels. In 43 samples with both partners touching,
  median thumb and middle-finger closure errors were 1.524 and 0.777 rad.
  In 36 samples with neither touching, medians were 0.004 and 0 rad.
  Last sampled bilateral contact was 2.10 s into placement. This single
  trace identifies an encoder-only loss signal worth testing as a
  stop gate. It does not yet establish general grasp detection.
- V62 tested a stop after three consecutive samples with either closure
  residual below 0.15 rad. Using the distal joints caused a false stop
  in the shifted-marker trial while both fingers were still touching.
  The nominal run also stopped before lifting, consistent with its
  absence of bilateral contact after closure.
- V63 selected the thumb intermediate and middle proximal joints by
  name. The shifted-marker trial reproduced the lift and 2.01 s hold,
  then stopped on encoder grip loss after 47 placement updates versus
  78 without the gate. Its final residuals were 0.012 and 0.0018 rad.
  This stops pursuit of the dropped object in the fixture. It does
  not prevent the slip or establish general grasp detection.
- V64 compared 1.6× placement correction gain with 1.35× middle-finger
  curl. Each retained lift and hold, with 1.99 s and 2.00 s above
  threshold. Neither reached the release gate. The encoder stop
  detected grip loss after 58 and 70 placement updates, respectively.
  Final marker errors were 0.151 and 0.224 m. These changes are
  experimental and leave the gain and curl of the current baseline
  unchanged. Before further tuning, compare the estimated and measured
  cube footprint during transfer and check when it first touches the
  tabletop relative to grip loss.
- V65 added independent tabletop and finger-contact timing. The cube
  touched the table 0.595 s into the placement phase, even though
  the descent gate had not opened. Bilateral grip contact lasted until
  2.145 s. This identified premature table contact during transfer.
- V66 held the encoder-derived wrist height until horizontal alignment.
  The controller entered descent, delayed first tabletop contact to
  2.145 s, and retained both fingers until 3.355 s. It held above the
  lift threshold for 3.385 s. Final marker error improved to 0.0432 m,
  but the encoder gate detected a lost grip before release. Next, use
  the estimated tilted cube footprint to govern vertical descent and
  avoid lateral motion once the cube approaches the support plane.
- V67 used the fitted cuboid orientation to estimate its lowest corner
  and suppressed lateral correction within 35 mm of the observed
  support. Both fingers stayed in contact through all 800 placement
  steps, but final marker error increased to 0.145 m. Freezing lateral
  motion near the surface preserved the grasp but froze a bad alignment.
- V68 returned to transfer height if lateral error exceeded 35 mm
  during descent and required a current valid fit and 0–25 mm bottom
  clearance before release. It retried alignment once and ended
  0.0326 m from the marker, but the grip slipped before release.
  Last bilateral contact preceded tabletop contact by 0.100 s, unlike
  V65, so the retry exposed an in-air retention problem.
- V69 rate-limited the commanded wrist reference during placement. It
  reduced measured cube-to-wrist displacement from 0.131 m to 0.085 m,
  extended hold above threshold to 4.415 s, and reduced final marker
  error from 0.0326 m to 0.0316 m. Bilateral contact still ended
  0.085 s before tabletop contact, and the encoder stop withheld
  release. The smoothed reference helps retention but does not solve
  alignment. Check whether a bounded change in hand yaw during transfer
  can preserve the pinch while giving a better view of both targets.
- V70 gradually applied transfer yaw of −0.10 and +0.10 rad over
  0.75 s with the smoothed wrist command. Hold times were 4.205 s and
  4.340 s compared with 4.415 s without the yaw change. Final marker
  errors were 0.061 m and 0.050 m compared with 0.032 m. Both lost
  the grip before release. Keep zero transfer yaw in the baseline.

## Physical navigation layout coverage

- V26 added an off-axis goal at (1.05, 0.32) m in the evaluator fixture.
  The goal position is visible to the skill only as a green marker.
  The same frozen controller ran straight, off-axis, and blocked.
- The straight case lost its floor estimate and failed at 0.891 m from
  the goal. The off-axis case reached 0.284 m from the goal with no wall
  contact and the planner reported arrival twice, but the robot fell
  while stopping. This is the first measured entry into the 0.30 m
  arrival region. It fails the no-fall criterion.
- The blocked case scored a pass, with zero steps, no fall, no wall
  contact, and 4.75 mm drift over five seconds. The CLI now reports
  explicit `success` and `failure` and exits nonzero for failed episodes.
  Next, start decelerating before the arrival boundary based on current
  observed goal range and verify a stable stop inside the region.
- V27 exposed the current marker range on navigation decisions and
  scaled both gait speed and swing length within 0.70 m of the goal.
  The off-axis run used 16 slowed ticks, reached 0.299 m from the
  goal, and fell at the same 2.32 s as V26. The blocked case still
  passed after five seconds without movement commands, wall contact,
  or falls. Four focused tests passed. The slowdown based on position
  alone started too late to stabilize arrival. Next, estimate approach
  speed from consecutive onboard marker ranges and brake while stepping.
- V28 estimated closing speed from successive observed marker ranges
  and reserved clearance for deceleration. The off-axis rollout slowed
  for 40 ticks and entered the arrival region, ending 0.130 m away,
  but fell while stopping. The straight rollout fell 1.088 m away.
  Range-rate braking changed approach behavior but did not provide a
  physically stable halt.
- V29 additionally blended toward support torque before arrival as
  estimated stopping room fell. It stopped outside the arrival region
  at 0.374 m after losing the floor estimate with substantial yaw
  and tilt. This variant remains optional. None of these changes
  establishes balance during the gait-to-standing transition.
- V30 checked for an available alternate gait asset and found only
  the ScaleBFM checkpoint and squat clip in the relevant asset trees.
  The experiment estimated yaw rate from changes in onboard marker
  bearing and supplied it to the existing gait policy. It fell in
  both straight and off-axis layouts. Off-axis distance regressed
  to 0.652 m, versus 0.130 m for V28 without bearing-derived yaw
  rate. A single marker's bearing changes with both rotation and
  translation, so this approximation remains off by default. Four
  focused navigation tests passed.
- V31 fed bounded ankle corrections from RGB-D tilt and tilt rate
  into active gait, with gains −0.55 and +0.55. Both were worse than
  V28. The negative gain stopped after losing the floor estimate
  1.067 m from the off-axis target. The positive gain fell 0.737 m
  from it. Neither hit the wall. The correction remains off by
  default. Rather than adding another correction to the frozen policy,
  compare its commanded foot references with encoder-derived foot
  motion and identify whether it is establishing support before
  trying another transition.
- V32 repeated the 0.130 m off-axis run and recorded ankle targets,
  encoder-derived ankle positions, and independent floor contacts.
  During 104 walking ticks, median left and right reference errors
  were 64 and 99 mm. The evaluator observed eight ticks with no
  contact, 51 with one supporting foot, and 45 with both. In the last
  seven walking ticks only the right foot touched, while its reference
  error grew from 0.155 m to 0.409 m. At the first arrival tick neither
  foot touched, and no foot regained support before the fall. The
  gait already lost a viable support configuration before the stop.
  Next, anchor stance references to encoder-derived foot positions
  and limit swing commands to physically reachable support changes.
- V33 anchored the stance ankle to its encoder-derived position and
  bounded the swing landing relative to that ankle. The straight
  case improved from 1.088 m remaining in V28 to 0.414 m, then lost
  the floor estimate. The off-axis case fell with 0.854 m remaining.
- V34 additionally chose the higher foot as the swing foot whenever
  measured sole height differed by more than 25 mm. This overrode the
  scheduled foot 25 times. The straight case kept floor perception but
  fell 0.735 m from the goal. The scheduled and measured support feet
  differ during gait, but switching on height alone did not stabilize
  it. Keep both experiments optional.
- Fixed-base V71 tested 15° and 35° approach yaw in the nominal
  fixture with the 1.25 middle curl. Neither reached lift. The
  15° case lost object detection during reach. The 35° case
  failed settling and reached the wrist roll limit.
- V72 bound the physical benchmarks' encoder observations to
  explicit robot joint names instead of assuming the same simulator
  state-vector order across robot assets. The fixed-base benchmark
  now receives all commanded hand readings from the same capture
  adapter. Nine focused tests passed. The physical hidden-object
  control stopped again at time zero. Full physical scenarios
  still require testing after this interface change.
- V73 reran the smoothed shifted-marker transfer after binding encoder
  readings by joint name. It reproduced 0.159 m peak lift, a 4.415 s
  hold, and 0.0316 m final marker error, then stopped after grip loss.
  Navigation V35 reproduced the blocked pass and the off-axis fall
  0.130 m from the goal. The named binding did not regress those
  physical baselines. Observations now also carry the encoder order.
  A regression test verifies that planning rejects a calibration
  call with that order reversed. All 111 tests passed.
- V74 varied thumb delay at 0.10 and 0.30 s in the nominal fixture.
  Both settled at the same reach target, but the gate detected
  grip loss during lift. Peak cube rise was 0.0059 m and 0 m.
- V75 varied index curl at 0.75× and 1.20× with the middle curl held
  at 1.25×. The stronger index curl increased facing contact during
  closure from one to 18 steps relative to the weaker setting, but
  neither retained grip at lift. Peak object rise stayed below 5 mm.
  The nominal fixture still needs a different initial grasp pose.
  Further closure-only tuning did not reproduce the shifted-marker hold.
- V76 shifted the RGB-D grasp target by ±15 mm laterally in the nominal
  fixture. Neither trial settled. Final wrist errors were 0.049 m and
  0.02504 m, with peak cube rises of 0.0051 m and 0.0025 m before
  closure, respectively. Keep zero shift as the baseline.
- Archived representative physical metrics in
  `reports/onboard_skill_baselines.json`. The artifact records successful
  controls and failures with the original outcome fields intact.
- V77 applied current-frame upright cube registration during approach,
  using the same 80 mm task geometry prior as placement. It accepted
  135 fits in nominal and 134 in shifted-marker. Both reached the
  wrist roll limit and stopped before closure with final errors
  of 0.0301 and 0.0353 m. The more consistent target did not
  resolve pose feasibility. Keep this variant off in the best
  shifted-marker configuration. Next, select among nearby grasp
  orientations using encoder-driven IK feasibility before descent.
  Nine focused tests passed.
- V78 evaluated five wrist yaw candidates against encoder-driven IK,
  picking a balance of wrist position residual, joint-limit margin,
  and change from the preceding command. Nominal reached the closure
  gate at 0.0205 m error, improved over V77's pre-closure stop, but lost
  its grip after only 0.0232 m of lift. The shifted-marker fixture
  settled at 0.0024 m error with no joints at their limits. It lifted
  0.140 m and retained the object above threshold for 5.11 s, longer
  than V73's 4.415 s. It withheld release at 0.0535 m final marker
  error. This is a useful grasp-retention variant, but remains
  experimental pending a placement pass.
- V79 added a release option that projects the fitted cube's eight
  corners into the visible marker rectangle and requires containment
  with a 4 mm margin. The first run stopped in reach. Restoring V78's
  exact wrist-target arithmetic reproduced the settled grasp in V80.
- V80 held for 5.225 s and ended just 0.0139 m from the marker, with
  only 0.0140 m peak cube motion relative to the wrist. The estimated
  footprint fit the visible marker on six updates, but not on four
  consecutive updates. The controller never entered descent, and
  placement remains unpassed. Next, diagnose whether intermittent
  fits come from a disappearing marker edge or cube registration
  variation. Keep the independent final footprint-and-rest scorer.
- V81 logged containment margins and fitted marker dimensions.
  The marker fit was unavailable on 22 of 72 servo updates; cube
  registration succeeded on all 72. Late marker dimensions were
  stable, but containment margin moved from +7.3 mm to −4.7 mm
  in 0.35 s. Four fits within six updates did not occur, so the
  optional window changed no behavior.
- V82 briefly froze lateral wrist corrections on a current
  containment fit. It did not descend and ended 0.0185 m from
  the marker. V83 allowed staged descent after two valid frames
  in six, while leaving the release requirement at four consecutive
  frames. It began descent then retried alignment after the XY estimate
  diverged and ended 0.0535 m from the marker without release.
  The original controller still gives the closest held alignment.
- V84 adjusted commanded wrist yaw using the current fitted cube and
  marker axes before descent. The controller entered descent and ended
  0.0066 m from the marker, the closest physical alignment so far.
  It held for 5.225 s but withheld release. The last requested vertical
  correction was −0.045 m, so XY accuracy alone did not imply a safe
  release height.
- V85 allowed six seconds instead of four for placement. The controller
  retained the cube for 5.925 s but cycled back out of descent and
  finished 0.0321 m from the marker without release. Longer time alone
  did not improve placement. The next experiment should diagnose why the
  wrist height correction fails to converge after the XY fit passes.
- V86 added independent placement height tracing. In the six descent
  updates, the physical cube clearance fell from 79.3 to 59.0 mm and
  the RGB-D estimate fell from 77.3 to 57.3 mm. Encoder-derived wrist
  height tracked the command within 1 mm at both endpoints. The
  placement budget expired before the descent could finish.
- V87 added an optional bounded descent-only time extension and tested
  it at 1.5 s. The cube lifted 139.3 mm and was held for 5.925 s.
  Descent began, then the controller retried alignment once and
  finished 49.6 mm from the marker without releasing. The first
  failure was placement alignment. The extra time exposed alignment
  loss during descent rather than resolving it.
- V88 traced the V87 retry to marker occlusion. During descent, the
  fitted marker width on one axis shrank from 130 to 88 mm, with a
  23 mm center bias on that axis. Tested `--level-held` on the same
  shifted-marker case. This applies a bounded wrist tilt correction
  derived from the current RGB-D cube fit and encoder kinematics.
  Physical cube roll briefly fell from 27° to 4°, but later rose
  to 16°. Only 36 of 72 placement frames had a marker fit and none
  met the footprint gate. The cube lifted 138.4 mm and held for
  5.225 s. The final XY error was 20.8 mm and the first failure was
  alignment before descent. The next trial should isolate the tilt
  correction from the initial marker approach.
- The skill-lab regression suite passed all 111 tests with
  `MUJOCO_GL=egl` and the skill-lab virtual environment. The first
  run without EGL aborted when the rendered-camera test opened a
  MuJoCo render context.
- V89 delayed held-cube leveling until descent, and requires current
  marker and cube fits to apply it. The shifted-marker grasp lifted
  138.4 mm and held for 6.725 s. It completed five descent updates
  before retrying alignment. Through those updates the estimated
  vertical gap decreased from 77.3 to 53.0 mm, but footprint
  margin fell from +4.6 to −15.4 mm. The final held alignment was
  4.9 mm from the marker, with zero release steps. The first
  failure remains placement alignment. The trace now records the
  observed marker-to-cube offset directly, and the descent metric
  records whether descent ever began, including trials that retry.
  All 111 skill-lab tests passed with EGL.
- V90 tested translating the wrist to compensate for the cube-center
  motion predicted by a bounded change in wrist rotation. The
  shifted-marker case again retried after five descent updates.
  At the retry the observed horizontal correction was (+23.7,
  +28.8) mm and the independent evaluator measured (+19.2,
  +25.3) mm. The fitted marker widths were still approximately
  133 and 130 mm, so this retry had a physical alignment error
  before the marker edge shrank. The trial lifted 138.4 mm, held
  for 6.725 s and ended 14.5 mm from the marker with zero release
  steps. Removed the compensation, which regressed final held
  alignment from V89's 4.9 mm. Next, constrain translation and
  rotation together inside a single IK step. All 111 skill-lab
  tests passed with EGL during this iteration.
- V91 moved the linear IK objective to the current RGB-D cube
  center during descent, using its encoder-relative wrist offset
  to recompute position and Jacobian at each IK iteration.
  Descent lasted 28 updates instead of five. It passed within
  2.0 mm of the marker in XY midway through descent, when the
  estimated bottom gap was still 46.1 mm and the fitted footprint
  margin was −6.9 mm. The fit-based clearance varied sharply
  between consecutive frames and IK residual reached 12.4 mm.
  The trial then retried and ended 66.7 mm from the marker with
  zero release steps. Restored the V89 solver after the regression.
  These results support investigating the height and footprint fit
  near occlusion before applying further wrist compensation.
  All 111 skill-lab tests passed with EGL during the experiment.
- V92 and V93 tested an optional descent guard on the shifted-marker
  fixture. It cancels downward commands whenever the current RGB-D
  footprint fails containment. The release gate is unchanged.
  Both runs lifted 138.4 mm and held for 6.725 s.
  V92 used the guard alone and stayed in descent for 36 updates
  without retrying, but paused downward motion in 29 of them.
  Its minimum estimated clearance was 38.7 mm, and the final
  held XY error was 14.5 mm. V93 combined the guard with wrist
  leveling, paused on four of five descent updates, then retried
  and finished 10.5 mm from the marker. Neither released. The first
  failure in both was placement alignment. All 111 tests passed
  with EGL.
- V94 tested lateral damping during guarded descent. The linear
  velocity estimate came from encoder rates and the wrist Jacobian
  at the current observed cube center. Horizontal corrections
  bypassed the placement position smoother and remained limited
  to 10 mm per update. Physical lateral excursion was 25.7 mm
  peak-to-peak versus 25.6 mm in V92, with nearly identical minimum
  estimated bottom clearance (38.8 mm versus 38.7 mm). The cube
  held for 6.725 s and ended 17.1 mm from the marker without
  releasing. Restored the V92 guard after this regression. The
  measured motion persisted through encoder-space damping, so
  compare the contact object's motion with the wrist motion before
  further gain changes. All 111 tests passed with EGL.
- V95 repeated V92 with independent wrist and cube motion tracing.
  The run reproduced the 14.5 mm final held error, 6.725 s hold
  and zero release steps. During descent, measured wrist lateral
  motion spanned 27.6 mm despite a 13.0 mm span in requested wrist
  position. Applying the initial rigid grasp transform to the
  measured wrist pose predicted 20.6 mm of lateral cube excursion
  versus 25.6 mm measured, with correlation 0.984. The remaining
  lateral excursion after subtracting this prediction spanned
  7.1 mm. This points to arm tracking as the main source of the
  oscillation in this trial. All 111 skill-lab tests passed with EGL.
- V96 and V97 multiplied joint-servo velocity damping by 2.5 and
  4.0, respectively, during guarded descent only. With 2.5×,
  descent retried twice and logged eight descent updates versus
  36 in V95. The minimum estimated clearance regressed from
  38.7 to 70.9 mm, despite ending 12.6 mm from the marker
  while still held. With 4×, the first failure became encoder
  grip loss after three descent updates. Neither released.
  Shorter descent episodes make their smaller wrist excursions
  unsuitable as evidence of improved tracking. Restored the
  original servo gains. All 111 skill-lab tests passed with EGL.
- Navigation support-gate trial paused each new swing until the
  encoder-derived center of mass was within 60 mm laterally of the
  intended stance foot and the RGB-D floor estimate put that sole
  within 25 mm of the floor. While waiting, it held both measured
  ankle references and requested a pelvis shift toward stance.
  With the same controller settings, the straight and off-axis
  cases waited for 80 and 56 ticks, respectively, then fell
  1.142 m and 0.907 m from their goals. Neither contacted a wall.
  The blocked case passed with 4.75 mm drift in 5 s and zero step
  commands. The gate is optional. Both walking failures indicate
  that delaying swing alone did not establish a viable weight
  transfer. Fixed the trace's NumPy-boolean serialization in the
  first attempt and reran all three cases. All four focused
  navigation tests passed.
- V36 added an independent stable-arrival check for both walking
  layouts. The final half second must stay within 0.30 m, have both
  feet touching the ground, maintain pelvis upright cosine at least
  0.90, and stay below 0.10 m/s planar and 0.35 rad/s angular speed.
  The scorer also logs closest approach and planar speed at first
  entry. With the V28 controller, the off-axis case came within
  53.7 mm but entered the arrival region at 2.23 m/s and never
  settled before falling. The straight case came within 0.771 m
  before falling. Neither touched a wall. The blocked control
  again passed, with zero steps and 4.75 mm of drift in five seconds.
  All 111 skill-lab tests passed with EGL. The observed entrance
  speed confirms that the off-axis controller has already lost
  control before the transition to standing.
- V37 raised the camera range-rate clipping limit from 0.8 to
  2.5 m/s. In the off-axis rollout the peak estimated closing
  speed rose from 0.768 to 1.477 m/s. The measured outcomes were
  identical to V36 in all three layouts, including off-axis entry
  at 2.23 m/s, falls on both walking routes and a blocked-route
  pass. Changing the closing-speed estimate alone produced no
  physical benefit. Restored the original clip and kept trace
  fields for the observed closing speed and emitted speed scale
  so future tests can compare braking commands directly.
  All four focused navigation tests passed.
- V38 tested slew limiting the gait's body yaw reference to 0.025 rad
  per 20 ms tick. The first version also slewed translation away from
  the heading checked for clearance, so those results were discarded.
  In the corrected run translation followed the checked heading.
  The straight rollout fell after a closest approach of 0.786 m.
  The off-axis rollout lost the floor estimate after a closest
  approach of 0.797 m, compared with 0.054 m in V36. The blocked
  control passed. Removed the slew experiment and kept the commanded
  translation and body headings in the trace. Four focused tests passed.

## Legacy inference entry points

- Removed the privileged execution bodies from the old episode runner,
  map-based router, Dex3 pick script, whole-body mobile runner, and
  MuJoCo and Isaac ScaleBFM runners. The MuJoCo squat and reach modes
  also consumed root state during control, and reach read the target
  directly from the simulator. They now reject execution before
  loading the scene or starting physics. Preserved the evaluator
  fixture builder and the existing command-line rejection paths.
- Five regression cases cover old pick, map routing, MuJoCo squat
  and reach, and Isaac exploration. Each test invokes the entry point
  in an empty directory, verifies the explicit onboard-only rejection,
  and checks that no artifacts were created. The skill-lab suite passed
  116 tests with EGL. The physical onboard benchmarks remain the
  executable validation paths for this work.
- The shared skill protocol now rejects returned beliefs containing
  oracle poses, world-frame poses, root pose, or detections from
  a different frame timestamp. It also rejects belief frames more
  than 250 ms old, using the existing predicate freshness window.
  Stage programs recheck each frame before issuing another command.
  Live reach checks use calibrated base-relative camera detections,
  and the navigation adapter no longer falls back to direct world
  goal or root-pose execution when host planning is unavailable.
  Packages that require a spatial snapshot still load as historical
  artifacts and are rejected at execution. Host callbacks remain
  responsible for enforcing onboard-only inputs within their own
  implementations.

## Current-frame wrist hold during placement

- Fixed-base V98 changed the optional horizontal wrist hold to act
  only during descent and only while the current frame confirms
  footprint containment. The previous variant could hold through
  five updates after a fit. V98 reproduced the guarded baseline's
  36 descent updates and 29 pauses, with a 40.1 mm minimum estimated
  bottom gap and 15.3 mm final held alignment error.
- V99 tested the same controller with a six-second placement budget.
  It lifted 151.3 mm, held for 7.57 s, and reached 29.7 mm estimated
  bottom clearance. It paused on 46 of 53 descent updates, retried
  once and ended 21.8 mm from the marker. Neither trial released.
  The longer run reached a lower clearance but still failed the
  placement alignment gate. All 122 skill-lab tests passed with EGL.
- V100 and V101 tested separate horizontal and vertical command limits
  during guarded descent, at 3 and 7 mm per frame respectively.
  V100 stopped at 37.0 mm estimated bottom clearance. V101 ran with
  the six-second placement budget and reached 5.5 mm estimated
  clearance (6.1 mm measured independently) while the marker fit was
  unavailable and the cube was 65.5 mm off-center. It held for 7.48 s
  and had no tabletop contact or release. The guard was active on
  72 of 76 descent updates. At the closest point the wrist target
  was 3.9 mm above its observed position, so commanding a wrist hold
  did not maintain adequate cube clearance under this perturbation.
  Restored the combined rate limit. Both runs failed placement
  alignment. All 122 skill-lab tests passed with EGL.
- V102 and V103 added an optional retreat during guarded descent.
  When the footprint is unavailable or the misaligned cube is too low,
  the controller holds its horizontal wrist command and raises toward
  the encoder-derived transfer height. It also avoids retrying from
  an unfitted marker center. The release gate is unchanged.
  With a six-second placement budget, V102 retreated on seven updates,
  avoided the alignment retry seen in V99, and improved final held
  XY error from 21.8 to 6.7 mm. During the last retreat the measured
  cube clearance stopped decreasing at 31.8 mm and recovered to
  35.0 mm. The cube held for 8.725 s and did not touch the table
  or release. The four-second V103 run never needed the retreat
  and reproduced V98's 15.3 mm final error. Both still first failed
  placement alignment. All 122 skill-lab tests passed with EGL.
- V104 froze the V102 controller and increased the placement budget
  to eight seconds plus a three-second descent extension. The
  shifted-marker cube touched the table 8.505 s into placement
  while misaligned, triggered the encoder grip-loss check and
  ended 72.7 mm from the marker without commanded release. In
  the nominal fixture the same configuration lost its grip after
  lifting 23.2 mm and never reached placement.
- V105 tested a 1 mm rather than 4 mm descent guard margin, keeping
  the 4 mm release margin and the V102 time budget. The smallest
  clearance at a frame with a valid release footprint worsened
  from 35.3 to 43.5 mm. The final held error doubled to 13.4 mm, and
  the cube never touched or released. Restored the 4 mm guard.
  All 122 skill-lab tests passed with EGL.
- V106 examined the nominal V104 grip loss. No thumb or middle
  contact remained at the start of lift, and the wrist had not
  risen before the grip check failed. In the shifted-marker run,
  both fingers maintained contact on opposing faces throughout
  the 400 lift steps. V106 added a wrist candidate aligned to an
  observed side face and scored solved wrist orientations by
  agreement between the calibrated pinch axis and RGB-D cube
  face normals. The same settings failed before closure in both
  fixtures. Nominal never settled, with a 25.6 mm final wrist
  error. The shifted-marker run lost object detection during
  reach. Removed the scoring change. All 122 skill-lab tests
  passed with EGL.
- V107 evaluated ending finger closure early if both monitored
  finger joints lagged their commands by more than 0.18 rad while
  moving slowly for six steps. It would then hold the detected
  finger commands through lift. Nominal never qualified and
  reproduced the 23.2 mm lift followed by encoder grip loss.
  The independent closure trace found simultaneous thumb and
  another finger contact from 0.400 to 0.900 s, but the most
  opposed contact normals were nearly perpendicular. By 0.725 s
  the middle-joint command lag was already only 0.01 rad. The
  shifted-marker case qualified at 0.835 s, held for 8.725 s,
  and ended 15.5 mm from the marker without release, versus
  6.7 mm in V102. Restored fixed closure timing and kept the
  evaluator-only closure trace. All 122 skill-lab tests passed
  with EGL during the trial.
- V108 excluded observed green-marker pixels from the grasp support
  fit and used the median depth-derived height in the dominant
  plane bin instead of its upper edge. At fixture reset the nominal
  and shifted-marker views yielded the same fitted support height
  to the reported precision, while their RGB-D cube detections
  differed laterally by 0.15 mm. With the same controller settings,
  nominal now lifted 135.6 mm and held for 7.585 s, versus 23.2 mm
  and zero hold before. Both fixtures maintained opposed finger
  contact throughout lift. The shifted-marker trial lifted 173.5 mm
  and held for 5.61 s. Both later tripped the encoder grip check
  during placement, before commanded release. Nominal lost grip
  with no tabletop contact. Shifted-marker bilateral contact
  ended about 85 ms before the cube touched down. The revised
  support fit is optional, and V102 remains the stronger
  shifted-marker held-placement result. All 122 tests passed with EGL.
- V109 initialized the transfer wrist orientation from encoder
  kinematics at the end of lift, with the existing RGB-D yaw
  adjustment applied relative to it. In shifted-marker the
  first-second peak cube slip fell from 13.2 to 6.3 mm, but
  no frame passed the footprint gate and the cube was lost
  before commanded descent. Nominal held 7.935 s versus 7.585 s
  but lost grip in placement without touching the table.
  Neither issued release. Restored the original transfer wrist
  reference. All 122 skill-lab tests passed with EGL.
- V110 tested regulating pre-descent clearance from the current
  RGB-D cube bottom and marker plane. When both fits were available,
  it requested at least 70 mm clearance and held horizontal motion
  below 55 mm. Nominal stayed above 71.5 mm measured clearance
  but lost grip after holding 7.685 s. The shifted-marker case
  still touched the tabletop at 4.085 s into placement, 30 ms
  earlier than V108, and also lost grip. Neither issued release.
  The extra clearance correction applied only before descent
  and did not protect the grip through descent and recovery.
  Restored the prior transfer controller. All 122 tests passed with EGL.
- V111 tested easing index closure by 70% over the first 0.4 s of
  placement, while preserving the thumb and middle finger commands
  and all release checks. The holding joints are already limited
  to 0.7 N·m in the calibrated actuator model, so raising servo
  gain alone would not increase their saturated torque.
  Nominal logged 27 contained footprints versus five in V108,
  and its best valid descent clearance was 32.7 mm. It ended
  13.2 mm from the marker after losing grip, with bilateral contact
  ending 100 ms before tabletop contact. Shifted-marker lost its
  grip and finished 71.5 mm away. Neither issued release.
  Index relief remains optional because results differ across
  the two fixtures. All 122 tests passed with EGL.
- V112 froze all controller settings except index relief and ran
  40% and 90% relief in both fixtures. Every run reached lift
  and subsequently lost grip during placement. None released.

  | Index relief | Fixture | Hold | Last XY error | Best clearance with valid descent footprint |
  | --- | --- | ---: | ---: | ---: |
  | 40% | Nominal | 5.695 s | 42.9 mm | 38.0 mm |
  | 40% | Shifted marker | 5.555 s | 72.4 mm | 43.7 mm |
  | 90% | Nominal | 5.370 s | 58.7 mm | 46.4 mm |
  | 90% | Shifted marker | 5.580 s | 39.4 mm | 46.3 mm |

  The 70% nominal trial in V111 reached a smaller valid clearance
  than either new setting. Across V108 and V111–V112, no relief level
  brought both fixtures closer to a controlled release. No default
  or fixture-specific setting was changed.
  The hidden-object control passed with a missing-object rejection
  before grasp motion and zero recorded object contacts.
- V113 disabled placement yaw correction with the V108 grasp.
  Nominal maintained bilateral contact for the entire six-second
  placement phase and ended 23.7 mm from the marker. No frame
  satisfied the footprint gate, so it never descended. Shifted
  marker descended and lost grip 130 ms before tabletop contact,
  ending 25.6 mm from the marker. Neither released.
- V114 permitted yaw correction only when the current fitted cube
  was within 30 mm horizontally of the current fitted marker.
  Nominal again retained bilateral contact through transfer and
  ended 19.2 mm from the marker, but never satisfied footprint
  containment. Shifted marker lost grip before tabletop contact
  and ended 42.1 mm from the marker. Neither released. The
  near-marker yaw gate remains optional. All 122 tests passed with EGL.
- V115 scored yaw corrections by projected containment of all eight
  fitted cube corners. This uses the same current RGB-D marker and
  cube fits as the release gate and retains the V114 yaw and proximity
  limits. The nominal trajectory reproduced V114, with 19.2 mm final
  held error and no valid footprint. The shifted-marker case logged
  11 valid footprints versus nine and ended 33.5 mm from the marker
  versus 42.1 mm. It still lost grip during placement and did not
  release. The initial implementation hit a SciPy single-axis rotation
  input-shape error before motion. The reruns used scalar rotation
  construction. All 122 skill-lab tests passed with EGL.
- V116 raised the optional total placement yaw limit from 0.25
  to 0.45 rad while retaining the per-update limit and footprint
  checks. Nominal requested up to 0.419 rad, reached 4.64 mm
  footprint margin, and entered descent for the first time in
  the V113–V116 near-marker yaw comparison. It held for 7.485 s,
  then lost grip during placement and ended 48.1 mm from the
  marker. Shifted marker used at most 0.226 rad and reproduced
  V115, including grip loss and zero release steps. The wider
  limit remains optional. All 122 skill-lab tests passed with EGL.
- V117 scaled each whole IK joint-position update to the existing
  per-joint rate limit during placement, preserving the direction
  of the update. Scaling applied on 12 of 141 nominal frames and
  22 of 89 shifted-marker frames. Both held longer than in V116
  (7.985 s nominal, 5.775 s shifted), but both still lost grip.
  The closest estimated clearance with a valid descent footprint
  was 84.3 mm nominal and 51.2 mm shifted. Neither produced a
  release, and shifted-marker final alignment regressed from
  33.5 to 48.9 mm. Restored the original rate limiter. All 122
  skill-lab tests passed with EGL.
- Navigation V39 retained the encoder-derived stance ankle
  orientation alongside the measured stance position, while the
  swing and pelvis references still followed the RGB-D command.
  The straight trial reached within 0.496 m of the marker before
  falling. The off-axis trial lost the floor estimate after
  0.960 s, 0.891 m from its goal. Neither touched a wall or reached
  the arrival region. The blocked control passed with zero steps
  and 4.75 mm drift. Restored the previous orientation references.
  All four focused navigation tests passed.
- Navigation V40 added a fallback floor fit when no near-horizontal
  plane is found in the base frame. It admits steep RGB-D planes
  only when their height agrees with the current encoder-derived
  sole geometry. Planes outside the existing tilt envelope can
  inform balance but cannot authorize a step. Replaying prior
  failure frames recovered the floor in two of three cases. A
  rendered-camera regression also recovered the floor for a
  48-degree body pitch. In physical trials with V33's controller,
  the straight run retained perception through the earlier
  floor-loss point, then fell at 0.401 m from goal. The off-axis
  run fell with 0.854 m remaining. Neither touched a wall.
  The blocked run passed with zero steps and 4.75 mm drift.
- Navigation V41 tested predicting tilt 120 ms ahead using the
  RGB-D estimate and its filtered rate. A predicted tilt above
  0.22 rad switched to stance recovery and swing landing, with
  a tighter limit for resuming. With the same landing controller,
  the straight prediction and instantaneous-limit control were
  identical and fell 0.446 m short. The off-axis prediction
  entered recovery after 52 walking ticks versus 72 in its
  control and spent 20 ticks commanding swing landing. It came
  within 0.666 m versus 0.735 m in the control, but still fell.
  The blocked episode passed. Restored the instantaneous limit.
  All four focused navigation tests passed.
- Navigation V42 used a bounded multi-iteration leg IK solve for
  swing landing instead of a single 35 mm downward update. In
  the straight case the swing foot still never regained contact
  after recovery began. The closest approach improved from
  0.446 to 0.411 m, but the robot fell. In the off-axis case,
  double support returned four ticks after the transition in
  both the control and V42. Both still fell at 1.64 s, after a
  closest approach of about 0.735 m. The blocked control passed.
  Restored the previous landing update. The off-axis trace shows
  that regaining contact alone was insufficient to arrest the
  fall. All four focused navigation tests passed.
- Navigation V43 applied bounded ankle pitch and roll correction
  from RGB-D tilt and tilt rate while the existing support controller
  was recovering. Only the ankle of a foot estimated to be within
  25 mm of the floor was adjusted. The off-axis run fell at the same
  1.64 s as its control after ten correction ticks. The straight run
  fell after 21 correction ticks, with closest approach regressing
  from 0.446 to 0.466 m. The blocked route passed with 4.75 mm drift
  and zero step commands. Removed this ankle correction. All four
  focused tests passed.
- Navigation V44 tested swing landing toward a capture-point
  estimate from encoder-derived center-of-mass motion relative
  to the stance foot and the RGB-D floor attitude. The horizontal
  landing correction was bounded to 80 mm and followed the heading
  of the cleared step. It ran on 21 straight recovery ticks and
  two off-axis ticks. Straight fell after a closest approach of
  0.464 m versus 0.446 m in its control, and the off-axis trajectory
  was identical to the control. The blocked route passed. Removed
  this recovery experiment. All four focused tests passed.
- Navigation V45 previewed the next stance and swing legs when the
  checkpoint's six-frame reference crossed a gait phase boundary.
  The preview used only the current measured ankles and the current
  cleared travel direction. The first run hit a vector-shape error
  in the horizontal landing offset, which was fixed before rerunning.
  Both walking runs still fell. Closest distances were 0.576 m
  straight and 0.787 m off-axis, versus 0.401 m and 0.735 m in V40.
  The blocked control passed. Restored the prior phase reference.
  All four focused navigation tests passed.

- Navigation V46 tested the same 55 mm swing stride in the
  straight, off-axis, and blocked trials using the documented
  range-braking controller. Both walking layouts retained floor
  perception and avoided wall contact, but fell at closest
  approaches of 0.575 m straight and 0.631 m off-axis. The
  blocked control passed with 4.75 mm displacement and zero
  wall contacts. The 100 mm shared default remains. All 122
  regression tests passed with EGL.

- Navigation V47 anchored stance and swing references to the
  encoder-derived ankle poses with the V46 stride. Straight
  entered the arrival region at 0.795 m/s and reached 0.277 m
  from the marker, but never settled and fell. Off-axis fell
  after reaching 0.766 m. V48 added the existing weight-transfer
  gate. It waited 70 ticks in straight and 56 in off-axis.
  Both fell and closest approaches regressed to 0.905 m and
  0.796 m, respectively. Both blocked controls passed with
  under 5 mm displacement, and none of the six trials touched
  a wall. No controller code changed in these comparisons.

- Navigation V49 enabled range-based support torque blending
  on the V47 anchored-foot configuration. The straight trial
  blended for 32 ticks and came within 0.206 m, but its
  arrival-entry speed increased from 0.795 to 1.272 m/s
  and it fell without settling. Off-axis never activated the
  blend and reproduced the V47 fall at a closest approach of
  0.766 m. The blocked control passed with 4.75 mm displacement.
  There were no wall contacts. This blend did not brake the
  straight trial and it did not address the earlier off-axis
  instability. No controller code changed in this comparison.

- Navigation V50 used current head-camera marker range rate to
  advance the swing landing during braking, bounded by the current
  cleared forward target and an 80 mm correction limit. The
  correction ran on 16 straight ticks. Closest approach improved
  from 0.277 to 0.259 m, but arrival-entry speed increased from
  0.795 to 0.845 m/s and the trial fell without settling.
  Off-axis never activated the correction and reproduced the
  0.766 m closest approach and fall. The blocked control passed
  with 4.75 mm displacement. No trial touched a wall. The change
  is optional via `--brake-foot`. All 122 tests passed with EGL.

- Navigation V51 and V52 lowered the body-yaw limit of V47
  from 0.55 rad to 0.12 and 0.28 rad, using each limit across
  all layouts. At 0.12 rad, off-axis improved from a closest
  approach of 0.766 to 0.583 m but fell. Straight fell with
  0.317 m remaining at its closest point and never entered the
  arrival region. At 0.28 rad, off-axis lost its floor estimate
  at a closest approach of 0.864 m. Straight never hit the
  limit and reproduced V47. Both blocked controls passed with
  4.75 mm displacement. None of the six trials touched a wall.
  The comparisons used existing controller parameters.

- Navigation V53 placed the anchored swing foot at the
  floor height estimated from head RGB-D, using the current
  encoder-derived sole offset. Straight came within 0.166 m,
  but entered at 1.605 m/s and fell without settling.
  Off-axis stayed upright for 158 ticks versus 117 in V47
  but came within only 0.844 m and still fell. The blocked
  control passed with 4.75 mm displacement. There were no
  wall contacts. The change is optional via `--floor-landing`.
  All 122 regression tests passed with EGL.

- Navigation V54 doubled the V53 startup torque ramp from
  20 to 40 ticks in all three layouts. Neither walking
  trial entered the arrival region. Straight fell after a
  closest approach of 0.668 m, versus 0.166 m in V53.
  Off-axis came within 0.750 m but fell after 115 ticks,
  versus 158 in V53. The blocked control passed with 4.75 mm
  displacement. No trial touched a wall.

- Navigation V55 reduced walk-speed reference from 0.30 to
  0.18 m/s on V53. Straight stayed upright for 149 ticks
  versus 82 but fell with a closest approach of 0.622 m.
  Off-axis fell after 106 ticks versus 158, reaching within
  0.895 m. The blocked control still passed with 4.75 mm
  displacement. No trial touched a wall.

- Navigation V56 used a 0.25 m/s² deceleration assumption
  instead of 0.50 in V47's camera-range stopping distance.
  Straight fell after 93 ticks and came within 0.395 m,
  compared with 87 ticks and 0.277 m in V47. Off-axis fell
  after 120 ticks at a closest approach of 0.767 m.
  The blocked control passed with 4.75 mm displacement.
  No trial touched a wall. The shared 0.50 m/s² default
  remains. All 123 regression tests passed with EGL.

- Navigation V57 supplied the camera-derived yaw rate to
  the gait policy on V47. Straight came within 0.227 m but
  entered at 1.086 m/s and fell. Off-axis came within
  0.720 m and fell after 98 ticks. V58 instead inferred
  the swing foot from encoder-derived sole heights. It
  overrode the phase on 23 straight and 15 off-axis ticks.
  Both fell at closest approaches of 0.450 and 0.764 m,
  respectively. Both blocked controls passed with 4.75 mm
  displacement, and none of the six trials touched a wall.
  These comparisons used existing controller options.

- Navigation V59 reserved at least 15% torque blend for
  support during walking, distributing support over soles
  selected using floor attitude and robot kinematics.
  Straight lost the floor estimate after 100 ticks at a
  closest approach of 0.393 m. Off-axis fell after 87 ticks
  and came within 0.928 m. Both were farther from the goal
  than in V47. The blocked control passed with 4.75 mm
  displacement. No trial touched a wall. The blend is
  optional. All 123 tests passed with EGL.

- Navigation V60 applied 15% of the floor-based support torque
  additively while keeping the gait joint reference and startup
  ramp. Straight fell at a closest approach of 0.605 m.
  Off-axis fell at 0.843 m, closer than V59's 0.928 m
  but farther than V47's 0.766 m. Neither entered the arrival
  region. The blocked control passed with 4.75 mm displacement.
  No trial touched a wall. All 123 regression tests passed.

- Navigation V61 and V62 changed the 480 ms swing period of
  V47 to 640 and 400 ms respectively. With 640 ms, straight
  remained upright for 197 ticks, entered the arrival region
  at 1.554 m/s, and eventually fell. Off-axis fell after 81
  ticks at a closest approach of 0.790 m. At 400 ms, straight
  fell before arrival at 0.391 m, and off-axis lasted 151
  ticks before falling at a closest approach of 0.782 m.
  Both blocked controls passed, and no trial touched a wall.
  The shared 480 ms default remains. All 123 tests passed.

- Navigation V63 interpolated the swing period from 640 ms
  at zero turn to 400 ms at 0.35 rad of camera-derived
  heading demand, with a continuous gait phase. Median
  walking periods were 607 ms straight and 553 ms off-axis.
  Straight entered the arrival region at 2.223 m/s and fell.
  Off-axis fell after 121 ticks at a closest approach of
  0.814 m. The blocked control passed with 4.75 mm displacement
  and no trial touched a wall. The shared adaptation remains
  optional. All 123 regression tests passed with EGL.

- Navigation V64 shortened the camera planning interval from
  eight to two ticks on the V63 adaptive swing controller.
  Straight fell at a closest approach of 0.336 m without
  entering the arrival region. Off-axis improved from 0.814
  to 0.741 m but fell. V65 used the faster planning interval
  with V47's fixed swing cadence. Straight entered at
  1.456 m/s and fell after coming within 0.245 m. Off-axis
  came within 0.755 m and fell. Both blocked controls passed,
  and no trial touched a wall. No controller code changed.

- Navigation V66 paused stepping and entered the existing
  support recovery when the camera-derived stopping distance
  exceeded remaining approach room. It resumed only after
  observed closing speed fell below the restart threshold.
  Straight paused for 16 ticks starting 0.700 m from the
  marker, then fell at a closest approach of 0.358 m.
  It never entered the arrival region. Off-axis did not
  trigger the pause and reproduced V65. The blocked control
  passed with 4.75 mm displacement and no trial touched a wall.
  All 123 regression tests passed with EGL.

- Navigation V67 enabled the existing swing-landing assist
  during V66's braking pause. In V66, straight had both feet
  on the floor for five pause ticks, yet evaluator speed
  increased from 1.02 to 1.48 m/s across the pause. With
  landing assist, straight regained double support for three
  pause ticks and fell 0.369 m from the goal at its closest.
  V68 also used floor-relative landing height during gait.
  Straight regained double support for two pause ticks and
  fell at 0.408 m. Off-axis never triggered either pause
  and fell at 0.755 and 0.788 m. Both blocked controls passed
  and no trial touched a wall. These used existing options.

- Navigation V69 used marker bearing and camera-derived
  closing speed to add bounded horizontal braking during
  V66's pause. Evaluator speed initially fell from 1.02 to
  0.93 m/s before rising to 1.25 m/s at the fall, versus
  1.48 m/s at the end of V66's pause. Straight reached
  0.423 m from the goal and never entered the arrival region.
  Off-axis did not trigger the pause and reproduced V66.
  The blocked control passed and no trial touched a wall.
  All 123 regression tests passed.

- Navigation V70 and V71 reduced V53's 45 mm anchored swing
  clearance to 25 and 35 mm. At 25 mm both walking trials
  fell farther from the marker than at 35 mm. At 35 mm straight
  came within 54 mm but entered at 1.190 m/s and fell. Off-axis
  stayed upright for 234 ticks and came within 0.491 m before
  falling. The 35 mm setting did not reduce the count of
  walking ticks without floor contact compared with V53.
  Both blocked controls passed, and no trial touched a wall.
  All 123 regression tests passed with EGL.

- Navigation V72 combined the 35 mm swing clearance and
  floor-relative landing from V71 with the two-tick planning
  cadence and visual braking pause from V69. Straight suffered
  a fall after eight pause ticks, with a closest approach of
  0.658 m. Off-axis paused for 14 ticks and fell at 0.732 m.
  V73 kept the same controller but restored the eight-tick camera
  planning cadence. Both paused for 11 ticks and still fell.
  Closest approaches were 0.392 m straight and 0.371 m off-axis.
  Neither entered the arrival region. Both blocked controls
  passed and no trial touched a wall. No controller code changed.

- Navigation V74 delayed starting the braking stance while
  onboard kinematics and RGB-D floor height indicated an
  airborne foot, with an eight-tick limit and a current
  clear-path command required. Straight delayed five ticks
  and fell at 0.385 m closest range. Off-axis delayed eight
  ticks and fell at 0.516 m, compared with 0.371 m in V73.
  The blocked control passed with zero delay and no trial
  touched a wall. All 123 regression tests passed with EGL.

- Navigation V75 and V76 used 180 and 240 mm stance widths
  with V71's floor-relative landing and 35 mm swing clearance.
  At 180 mm, straight and off-axis fell with closest ranges of
  0.482 and 0.785 m. At 240 mm, those ranges were 0.666 and
  0.857 m. Both widths were worse than V71's 210 mm reference.
  Both blocked controls passed with 4.75 mm displacement and
  no trial touched a wall. The shared 210 mm default remains.
  All 123 regression tests passed with EGL.

- Navigation V77 shifted the swing landing laterally toward
  the body lean estimated from the RGB-D floor normal, bounded
  to 30 mm. Straight entered at 1.452 m/s and fell after a
  closest approach of 84 mm. Off-axis fell after 85 ticks,
  with 0.798 m remaining at its closest point. Both reached the
  30 mm offset limit and both were worse than V71. The blocked
  control passed with 4.75 mm displacement and no trial
  touched a wall. All 123 tests passed with EGL.

- Navigation V78 projected lateral body lean 80 ms forward
  using the filtered RGB-D tilt rate and halved the landing
  correction cap to 15 mm. Both walking layouts reached the
  new cap. Straight entered at 1.640 m/s and fell after
  coming within 0.120 m. Off-axis fell 0.803 m from the goal
  at its closest point. Neither improved on V77. The blocked
  control passed with 4.75 mm displacement and no trial
  touched a wall. All 123 regression tests passed with EGL.

- Navigation V79 guided the lateral pelvis reference toward
  the current encoder-derived stance ankle relative to the
  kinematic center of mass, bounded to 55 mm. Straight fell
  with a closest approach of 0.472 m. Off-axis lost the floor
  estimate after 92 ticks, with a closest approach of 0.986 m.
  Both were worse than V71. The blocked control passed with
  4.75 mm displacement, and no trial touched a wall.
  All 123 tests passed with EGL.

- Navigation V80 retried a failed floor fit with denser
  samples of the same RGB-D frame. A floor found only on
  retry was used for support recovery and could not authorize a
  step. On V79's off-axis run it recovered the floor at
  tick 92; at tick 96 neither sampling rate found any floor
  candidates. Closest approach remained 0.986 m. Straight
  reproduced V79's fall and the blocked control passed.
  All 123 regression tests passed with EGL.

- Navigation V81 updated floor attitude every 40 ms instead
  of 80 ms on V71, preserving the angular-rate filter time
  constant and leaving route planning cadence alone. Straight
  fell with a closest approach of 0.662 m. Off-axis lost the
  floor estimate after 136 ticks, at a closest approach of
  0.915 m. Both regressed relative to V71. The blocked
  control passed with 4.65 mm displacement and no trial
  touched a wall. All 123 regression tests passed.

- Navigation V82 blended 55% of each current floor-attitude
  update at the original 80 ms interval. Straight entered
  the arrival region at 1.088 m/s, down from 1.190 m/s in V71,
  but fell with a closest approach of 0.192 m. Off-axis fell
  after 64 ticks with 0.884 m remaining at its closest point.
  The blocked control passed with 14.8 mm displacement,
  versus 4.75 mm in V71. No trial touched a wall.
  The default gain remains 1. All 123 regression tests passed.

- Navigation V83 and V84 tested 35 and 70 mm forward
  stride limits with V71's 35 mm swing clearance. At 35 mm
  both fell before the arrival region, at closest ranges of
  0.594 and 0.775 m. At 70 mm straight entered at
  0.768 m/s, down from 1.190 m/s in V71, then fell.
  Off-axis fell at a closest approach of 0.778 m.
  Both blocked controls passed and no trial touched a wall.
  These comparisons used existing options.

- Navigation V85 combined V84's 70 mm stride with the
  visual braking pause. V86 also enabled swing landing
  assistance. Straight paused for 29 and 24 ticks, entered
  at 1.217 and 1.248 m/s, and fell. Both entry speeds were
  higher than V84's 0.768 m/s. Off-axis did not trigger the
  pause and reproduced V84 in both comparisons. Both
  blocked controls passed with 4.75 mm displacement. No trial
  touched a wall. The comparisons used existing options.

- Navigation V87 moved the pelvis reference backward along
  the cleared heading as camera-derived stopping room
  decreased, while retaining the foot trajectory. Straight
  reached the 70 mm correction limit, entered at 0.822 m/s
  versus 0.768 m/s in V84, and fell. Off-axis received
  under 3 mm of correction and reproduced the earlier
  failure within 2 mm of closest range. The blocked control
  passed and no trial touched a wall. All 123 tests passed.

- Navigation V88 scaled swing clearance down as the range
  controller shortened steps, retaining at least 45% of
  the baseline clearance. Straight entered at 0.752 m/s
  versus 0.768 m/s in V84 and fell after coming within
  0.156 m. Off-axis fell at 0.779 m, within 1 mm of V84.
  The blocked control passed and no trial touched a wall.
  All 123 regression tests passed with EGL.

- Navigation V89 reduced the assumed braking deceleration from
  0.50 to 0.25 m/s² on V84 so the controller reserved more distance
  from the current RGB-D range and range rate. Straight entered at
  0.745 m/s versus 0.768 m/s and fell after coming within 0.164 m.
  Off-axis fell at 0.793 m versus 0.778 m. The blocked control
  passed with 4.75 mm displacement. No trial touched a wall.
  This comparison used existing options and one shared setting
  across all layouts.

- Navigation V90 added the existing forward swing-foot braking
  adjustment to V89. Straight entered at 0.766 m/s and fell after
  coming within 0.171 m. Off-axis fell at 0.793 m. The blocked
  control passed with 4.75 mm displacement. No trial touched a wall.
  The adjustment increased straight entry speed and did not recover
  balance in either walking layout.

- Navigation V91 and V92 changed V89's swing period from 480 ms
  to 440 and 560 ms respectively. All four walking trials fell
  before reaching the 0.30 m arrival region. The 440 ms period
  reached 0.434 m straight and 0.811 m off-axis. The 560 ms period
  reached 0.640 m straight and 0.823 m off-axis. Off-axis stopped
  receiving step authorizations before both falls, while straight
  was still receiving them. Both blocked controls passed with
  4.75 mm displacement. No trial touched a wall. The shared
  480 ms default remains.

- Navigation V93 combined a 0.08 gait ankle gain from depth-based
  floor attitude with marker-bearing yaw-rate feedback on V89.
  Straight entered at 0.559 m/s versus 0.745 m/s and fell at a
  closest approach of 0.264 m. Off-axis fell at 0.437 m versus
  0.793 m. V94 enabled only ankle feedback. Straight entered at
  1.389 m/s and fell, and off-axis fell at 0.780 m. V95 used only
  yaw-rate feedback. Both fell before arrival, at 0.373 and
  0.617 m. All three blocked controls passed with 4.75 mm
  displacement. None of the nine trials touched a wall.

- Navigation V96 added encoder and RGB-D floor-based swing
  landing in the stop transition to V93. At straight arrival,
  the estimated sole heights were −8.9 and 89.2 mm. The landing
  correction ran for 16 ticks, but straight fell at 0.261 m
  after entering at the same 0.559 m/s. Off-axis lost vision
  of the target before arrival, received only two landing ticks
  and fell at the same 0.437 m closest range. V97 instead added
  8% support compensation during gait. Both fell before arrival
  at 0.414 and 0.674 m. Both blocked controls passed and none of
  the six trials touched a wall.

- Navigation V98 added a range-rate-triggered braking pause to
  V93. V99 also added horizontal visual support braking and
  waited briefly for swing landing when the current frame allowed
  stepping. Straight paused for 16 and 40 ticks and fell at
  0.397 and 0.402 m, outside the arrival region in both cases.
  Off-axis paused for 38 and 36 ticks and got closer than V93
  (0.223 and 0.205 m versus 0.437 m), but entered the arrival
  region at 1.227 and 1.160 m/s and fell without settling. Its
  evaluator speed at the first pause was 0.732 and 0.523 m/s,
  respectively. Both blocked controls passed with 4.75 mm
  displacement. No trial touched a wall.

- Navigation V100 logged a planar speed estimate from the nearest
  RGB-D floor-relative sole, encoder joint rates, and camera-derived
  body angular rate. It was available for 97 of 99 straight and
  93 of 100 off-axis matched ticks. Against the time-matched
  evaluator, median absolute errors were 0.267 and 0.172 m/s,
  versus 0.282 and 0.194 m/s for positive marker closing speed on
  the same ticks. At the first braking pause the sole estimate
  spiked to 2.40 and 2.88 m/s, while the evaluator measured 1.24
  and 0.52 m/s after advancing the tick. Proximity to the floor
  alone gave unreliable speed estimates at the braking transition.
  The estimate remains diagnostic. Both walking trials reproduced
  V99's falls and the blocked control passed again.

- Navigation V101 required the same sole near the observed floor for
  three consecutive ticks and took the median of those encoder-derived
  speed estimates. Only 18 of 99 straight and 9 of 100 off-axis ticks
  qualified. Neither first braking pause had an estimate. On the
  matched ticks, absolute median speed error was 0.729 and 0.358 m/s
  versus 0.498 and 0.446 m/s for the unfiltered sole estimate.
  The filter was removed because it was unavailable at the transition
  and worsened straight accuracy. Both driving outcomes reproduced
  V100, the blocked control passed, and all 124 regression tests passed.

- Navigation V102 and V103 shortened V99's planning period
  from 160 ms to 80 and 40 ms. The minimum straight and off-axis
  ranges were 0.316 and 0.500 m at 80 ms, and 0.517 and 0.220 m
  at 40 ms. The latter off-axis trial entered at 1.300 m/s.
  V104 and V105 repeated the comparison with yaw-rate and range-rate
  decay scaled to preserve the 160 ms filter time constants.
  Closest ranges were 0.361 and 0.386 m at 80 ms, and 0.396
  and 0.751 m at 40 ms. All eight walking trials fell and
  all four blocked controls passed. No trial touched a wall.
  The rate scaling is retained so replanning cadence can be
  tested independently of the filter time constants. All 124
  regression tests passed with EGL.

- Navigation V106 and V107 lowered V93's walking reference
  from 0.30 m/s to 0.22 and 0.26 m/s. Both speeds fell before
  arrival in both walking layouts. Closest ranges were 0.550
  and 0.886 m at 0.22 m/s, and 0.751 and 0.757 m at 0.26 m/s,
  for straight and off-axis respectively. Both blocked controls
  passed with 4.75 mm displacement. No trial touched a wall.

- Stage programs with authored navigation waypoints now return
  `onboard_navigation_unavailable` before the protocol samples
  or commands motion. The legacy primitive moves the pelvis
  toward an episode coordinate without checking current RGB-D
  clearance. A valid version-three package verifies that this
  path fails closed before the host advances.

- Navigation V108 gated each swing on current sole height and
  encoder-derived lateral support on V93. Both walking layouts
  waited 80 ticks and fell at 0.900 and 0.838 m. V109 instead
  guided the pelvis toward the stance foot. Straight entered
  at 0.215 m/s versus 0.559 m/s in V93, then fell at 0.295 m.
  Off-axis fell at 0.696 m versus 0.437 m. Both blocked
  controls passed with 4.75 mm displacement and no trial
  touched a wall. Neither option becomes the baseline.

- Floor estimation and step planning now share the depth and
  camera intrinsics input check. Missing or non-image depth,
  invalid intrinsics shape, zero focal length, and nonfinite
  calibration produce no floor estimate or step. All 130
  regression tests passed with EGL.

- Navigation V110 added swing landing assistance to V109.
  Straight applied nine landing updates after arrival, then
  reissued stepping when the observed range crossed the arrival
  threshold and fell. V111 also held the stop for 400 ms after
  the latest arrival command, using only control timing. Straight
  issued 88 step ticks instead of 96, but still fell at the same
  0.295 m minimum range with zero settled arrival time. Both
  off-axis trials reproduced V109's fall at 0.696 m. Both blocked
  controls passed, and none of the six trials touched a wall.
  The experimental stop timer was removed.

- Navigation V112 added a lateral swing-landing offset from
  current RGB-D body lean to V109. V113 used an 80 ms lean
  prediction from the camera-derived angular rate and the
  smaller 15 mm correction cap. Both layouts reached the caps.
  Straight fell before arrival at 0.385 and 0.388 m versus
  0.295 m in V109. Off-axis fell at 0.774 and 0.727 m versus
  0.696 m. Both blocked controls passed with 4.75 mm
  displacement. No trial touched a wall. These comparisons
  used existing options with no layout-specific settings.

- Navigation V114 required estimated sole clearance within
  25 mm of the camera-derived floor before applying a support
  wrench during recovery or gait support. With V110's landing
  assistance, straight omitted the wrench for 13 physics
  substeps and fell at 2.200 s versus 2.100 s. It reached the
  same 0.295 m minimum range and never settled. Off-axis fell
  at the same 0.696 m closest range. The blocked control passed
  and no trial touched a wall. The proximity check is retained.
  All 130 regression tests passed with EGL.

- Navigation V115 resets the recovery velocity estimate whenever
  the inferred supporting sole set changes or becomes empty.
  Differencing offsets across a change of support centroid
  otherwise mixes stance changes into the braking velocity.
  Straight and off-axis reproduced V114's 0.295 and 0.696 m
  minimum ranges and falls, with identical peak brake commands
  and durations. The blocked control passed and no trial
  touched a wall. All 130 regression tests passed with EGL.

- Navigation V116 and V117 changed the recovery interpolation
  from 500 ms to 200 and 800 ms on V115. Straight entered at
  the same 0.215 m/s and fell with the same 0.295 m minimum
  range. The fall occurred at 2.200 and 2.220 s respectively,
  with no settled arrival in either trial. Off-axis reproduced
  the fall at 0.696 m for both settings. Both blocked controls
  passed, no trial touched a wall, and the 500 ms recovery
  interpolation was restored.

- Navigation V118 increased the swing landing correction cap
  from 35 to 60 mm on V115. V119 also lowered the activation
  threshold from 25 to 12 mm. Straight had both feet in
  evaluator-measured floor contact for two of eight arrival
  ticks, up from one of eight, and fell at 2.260 s versus
  2.200 s. The closest range remained 0.295 m and neither
  settled. Off-axis reproduced the fall at 0.696 m. Both
  blocked controls passed and no trial touched a wall.
  The original landing bounds were restored.

- Navigation V120 limited each horizontal recovery acceleration
  component using the center of pressure from the existing
  nonnegative sole load solve, without increasing or reversing the
  request. The limit changed the command by more than 0.05 m/s²
  on 55 straight and 15 off-axis physics substeps. Straight fell
  at 2.240 s versus 2.200 s in V115, and neither trial settled.
  Closest ranges remained 0.295 and 0.696 m. The blocked control
  passed and no trial touched a wall. The experimental clamp
  was removed.

- Navigation V121 and V122 changed the anchored swing stride
  limit from 70 mm to 50 and 90 mm on V115. At 50 mm, straight
  entered at 0.851 m/s versus 0.215 m/s and fell at a minimum
  range of 0.226 m. Off-axis fell at 0.897 m. At 90 mm both
  fell before arrival, at 0.478 and 0.715 m respectively.
  Both blocked controls passed with 4.75 mm displacement and
  no trial touched a wall. The 70 mm comparison setting remains.

- Navigation V123 and V124 changed the support-to-gait torque
  ramp from 400 ms to 200 and 700 ms on V115. At 200 ms the
  minimum goal ranges were 0.726 m straight and 0.759 m
  off-axis. At 700 ms they were 0.517 and 0.740 m. All four
  fell before arrival, versus V115's 0.295 and 0.696 m minimum
  ranges. Both blocked controls passed with 4.75 mm displacement
  and no trial touched a wall. The shared 400 ms ramp remains.

- Navigation V125 and V126 capped the body yaw reference at
  0.20 and 0.35 rad, down from 0.55 rad on V115. The camera-derived
  travel direction still determined the step. Straight entered
  at 0.553 and 0.568 m/s versus 0.215 m/s in V115, and fell.
  Off-axis fell at 0.799 and 0.699 m versus 0.696 m.
  Both blocked controls passed with 4.75 mm displacement and
  no trial touched a wall. The original yaw limit remains.

- Navigation V127 and V128 updated the RGB-D floor estimate
  every 40 and 20 ms instead of every 80 ms on V115, with the
  camera planning interval unchanged. At 40 ms both fell
  before arrival at 0.646 and 0.846 m. At 20 ms straight fell
  at 0.530 m, and off-axis improved from 0.696 to 0.571 m
  before falling. Both blocked controls passed with under 5 mm
  displacement, and no trial touched a wall. The 80 ms floor
  update remains the shared comparison setting.

- Navigation V129 and V130 accepted 35% and 65% of each
  floor-attitude correction at the 20 ms cadence of V128.
  The 35% setting fell at 0.495 m straight and 0.637 m
  off-axis, versus 0.530 and 0.571 m in V128. The 65% setting
  fell at 0.635 and 0.842 m. None of the four walking trials
  entered the arrival region. Both blocked controls passed
  with under 5 mm displacement, and no trial touched a wall.
  The existing attitude filter settings remain.

- Navigation V131 enabled turn-dependent swing timing on V115.
  Both fell before arrival, at 0.321 m straight and 0.661 m
  off-axis versus 0.295 and 0.696 m in V115. V132 combined the
  same swing timing with 20 ms floor updates. Closest ranges
  worsened to 0.675 and 0.877 m. The straight trial displaced
  2.678 m before falling despite getting no closer than 0.675 m
  to the target. Both blocked controls passed and no trial
  touched a wall. The fixed swing period remains the comparison.

- Navigation V133 enabled the camera-triggered braking pause on
  V115. The straight and off-axis runs fell at 0.441 and 0.695 m.
  V134 added visual braking support and briefly allowed the
  current swing to finish. Straight reached 0.055 m but entered
  at 1.040 m/s and fell. Off-axis reproduced V115's fall at 0.696 m.
  V135 spread body yaw references over the 100 ms policy prediction
  horizon. Straight entered at 1.337 m/s and fell at 0.270 m.
  Off-axis fell at 0.737 m. All three blocked controls passed
  and no trial touched a wall. The experimental turn ramp was
  removed.

- Navigation V136 and V137 increased V134's slowdown radius
  from 0.70 to 0.85 and 1.00 m. At 0.85 m, straight reproduced
  the 1.040 m/s arrival and fall at 55 mm. At 1.00 m, straight
  entered at 0.920 m/s and fell at 0.292 m. Off-axis lost the
  RGB-D floor estimate at a closest range of 0.706 m. V138
  instead increased the raw closing-speed clip from 0.8 to
  1.5 m/s. The peak camera-derived estimate rose from 0.771
  to 0.931 m/s, but straight still entered at 1.037 m/s and
  fell. Off-axis reproduced the baseline fall. All blocked
  controls passed and no trial touched a wall. The original
  speed clip and slowdown radius remain.

- Navigation V139 retried V137's failed off-axis floor fit at
  half depth resolution. Both sampled fits had less than 25%
  inlier support at tick 128. The same saved head RGB-D frame
  fit at full resolution with 14,552 of 14,854 candidates
  and an estimated vertical component of 0.655. V140
  added the full-resolution retry to the optional recovery
  path, still withholding gait steps on the recovery frame.
  Off-axis recovered the floor once, then fell one tick later
  at the unchanged 0.706 m closest range. Straight reproduced
  its prior fall and both blocked controls passed with zero
  wall contacts. The optional retry is retained.

- Navigation V141 and V142 stopped authorizing steps above
  0.22 and 0.38 rad of camera-estimated body tilt on V115.
  The lower limit stopped straight outside the arrival
  region and it fell at 0.453 m. The higher limit reproduced
  the straight arrival speed of 0.215 m/s and fall at 0.295 m.
  Both off-axis runs fell at about 0.696 m. V143 also clears
  the cached step when a dense floor retry is needed, so a
  later floor estimate cannot resume walking before a fresh
  clearance check. It reproduced V140's straight and off-axis
  falls. All three blocked controls passed, no trial touched
  a wall, and all 130 regression tests passed.

- Navigation V144 reduced the gait speed multiplier from 1.0
  to 0.30 as RGB-D tilt rose from 0.12 to 0.35 rad. V145
  used an 80 ms prediction from the camera-derived tilt rate
  for the same scaling. V144 straight entered at 0.467 m/s
  versus 0.215 m/s in V115 and fell. V145 straight fell before
  arrival at 0.366 m. Off-axis fell at 0.709 and 0.730 m versus
  0.696 m in V115. Both blocked controls passed and no trial
  touched a wall. The experimental tilt scaling was removed.

- Navigation V146 tried lowering both legs during recovery
  when both encoder-derived soles were above the RGB-D floor.
  It reproduced V115's falls. V147 and its single-leg control
  V148 then used the V93 gait without stance-guided pelvis
  motion. Straight never met the dual-landing criterion and
  fell at 0.261 m under both controllers. Off-axis met the
  criterion for three ticks and fell at 0.437 m under both.
  All three blocked controls passed and no trial touched a
  wall. Single-leg landing remains active, with a trace count
  for ticks when both soles meet the landing criterion.

- Navigation V149 added bounded ankle feedback from RGB-D
  tilt and tilt rate during the stop recovery. Straight fell
  at the same 0.295 m minimum range and 2.200 s as V115.
  Off-axis fell at 0.696 m, one tick earlier. The blocked
  control passed and no trial touched a wall. The experimental
  ankle correction was removed.
- Protocol stage execution also rejects the legacy
  `move_root_world` primitive before issuing motion. It
  accepts a programmed root position without a current
  clearance check. A second valid package regression shows
  this path stops before sampling or advancing the host.
  All 131 skill-lab tests passed.

## Free-standing manipulation baseline

- V118 added an optional unmounted G1 fixture. It initializes the
  calibrated leg stance at sole height, derives body tilt from live
  head-camera depth, and distributes gravity support over estimated
  sole contacts using the robot model and joint encoders. The
  evaluator alone reads root drift, contact and falls. The nominal
  run stopped in the above-object phase at 2.05 s after seeing
  only 29 floor candidates, fewer than the 40 needed for a fit.
  It had drifted 281 mm, made four object-contact steps, and
  never lifted. A rerun reproduced the result and saved the failure
  RGB-D frame and encoder snapshot. The fixed-base hidden-object
  control still rejected before motion. All 122 tests passed with EGL.
- V119 added optional horizontal stance feedback from the
  encoder-derived center of mass relative to the estimated
  supporting soles. It adjusted both the force direction and
  the center-of-pressure target. Nominal drift fell from 281 to
  15.9 mm. The shifted-marker run also drifted 15.8 mm. Both
  stayed upright with floor estimates at all 140 updates
  through seven seconds. Neither settled the reach. Final
  physical wrist errors of 100 and 101 mm matched the IK
  residuals, and both solves hit the wrist-roll limit. The
  next constraint is arm reach feasibility in the standing
  posture. Both runs had zero lift. All 122 tests passed with EGL.
- V120 expressed the grasp wrist orientation and fingertip
  offset in the leveled frame estimated from RGB-D. Balance held
  through all 140 updates in both fixtures, with about 16 mm
  root drift and final pelvis pitch within 1.8 degrees.
  Reach residuals grew to 202 mm nominal and 155 mm shifted
  marker, and both still hit the wrist-roll limit. The close
  agreement between measured and IK errors, combined with the
  small body tilt, points to the arm pose solve as the next
  issue to address. Restored the previous wrist frame and kept
  evaluator-only final root height and attitude. All 122 tests
  passed with EGL.
- V121 restarted each reach IK candidate from the current encoders,
  preceding joint command, and joint-range midpoint. Candidate
  ranking also accounted for solved angular error. Alternate
  seeds won on ten updates in each fixture. Neither reach
  settled, and both reproduced V119's roughly 100 mm residual,
  wrist-roll limit and 16 mm base drift. Multiple initial
  configurations did not resolve the reach geometry under the
  tested orientation targets. Restored the previous solver.
  All 122 skill-lab tests passed with EGL.
- V122 tested identical ±0.2 rad grasp-pitch settings on both
  free-standing fixtures. At +0.2 rad, final reach error decreased
  to 61.4 mm nominal and 67.8 mm shifted marker, but neither
  settled. At −0.2 rad, final IK error dropped below 0.1 mm in
  nominal while the physical error was 35.1 mm. The nominal
  camera then lost the cube. Shifted marker stopped at 26.6 mm
  physical error, just outside the 25 mm gate. Both negative
  pitch runs recorded more than 220 object-contact steps before
  closure, and neither lifted. A zero-pitch trace confirmed the
  cube moved less than 0.2 mm over the reach phase despite the
  persistent 100 mm residual. Pitch can make the target reachable
  in the model, but the negative pitch trajectory introduces
  early contact and tracking error. No default was changed.
- V123 enabled the existing open-hand descent and joint-sweep
  checks at −0.2 rad grasp pitch. Reach-phase contact fell to
  13 steps nominal and 12 shifted, but each still had 63
  preceding approach contacts and stopped after the current
  cube geometry became incomplete.
- V124 added 80 mm to the two RGB-D-relative approach targets
  before screened descent, with the same setting in both
  fixtures. It eliminated object contact before reach and
  reduced reach contact to eight steps per fixture. Both kept
  a valid descent fit for all 80 reach updates, stayed upright,
  and drifted about 13 mm. The detour planner intervened in
  52 nominal and 55 shifted updates. The final wrist errors
  were 50.5 and 49.9 mm, so neither settled or lifted. The
  higher approach remains optional. All 122 tests passed with EGL.
- V125 tested ranking all joint-sweep candidates which cleared
  the observed cube by their terminal wrist position and
  orientation error. Final physical wrist error improved from
  50.5 to 22.4 mm in nominal and 49.9 to 37.5 mm in shifted
  marker, with IK residual under 0.13 mm in both. However, object
  contact increased from eight steps each to 286 and 140.
  Neither settled or lifted, and both remained upright with
  roughly 13 mm drift. Restored the previous candidate selection.
  The gap between the sampled sweep and physical contacts needs
  to be addressed before ranking more aggressively. All 122
  tests passed with EGL.
- V126 added an optional signed-distance hand sweep at eight
  samples per candidate rather than four. It uses calibrated
  hand collision geometry in a separate model and a proxy box
  from the current RGB-D fit. The checker has no live scene
  geometry. Nominal made zero cube contacts and shifted marker
  made one, down from eight each in V124. Both rejected every
  candidate at the 18th screened update, about 54 mm short of
  the requested wrist pose. Their endpoint IK residuals were
  about 0.1 mm. This locates the remaining gap in the screened
  path to a feasible endpoint. Both stayed upright and drifted
  about 16 mm. No grasp or lift occurred. All 122 tests passed
  with EGL.
- V127 screened each wrist-yaw IK endpoint against the current
  mesh proxy before selecting it, adding two bounded yaw
  candidates. It rejected 155 endpoints in nominal and 322 in
  shifted marker for excess IK residual or insufficient mesh
  clearance. Nominal advanced to 38 screened updates before
  rejecting all sampled paths, up from 18 in V126. Shifted
  marker ran all 80 reach updates but did not settle. Final
  wrist errors were 45.9 and 48.9 mm, respectively. Neither
  made cube contact and neither lifted. Root drift stayed
  below 14 mm. The endpoint screen remains optional.
  All 122 skill-lab tests passed with EGL.
- V128 searched a direct joint segment and bounded one-waypoint
  alternatives against the current RGB-D mesh proxy. Each
  update executed only a screened, rate-limited prefix from
  the current encoders. Both free-standing fixtures took 76
  routed updates, reached within 3.3 mm of the wrist target,
  and completed the reach without touching the cube. Both
  stayed upright with under 17 mm drift. Closure made thumb
  and finger contacts on nearly perpendicular faces. That
  contact pair was lost at lift entry, and the only recorded
  lift-phase contacts were on the index finger. Both stopped
  at the encoder grip check with less than 2 mm peak cube rise.
  The limiting phase now is closure in the free-standing trials.
  All 122 tests passed with EGL.
- V129 traced the calibrated thumb and middle finger through
  their joint closure range against the current RGB-D cube
  proxy. None of the centered candidates predicted opposing
  lateral contacts. Both physical trials reproduced V128 and
  failed the encoder grip gate at lift entry.
- V130 extended the same screen to four 12 mm offsets along
  the observed cube's horizontal axes. Both fixtures selected
  candidates with predicted opposing faces on 43 of 80 reach
  updates, and neither made early contact. Nominal finished
  within 24.9 mm position error and shifted marker within
  61.6 mm. Neither satisfied the full reach settling gate or
  closed, so the predicted contact pairs are not physically
  verified. The offset search remains optional. All 122 tests
  passed with EGL.
- V131 penalized switching the discrete grasp offset and yaw
  while continuing to check every candidate against the current
  RGB-D fit. There were still 51 choice changes in nominal
  and 45 in shifted marker across 80 updates. Neither closed
  or made cube contact. Final wrist errors were 31.3 mm and
  39.3 mm, respectively.
- V132 first canonicalized equivalent square axes before
  identifying the candidate offsets. Nominal switched 60 times
  and finished 35.8 mm short. Shifted marker switched 46 times
  and finished 33.8 mm short, versus 61.6 mm in V130. Neither
  settled or lifted. The trace now records selected candidate
  identity, estimated opposition and encoder speed. The
  switches persist after fixing the square-axis ambiguity,
  so future work should measure why the preferred candidate
  fails IK, clearance, or predicted closure. All 122 tests passed.
- V133 kept the previous discrete candidate whenever the
  current frame still predicted opposing faces and cleared
  the endpoint. Across both fixtures, 109 of 118 choice changes
  occurred when the previous candidate lost predicted opposition.
  The other nine failed the mesh-clearance check. Shifted marker
  ended within 24.5 mm, but its last five errors alternated
  between roughly 24 and 43 mm, so it never met the sustained
  settling requirement. Nominal finished 35.8 mm short. Neither
  closed or touched the cube. The controller now reports why it
  changes candidates. All 122 tests passed with EGL.
- V134 let a selected offset remain active through three
  missed opposition predictions, provided its endpoint
  still passed current IK and mesh checks. Closure still
  required a settled wrist and a current opposition prediction.
  Switches fell from 60 to 11 in nominal and from 58 to 16 in
  shifted marker. Neither closed. Nominal finished 18.0 mm short
  and shifted marker 35.9 mm short.
- V135 increased the hold to eight missed updates. Nominal
  switched only twice and passed the reach gate at 0.77 mm.
  The actual closure contacts were still nearly perpendicular,
  and it failed the encoder grip check at lift entry, with a
  3.4 mm peak cube rise. Shifted marker switched eight times,
  ended 13.5 mm short and did not meet the sustained settling
  gate. The controller retains only a discrete candidate ID
  and miss count. All geometry is recomputed from the current
  observation. All 122 tests passed with EGL during this
  iteration.
- V136 kept the index finger open through closure, lift and
  placement, and timed the RGB-D proxy's thumb and middle
  closure preview to match the commanded delay. In the
  shifted-marker fixture the arm settled and the actual thumb
  and middle contacts reached a normal dot product of −0.636,
  showing physical opposition. The contact pair did not last
  into lift, which stopped at the encoder grip check after
  3.7 mm peak rise. Nominal reached within 4.6 mm with no early
  contact, but the arm rate norm was still 0.313 rad/s at the
  last update, above the 0.20 rad/s settling gate. It did not
  close. The two-finger mode remains optional. All 122 tests
  passed with EGL.
- The V136 shifted-marker closure trace showed simultaneous
  thumb and middle contact at 0.375 and 0.475 s. The middle
  had already broken contact by 0.525 s, well before lift.
  V137 tested synchronized thumb and middle starting times
  and an 0.85 s ramp, with the same timing used in the RGB-D
  closure preview. That changed endpoint ranking and neither
  fixture reached closure. Final wrist errors were 41.4 mm
  nominal and 25.2 mm shifted marker, with no contact. The
  closure ramp is configurable and its default is still 0.65 s.
  All 122 tests passed with EGL.
- V138 ended the two-finger closure after four consecutive
  encoder samples showed resistance on both monitored joints
  and held those finger commands into lift. Nominal remained
  unsettled. Shifted marker triggered at 0.390 s and retained
  thumb and middle contacts briefly into the lift phase,
  unlike V136. Neither contact lasted, the wrist rose 8.7 mm,
  and the cube did not rise before the encoder grip check failed.
- V139 then held the encoder-measured wrist orientation at
  lift entry. Shifted marker again triggered at 0.390 s but
  lost thumb contact before the lift phase and made no cube
  rise. Nominal was unchanged. Restored the previous wrist
  reference and kept the optional encoder trigger. All 122
  skill-lab tests passed with EGL.
- V140 moved the calibrated wrist target from a three-finger
  midpoint to the midpoint of the thumb and middle finger.
  Both fixtures stopped at the nominal-orientation straight
  descent screen before alternative wrist poses were evaluated.
- V141 allowed alternative wrist poses to proceed through the
  existing mesh endpoint and sampled path checks when the
  nominal straight descent was rejected. With the two-finger
  target, the nominal wrist settled within 2.7 mm and closed.
  The fingers still contacted perpendicular faces and grip
  failed at lift entry after a 4.9 mm peak cube rise. Shifted
  marker reached within 5.3 mm with no cube contact, but did
  not settle before the phase ended. Neither sustained a lift.
  All 122 skill-lab tests passed with EGL.
- V142 used the current RGB-D cube registration for the
  wrist target, sweep proxy, and closure preview, with the
  same 80 mm cube geometry prior. In nominal, median proxy
  center error fell from 1.20 mm with the top-fit proxy to
  0.17 mm. The wrist settled within 3.4 mm and both fingers
  briefly retained contact into lift. Their contact directions
  still became nearly perpendicular by lift, and the grip
  failed without raising the cube. In shifted marker all
  endpoints were rejected on the first screened frame.
  The higher-accuracy proxy remains optional. All 122
  skill-lab tests passed with EGL.

- V143 ranked predicted opposing contacts by distance from face
  edges and by the time between the digits' first contacts. Both
  free-standing fixtures used the top-fit RGB-D proxy. Nominal
  reached within 2.0 mm, but the current opposing-contact prediction
  disappeared before closure. Shifted marker reached within
  5.3 mm and timed out waiting to settle, with zero cube contact.
  Neither trial lifted the cube. The scoring remains optional
  with `--center-contacts`. All 122 skill-lab tests passed with EGL.

- V144 previewed closure from the measured arm joints against the
  current RGB-D proxy before allowing the reach-to-close transition.
  Nominal closed from within 2.7 mm and raised the cube by 4.9 mm
  before losing grip at lift entry. In shifted marker the measured
  pose predicted opposing contacts in 19 of 80 observations, but
  the arm rate repeatedly crossed the 0.20 rad/s settling threshold
  and the episode ended without contact. The check is optional via
  `--measured-closure`. Both trials exported their reach traces.
  The EGL suite passed all 122 tests after the trace serialization fix.

- V145 applied a 50 ms exponential filter to joint encoder
  velocity for the settling check only. Servo damping kept using
  the raw rates. Nominal reproduced the 4.9 mm peak rise and
  lost grip at lift entry. Shifted marker still timed out with
  no contact and a 5.3 mm wrist error. Its filtered rate crossed
  the 0.20 rad/s threshold repeatedly. All 122 tests passed with EGL.

- V146 increased the settling filter time constant to 150 ms in
  both layouts. Shifted marker settled within 5.8 mm and closed
  with 129 cube-contact steps, reaching lift entry for the first
  time in the V144–V146 comparison. Nominal closed within 4.0 mm
  with 104 cube-contact steps. Both stayed upright and failed the
  encoder grip check at lift entry, with zero cube rise.

- V147 enabled the encoder-resistance pinch latch in both
  free-standing layouts. Both latched at 0.395 s and each finger
  registered at least 55 contact steps during lift. Nominal
  raised the wrist 23.6 mm without raising the cube. Shifted
  marker raised the wrist 26.8 mm and the cube 5.0 mm. Both
  stopped on the encoder grip gate without a sustained hold.
- V148 kept the wrist orientation measured by the joint encoders
  at lift entry, in addition to the pinch latch. Both stayed
  upright and raised the wrist by about 24–25 mm, but the cube
  did not rise in either fixture. Both stopped on the same
  grip gate. Wrist orientation preservation remains optional
  via `--preserve-lift-wrist`.

- V149 and V150 added 0.08 and 0.16 rad of closure past the
  encoder-resistance latch, capped by the existing closed targets.
  Both settings increased lift-phase finger contact steps in both
  layouts. With 0.16 rad, nominal registered 83–84 steps per finger
  and shifted marker registered 88–93, up from 55–63 across V147.
  The nominal cube rose less than 0.1 mm and the shifted cube
  peaked at 4.9 mm with either preload setting. All four trials
  ended at the encoder grip gate with no sustained hold. The added
  closure prolonged contact without preventing slip. All 122
  regression tests passed with EGL.

- V151 and V152 reduced the thumb delay from 250 ms to 0 and
  120 ms respectively, retaining the 0.16 rad pinch preload.
  Peak cube rise in nominal and shifted marker was 1.9 and
  6.9 mm at 0 ms, and 2.0 and 2.9 mm at 120 ms. All four
  trials ended at the encoder grip gate without a sustained hold.
  The independent contact traces showed nearly perpendicular
  normals even with simultaneous closure. At V150 lift entry,
  the thumb contacted a side and the middle finger contacted
  the top in both layouts. The timing sweep left that contact
  geometry problem unresolved.

- V153 and V154 reduced the cube margin used for contact
  prediction to 0 and 1.5 mm, respectively. The approach and
  path screens still used the 3 mm margin. At zero margin,
  nominal found no clear endpoint and shifted marker hit the
  joint-sweep rejection. With 1.5 mm, nominal raised the cube
  3.5 mm before the encoder grip gate stopped lift. Its most
  opposed contact normal dot product during close was -0.38,
  and the lift contact normals were nearly perpendicular.
  Shifted marker timed out in reach with a 28.6 mm wrist error.
  The shared 3 mm default remains, and all 122 regression tests passed.

- V155 added candidates 12 mm below each existing wrist target,
  subject to the same observed tabletop and mesh clearance checks.
  No lower candidate won the search in either free-standing layout,
  so both reproduced V150: nominal raised the cube less than
  0.1 mm and shifted marker raised it 4.9 mm before the encoder
  grip gate stopped lift. The two layouts stayed upright with about
  14 mm of base drift. The candidate expansion is optional via
  `--lower-grasp-candidates`. All 122 regression tests passed with EGL.

- V156 reran the documented fixed-base G1 control after the
  free-standing experiments. Nominal lifted 136 mm and held
  for 7.585 s. Shifted marker lifted 173 mm and held for
  5.610 s. Both lost grip during placement before issuing
  any controlled release. Final center errors were 48.5 mm
  and 59.6 mm, respectively. The sustained lifts provide a
  reproducible control for isolating the placement failure.

- V157 requested half placement gain on the fixed-base
  configuration but reproduced V156 exactly because the
  staged controller replaced the requested gain. V158 applied
  the gain within the staged correction, keeping its limits.
  At half gain, nominal timed out waiting for alignment
  before descent, with 23.3 mm final center error. Shifted
  marker held for 5.965 s and descended, then lost grip with
  68.3 mm final center error. Neither issued a controlled
  release. All 122 regression tests passed with EGL.

- V159 used projected footprint containment to select placement
  yaw at half gain. Nominal reproduced V158, with a best
  footprint margin of -2.4 mm and no descent. Shifted marker
  descended, improved final center error from 68.3 to 40.5 mm,
  and lost grip before release. V160 used 0.75 gain and the
  original yaw alignment. Both layouts met the footprint gate
  and descended, with peak estimated margins of 10.3 mm nominal
  and 15.1 mm shifted. Both lost grip during placement, with
  final center errors of 52.3 and 60.4 mm. Neither configuration
  issued a controlled release. These trials used existing options.

- V161 used a 50 mm pre-descent hover gap based on the current
  registered cube orientation and marker height at 0.75 gain.
  In V160 the lowest actual bottom gap while the footprint gate
  was valid was 118 mm nominal and 47 mm shifted. The new
  hover target did not extend that window. Both layouts failed
  to meet the footprint gate, with nominal timing out at
  36.8 mm final center error and shifted marker losing grip
  after 2.325 s of hold at 65.6 mm error. Neither descended
  or issued release. The hover target remains optional via
  `--placement-hover-gap`. All 122 tests passed with EGL.

- V162 doubled the vertical correction after the footprint
  gate opened, but the 10 mm per-update bound made the two
  trials identical to V160. V163 also doubled that downward
  bound while the current footprint was valid, retaining the
  existing near-surface guard. Shifted marker improved from
  60.4 to 37.4 mm final center error and lowered the cube to
  42.8 mm above the marker while aligned, versus 46.7 mm in
  V160. Nominal still briefly aligned with the cube 118 mm
  above the marker and ended with 53.1 mm center error.
  Both descended, lost grip, and issued no controlled release.
  The default descent gain is 1. All 122 regression tests passed.

- V164 enabled leveling of the observed held cube during
  descent on the V163 controller. Nominal still had four
  valid footprint frames and a 118 mm minimum gap during
  those frames. Shifted marker had seven valid frames and
  an 85 mm minimum gap, compared with 43 mm in V163.
  Both lost grip during placement. V165 instead selected yaw
  from the projected footprint. Nominal reproduced V163.
  Shifted marker ended 35.7 mm from center but lost grip,
  with a 45.7 mm minimum gap while inside the footprint.
  All four trials issued zero release steps. The comparisons
  used existing controller options.

- V166 allowed horizontal corrections during valid descent
  on V163. Nominal still had four valid footprint frames
  with a minimum 118 mm gap. Shifted marker reached 45.1 mm
  above the support while aligned, and both lost grip.
  V167 instead allowed descent with a currently valid
  footprint and two valid observations in the recent window.
  Nominal still lost alignment high above the marker. Shifted
  marker reached 6.9 mm above the support with a valid footprint
  and later registered table contact, but only one observed
  frame satisfied both the footprint and near-surface gap.
  The release gate did not open and grip failed. All four
  trials used existing options and issued zero release steps.

- V168 sampled the camera and updated the placement servo
  every five physics ticks instead of ten. The consecutive
  release observation span stayed at 150 ms, and the
  descent vote count increased from two to three. The
  per-update servo limits stayed fixed, so this also
  permitted faster corrective motion. Nominal timed out
  before descent at 21.3 mm final center error, with no
  valid footprint frames. Shifted marker descended but
  lost grip after 3.675 s of hold. Its lowest gap with
  a valid footprint was 51.9 mm versus 6.9 mm in V167.
  Neither issued a release. The faster update is optional
  via `--fast-place-observation`. All 122 tests passed with EGL.

- V169 kept V168's camera cadence and 150 ms release
  confirmation span, but normalized wrist smoothing, wrist
  speed limits, yaw correction, and joint increments by
  elapsed time. Nominal recovered descent with eight valid
  footprint frames and a 112.3 mm minimum aligned gap.
  Shifted marker had 29 valid frames and came within
  31.0 mm of the support while aligned, improving on V168's
  51.9 mm but remaining above V167's 6.9 mm. Final center
  error was 31.3 mm in shifted marker. Both lost grip and
  issued no controlled release. All 122 tests passed with EGL.

- V170 kept the current arm command during release confirmation
  while continuing to process fresh RGB-D frames. On the V167
  configuration both fixtures reproduced the same outcomes.
  Nominal never satisfied the near-surface and footprint checks
  together. Shifted marker reached a 6.9 mm actual gap and
  still provided only one frame meeting both checks. Both
  lost grip and issued no release. Holding the command alone
  did not extend that window. All 122 regression tests passed.

- V171 reduced the near-surface downward correction cap from
  4 mm to 1.5 mm on the V167 controller. The nominal trial did
  not enter the near-surface guard. Shifted marker entered it
  on three updates, but reproduced the same trajectory outcome,
  with one valid near-surface footprint frame and a 6.9 mm
  minimum actual gap while aligned. Both lost grip and issued
  no release. The cap is optional via `--near-surface-step`.
  All 122 tests passed with EGL.

- V172 requested up to 0.08 rad of additional finger closure
  when the evaluator measured more than 15 mm of cube
  displacement in the wrist frame. This was an inference
  boundary violation discovered and fixed in V179. V172 is
  excluded from onboard-only evidence. The request was bounded
  by the calibrated joint limits and used by the encoder grip
  check. It triggered on four nominal and 34 shifted-marker
  observations. Nominal's hold increased from 7.535 to 7.585 s.
  Shifted marker reproduced V167, with peak observed slip of
  88.5 mm. Its one valid release frame in V167 coincided with
  slip rising from 27.8 to 56.5 mm between observations. Both
  V172 trials lost grip before release. All 122 tests passed.

- V173 and V174 reduced the initial middle-finger curl multiplier
  from 1.25 to 1.10 and 1.18 on V167. At 1.10 both layouts lost
  grip during placement, and shifted marker slipped 102 mm.
  At 1.18 nominal held for 8.43 s with under 10 mm measured slip,
  compared with 7.535 s and about 37 mm in V167. It timed out
  waiting for release alignment after reaching only 109 mm above
  the marker while contained. Shifted marker still lost grip after
  5.07 s, with peak slip of 86.9 mm. All four lifted and began
  descent, and none issued release. The same setting was used in
  both layouts for each comparison.

- V175 removed the horizontal hold during valid descent from
  V174. The V174 nominal trace showed the observed forward
  offset increasing from 4.3 to 26.9 mm as the cube descended,
  while its yaw stayed near 9–10 degrees. Allowing horizontal
  updates still yielded only four valid footprint frames and
  a 109 mm aligned gap. V176 also restored full placement gain.
  Nominal improved final center error to 18.5 mm but again
  timed out, with a 111 mm minimum aligned gap. Shifted marker
  reached 31.3 mm above the support while aligned, down from
  52.2 mm in V175, then lost grip. None issued release.

- V177 halved the wrist orientation weight in IK during
  placement descent, using the same controller in both
  layouts. Nominal gained one valid footprint frame and
  reduced its minimum aligned gap from 111 to 103 mm, but
  median IK position residual increased from 9.8 to 10.1 mm.
  It timed out waiting for release alignment. Shifted marker
  reduced median IK position residual from 3.2 to 1.6 mm
  and final center error from 34.5 to 29.0 mm, but its
  minimum aligned gap increased to 45.6 mm and grip failed.
  Both issued zero release steps. All 122 tests passed.

- V178 compensated wrist rotation about the visually registered
  held cube center. Nominal improved from 18.5 to 13.2 mm
  final center error but timed out on release alignment.
  Shifted marker lost grip after 4.435 s and ended 202 mm away.
  Neither trial released.
- V179 corrected the V172 preload trigger to derive cube
  displacement from current RGB-D cube registration and the
  encoder wrist transform. Evaluator slip is used for scoring.
  The corrected trigger activated on four nominal and 35
  shifted-marker observations. Both trials still lost grip
  without release, finishing at 54.0 and 45.4 mm center error.
  All 122 regression tests passed with EGL.

- V180 reused the validated onboard observation to reconstruct
  both the camera and the wrist in the same robot-relative
  kinematic state. The regression verifies the transform from
  an encoder rotation and rejects an injected world-camera pose.
  Both fixed-base reruns reproduced V179's preload activations
  and failed with grip loss before release. All 123 tests passed.

- V181 and V182 changed the free-standing V150 wrist pitch from
  -0.20 rad to -0.08 and 0 rad, respectively, across both
  layouts. Both settings generated opposing side contacts
  during lift, with contact normal dot products near -1.
  At -0.08 rad both lifted about 110 mm, held for 6.115 s
  nominal and 5.655 s shifted, then lost grip during placement.
  At zero pitch nominal lifted 109 mm and held for 7.310 s,
  and shifted marker lifted 116 mm and held for 7.305 s.
  Both stayed upright with about 16 mm base drift. Both
  timed out waiting for a valid placement footprint, with
  final center errors of 24.2 and 34.7 mm. Neither descended
  or issued a controlled release at zero pitch.

- V183 added footprint-based yaw and 0.75 placement gain to
  V182. Both again held for over seven seconds. Final center
  errors fell to 18.9 mm nominal and 18.6 mm shifted, but
  both timed out before descent and issued no release.
  V181–V183 used existing controller options.

- V184 enabled a two-observation footprint window in V183,
  and V185 also enabled held-cube leveling during descent.
  Both reproduced V183: each layout had only one valid
  footprint observation, so descent and leveling never began.
  V186 used a 65 mm visually estimated pre-descent hover gap
  with the two-observation window. Shifted marker obtained two
  valid frames and began descent, holding for 8.805 s before
  timing out. Nominal obtained zero valid frames and timed out
  before descent. Final center errors were about 21 mm in both.
  All six trials held the cube and issued no controlled release.

- V187 enabled RGB-D held-cube leveling before descent in
  V186. The independent median tilt of the most upright cube
  face changed from 40.7 to 40.6 degrees nominal and from
  43.2 to 41.9 degrees shifted. Neither met the footprint
  gate. Both timed out without descent or release, and hold
  durations fell from 7.310 and 8.805 s to 5.190 and 3.080 s.
  The earlier leveling remains optional via
  `--level-before-descent`. All 123 regression tests passed.

- V188 held the encoder-measured wrist orientation at lift
  entry on the zero-pitch V186 controller. Both sustained
  lifts of about 110 mm, with median cube tilt during placement
  of 42.1 and 43.3 degrees, versus 40.7 and 43.2 in V186.
  Nominal had one valid footprint frame and did not descend.
  Shifted marker had four valid frames, descended, and timed
  out with a 73.2 mm minimum aligned gap. V189 instead used
  +0.08 rad grasp pitch, and both stopped because the incoming
  RGB-D frame lacked sufficient cube geometry for the approach
  screen. No trial issued a release. These used existing options.

- V190 increased placement gain from 0.75 to 1.25 on V188.
  Nominal had five valid footprint frames instead of one,
  began descent, and held for 8.815 s before timing out at a
  minimum aligned gap of 64 mm. Shifted marker had only one
  valid frame and never descended. V191 instead raised the yaw
  limit from 0.25 to 0.50 rad. Nominal still had one valid frame
  and shifted marker reproduced V188's descent and timeout.
  All four free-standing trials retained the cube until the
  alignment timeout and issued zero release steps.

- V192 used placement gain 1.0 and an 8 s placement window
  in both layouts. Nominal held for 10.815 s and descended,
  with three valid footprint frames and a minimum aligned
  gap of 58.2 mm. Shifted marker held for 9.315 s but had
  no valid footprint frames. V193 used the faster camera
  cadence and three recent footprint votes. Nominal recorded
  22 valid frames and a 49.9 mm minimum aligned gap. Shifted
  marker recorded two valid frames, insufficient to start
  descent. Both configurations timed out without release in
  both layouts, with the cube still held.

- V194 kept the fast camera cadence, used two recent valid
  footprint observations to start descent, and doubled
  descent gain. The 150 ms release confirmation span stayed
  fixed. Both free-standing layouts descended and held for
  10.815 s. Nominal and shifted marker reached gaps of 50.4
  and 52.6 mm while aligned, then timed out with no controlled
  release. Final center errors were 20.8 and 16.3 mm.

- V195 and V196 reduced V194's pre-descent hover gap from
  65 mm to 45 and 35 mm. At 45 mm neither layout descended:
  nominal had no valid footprint frames and shifted had one.
  At 35 mm neither had a valid frame. Nominal lost grip
  after 2.185 s, and shifted timed out after a 5.365 s hold.
  All four issued zero release steps. A separate hidden-object
  rerun of V194 passed: the evaluator counted zero visible
  cube pixels, and the controller stopped at
  `pregrasp:missing_object` with zero lift and release.

- V197 let horizontal correction continue during a valid
  descent on V194. Minimum aligned gaps increased to 51.7 mm
  nominal and 83.7 mm shifted, compared with 50.4 and 52.6 mm.
  V198 instead disabled the upward retreat when the footprint
  guard triggered, keeping the stop on downward correction.
  Nominal improved to a 45.8 mm aligned gap and 15.3 mm final
  center error, with 23 valid frames. Shifted marker reproduced
  V194. All four held for 10.815 s, descended, and timed out
  without issuing a controlled release.

- V199 let the descent gain increase the downward wrist speed
  only with a valid current footprint and an estimated corner
  gap above the near-surface guard. Nominal's minimum aligned
  gap regressed from 45.8 to 51.2 mm and its hold shortened
  to 9.635 s. Shifted marker held for 10.815 s and reached
  a 52.4 mm aligned gap, close to V198's 52.6 mm.
  Both descended and timed out with zero release steps.
  The speed scaling is optional. All 123 regression tests passed.

- V200 enabled held-center rotation compensation on the
  free-standing V198 configuration. Nominal found no valid
  footprint and timed out before descent. Shifted marker
  had 21 valid frames but its 54.3 mm minimum aligned gap
  did not improve on V198's 52.6 mm. V201 instead halved
  wrist orientation weight in IK during descent. Nominal
  lost grip after 8.395 s, and shifted marker timed out.
  Their aligned gaps were 52.0 and 53.0 mm. None of the
  four trials issued a release. These used existing options.

- V202 anchored the horizontal wrist command at its
  encoder-derived position when the footprint first became
  valid during descent, releasing the anchor when alignment
  was lost. On the V198 configuration, nominal recorded 13
  valid frames instead of 23, reached a 51.4 mm aligned gap,
  and had a longest hold of 4.510 s. Shifted marker held
  for 10.815 s and reached a 53.0 mm aligned gap. Both
  descended, timed out, and issued zero release steps.
  The anchor remains optional. All 123 tests passed.

- V203 retained the measured wrist orientation at the start
  of each descent attempt on V198. Nominal had 13 valid
  footprint frames instead of 23, and its minimum aligned
  gap increased from 45.8 to 51.4 mm. Shifted marker held
  for 9.990 s and reached a 52.1 mm aligned gap. Both
  descended, timed out, and issued no release.
  The orientation hold remains optional. All 123 tests passed.

- V204 reduced the encoder-derived lift target from 120 to
  90 mm on V198. Actual peak cube rise over the whole trial
  was 122 mm nominal and 139 mm shifted, so the smaller
  wrist target did not bound cube height during placement.
  Nominal descended and reached a 49.4 mm aligned gap with
  11 valid frames. Shifted marker had no valid frames and
  never started descent. Both timed out without release.
  The shared 120 mm default remains. All 123 tests passed.

- V205 added a 15 mm deadband below the 65 mm hover target
  to V204. The V204 lift traces showed about 74 mm of cube
  rise during lift itself, with the larger peaks occurring
  later. With the deadband, nominal's whole-trial peak
  fell to 87 mm but it never reached a valid footprint.
  Shifted marker descended and reached a 39.9 mm aligned
  gap, with three valid frames and a 10.835 s hold.
  Both timed out without release. All 123 tests passed.

- V206 and V207 tested 8 and 15 mm hover deadbands at the
  original 120 mm lift target, using V198 as the control.
  At 8 mm, nominal had two valid footprint frames outside
  the same observation window and never descended. Shifted
  marker descended but its minimum aligned gap was 79.7 mm.
  At 15 mm, nominal lost grip before descent after a 7.990 s
  hold. Shifted descended and timed out with an 87.2 mm
  minimum aligned gap. Neither setting improved on the
  shared V198 configuration. All four issued zero release
  steps. These used existing controller options.

- V208 used the simultaneous head RGB-D floor normal to
  level the cube and marker geometry before evaluating
  containment and corner gap. Corrections were transformed
  back to the robot frame for IK. Final center errors
  improved to 13.1 mm nominal and 13.8 mm shifted. Nominal
  obtained one valid footprint frame and shifted obtained
  none. Both held for 9.315 s and timed out before descent
  or release. The geometry transform remains optional via
  `--level-placement-geometry`. All 123 regression tests passed.

- V209 also leveled the held cube before descent using V208's
  RGB-D floor frame. Independently scored median cube tilt
  changed from 42.5 to 42.4 degrees nominal, and from 42.2
  to 43.5 degrees shifted. Nominal obtained two valid frames
  and began descent, but lost grip after 9.140 s. Shifted
  marker had no valid frames and timed out before descent.
  Both finished with more center error than in V208 and
  issued no release. All 123 regression tests passed.

- V210 and V211 applied shared grasp offsets of -10 and
  +10 mm along the robot's lateral axis, respectively, on
  V198. The negative offset reduced median cube tilt during
  placement from 42.6 to 17.6 degrees nominal and from
  44.4 to 16.8 degrees shifted. Both lifted but lost grip
  after about five seconds. The positive offset produced
  30.7 and 39.4 degrees and both also lost grip. Shifted
  marker began descent with either offset. Nominal did not.
  None of the four issued a controlled release.

- V212 and V213 tested shared offsets of -4 and -7 mm.
  At -4 mm, median tilt was 30.3 and 33.9 degrees. Nominal
  descended and reached a 54.4 mm aligned gap before grip
  loss. Shifted marker lost grip before descent. At -7 mm,
  tilt fell to 20.3 and 23.0 degrees, but both lost grip
  before descent after about 5.4–5.5 s of hold. All four lifted
  over 100 mm and issued no release. The zero-offset V198
  remains the sustained-hold and guarded-descent control.

- V214 and V215 changed V212's pinch preload from 0.16 rad
  to 0.08 and 0.22 rad at the shared -4 mm grasp offset.
  Both settings reproduced the original lift heights, hold
  durations (7.215 s nominal and 5.175 s shifted), and time
  of last bilateral placement contact (5.81 and 3.81 s).
  Nominal descended, shifted marker did not, and all four
  lost grip without release. The lower preload improved
  nominal's final center error after grip loss to 17.9 mm.
  No controller code changed in these comparisons.

- V216 penalized height differences between predicted opposing
  contacts on the current head-camera cube proxy. The selected
  reach trajectories subsequently lost sufficient cube geometry
  for the approach screen, at last wrist errors of 21.1 mm
  nominal and 12.6 mm shifted. Both stopped in reach before
  closure or lift. The score remains optional via
  `--match-contact-height`. All 123 regression tests passed.

- V217 used current RGB-D cube registration when the top-fit
  proxy was unavailable during V216's reach. It recovered one
  nominal frame and six shifted-marker frames, reducing the
  last wrist errors to 15.4 and 7.7 mm. Both eventually lost
  the current geometry again and stopped before closure.
  The hidden-object negative control stopped at pregrasp,
  with no lift. The fallback is optional via
  `--registered-sweep-fallback`. All 123 tests passed with EGL.

- V218 and V219 lowered the opposing-contact height penalty
  from 0.045 to 0.012 and 0.025 with the V217 fallback
  enabled. At 0.012 shifted marker completed reach,
  lifted 126 mm, and held 5.960 s. Median placement tilt was
  42.7 degrees, and it timed out with 14.8 mm center error.
  Nominal and both 0.025 trials stopped in reach when current
  RGB-D geometry became insufficient. None issued a release.
  The original penalty is still selected by supplying the
  option without a value. All 123 regression tests passed.

- V220 reversed through recent screened arm commands after
  losing the current cube proxy, with a bounded joint
  increment and no closure during reversal. Nominal made seven
  reverse updates, continued reach after recovering current
  geometry, and timed out without settling. Shifted marker
  never needed reversal and reproduced V218's 126 mm lift
  and placement timeout. The hidden-object control stopped
  at pregrasp with no reversal. The buffer contains joint
  commands, and no scene geometry is retained. All 123 tests passed.

- V221 returned to the baseline reach ranking after the
  first occlusion reversal. Nominal regained current cube
  geometry, made six reversals overall, and finished reach
  at 10.6 mm wrist error versus 40.4 mm in V220. It still
  timed out before the settling gate opened. Shifted marker
  did not reverse and reproduced the 126 mm lift and
  placement timeout. Neither released. All 123 tests passed.

- V222 granted up to 1.5 s of additional reach time only
  after an occlusion reversal. Nominal exhausted eight
  reversals and stopped on insufficient current cube geometry,
  last measured at 13.4 mm wrist error. Extra time did not
  resolve the recurring occlusion. Shifted marker needed no
  extension and reproduced the 126 mm lift and placement
  timeout. The hidden-object control stopped before grasping.
  All 123 regression tests passed.

- V223 ranked screened wrist candidates using five rays from
  the calibrated head-camera origin to the current RGB-D cube
  proxy. Only the robot hand mesh could occlude those rays.
  The score changed candidate selection but did not preserve
  enough observed geometry in practice. Both layouts exhausted
  eight reversals and stopped before closure, at wrist errors
  of 37.5 and 9.0 mm. The endpoint score is optional via
  `--reach-visibility-score`. All 123 tests passed.

- V224 and V225 changed the pregrasp lift offset of V222
  from 80 mm to 40 and 110 mm. At 40 mm both layouts
  stopped at the grasp endpoint check. At 110 mm both
  completed reach without any occlusion reversal and lifted
  about 115 mm. Nominal held for 3.870 s and shifted marker
  for 7.295 s before grip loss during placement. Neither
  began descent or released. The same approach parameters
  were used across layouts, with no controller code changes.

- V226 and V227 removed the contact-height penalty and used
  shared pregrasp lift offsets of 100 and 110 mm. None
  needed an occlusion reversal. At 100 mm, nominal descended
  and held for 8.925 s, and shifted never descended. Both
  lost grip during placement. At 110 mm, nominal held for
  9.325 s and timed out before descent, with 16.4 mm final
  center error. Shifted held for 10.105 s and descended
  before losing grip, compared with 7.295 s and no descent
  in V225. All four lifted over 110 mm and issued no release.

- V228 leveled the RGB-D marker points before fitting its
  outline. The cube and fitted marker footprint then shared
  the floor frame. On V208's settings both free-standing
  layouts descended, versus neither in V208. They held for
  10.815 s and obtained ten and two valid footprint frames.
  Minimum aligned gaps were 67.0 and 95.1 mm, and final
  center errors were 12.6 and 19.0 mm. Both timed out with
  zero release steps. All 123 regression tests passed.

- V229 enabled floor-relative held-cube leveling before
  descent with V228's floor-frame marker fit. Nominal
  descended and lost grip at an aligned gap of at least
  69.4 mm. Shifted marker never met the footprint gate.
  V230 instead enabled the faster guarded downward wrist
  command. Both held for 10.815 s and descended. Nominal
  reduced the minimum aligned gap from 67.0 to 51.2 mm.
  Shifted marker still reached only 95.1 mm while aligned.
  All four issued no controlled release. These comparisons
  used existing controller options.

- V231 rejected marker-outline fits whose short side was less
  than 80% of their long side, using V230's floor-relative fit.
  Earlier frames included partial rectangles with half-widths
  as small as 23–24 mm. After rejection, nominal obtained no
  valid footprint frames and timed out before descent.
  Shifted marker obtained one valid footprint frame and lost
  grip before descent. Neither released. The aspect check is
  optional via `--require-square-marker`. All 123 tests passed.

- V232 requested a bounded upward correction when V231
  rejected the current marker outline. It paused descent and
  waited for a fresh fit. Nominal requested 284 upward updates
  and logged only 28 successful marker fits, versus 284 in
  V231. Shifted marker requested 51 upward updates and logged
  269 fits, versus 289. Neither obtained a valid footprint,
  and both held for 9.315 s and timed out before descent.
  This recovery is optional via `--raise-for-marker-fit`.
  All 123 regression tests passed.

- V233 selected the best-supported height band of current
  green depth points near the marker detection before
  fitting its outline. On the V230 configuration, both ended
  within 15 mm of the marker center. Nominal descended but
  had only two valid footprint frames and a 77.1 mm minimum
  aligned gap, versus 51.2 mm in V230. Shifted marker had
  two valid frames too far apart to start descent. Both
  timed out without release. The new plane selection is
  optional. All 123 regression tests passed.

- V234 and V235 added shared transfer yaw targets of -0.12
  and +0.12 rad to V230. Negative yaw led to descent in
  both layouts, but both obtained only two valid frames and
  reached aligned gaps of 76.4 and 89.2 mm. Positive yaw
  kept shifted marker aligned to 58.3 mm, versus 95.1 mm
  in V230. Nominal found no valid footprint and never
  descended. All four timed out with zero release steps.
  The repository instructions now explicitly require current
  observations for scene clearance and forbid spatial memory.

- V236 delayed projected-footprint yaw correction until the
  observed cube was within 30 mm horizontally of the marker,
  using V230's floor-frame fit. V237 also added a 0.06 rad
  transfer yaw. Neither arrangement obtained a valid
  footprint in either layout. V236 finished within 15 mm
  of center in both layouts. V237 finished 21.1 and 27.9 mm
  from center. All four held for 9.315 s and timed out
  before descent or release using existing options.

- V238 scored yaw candidates using the current registered
  cube projected at the marker center. Actual containment
  and release still used the observed cube-to-marker offset.
  Both layouts descended with five valid footprint frames
  each. Nominal lost grip after 5.840 s and reached a
  minimum aligned gap of 73.4 mm. Shifted marker timed out
  after a 10.695 s hold at a minimum aligned gap of
  82.1 mm. Neither issued release. All 123 tests passed.

- V239 evaluated bounded roll and pitch updates against
  the current projected footprint near the marker before
  descent. Nominal applied 73 updates, descended, and lost
  grip after 6.655 s. Shifted marker applied 83 updates,
  obtained one valid footprint frame, and lost grip before
  descent after 3.790 s. Neither issued release. Both holds
  were shorter than V230. All 123 regression tests passed.

- V240 reduced the projected-footprint tilt step from
  0.065 to 0.025 rad. Nominal applied 67 updates and lost
  grip after 4.140 s with no valid footprint frames.
  Shifted marker applied 90 updates and lost grip after
  6.640 s. It saw two valid frames but did not descend.
  Neither released. The smaller step did not recover the
  sustained holds of V230. All 123 regression tests passed.

- V241 removed the wrist-target smoothing lag by using
  gain 1.0 on V230 while retaining the per-update speed
  limits and descent guard. Shifted marker improved its
  aligned gap from 95.1 to 54.1 mm and held for 10.720 s,
  then timed out. Nominal lost grip after 3.435 s and
  never descended. Neither issued release. The smoothing
  default remains 0.35. All 123 regression tests passed.

- V242 kept transfer smoothing and applied the unsmoothed
  vertical correction only while V230's valid-footprint,
  above-near-surface speed condition was met. Both held for
  10.815 s and ended within 15 mm of marker center.
  Nominal's minimum aligned gap increased from 51.2 to
  71.4 mm, and shifted marker remained at 95.1 mm.
  Both descended and timed out without release.
  All 123 regression tests passed.

- V243 weighted lateral correction 1.6 times more along
  the observed marker axis with the least corner clearance,
  only while the footprint was invalid. Nominal obtained
  two valid frames, descended, and lost grip after 7.835 s.
  Shifted marker obtained one valid frame and lost grip before
  descent after 8.355 s. Both held for less time than V230
  and issued no release. All 123 regression tests passed.

- V244 doubled the inverse kinematics iterations from 16 to 32
  during placement descent in both free-standing layouts. Nominal
  held for 10.225 s, reached a 69.6 mm minimum gap inside the
  perceived footprint, and lost grip. Shifted marker held for
  10.815 s, reached an 84.4 mm minimum gap, and timed out with
  placement alignment unconfirmed. Neither trial released.
  The baseline reached 51.2 and 95.1 mm respectively. Restored
  16 iterations because nominal regressed and neither case passed.
  The skill-lab regression suite passed all 123 tests with EGL.

- V245 increased arm position gain by 25% during placement
  descent and scaled damping with the square root of the gain.
  Free-standing nominal held for 10.345 s and lost grip.
  At its lowest descending frame with a nonnegative observed
  footprint margin, the evaluator gap was 46.6 mm and the
  wrist tracking error was 9.9 mm. V230 measured 61.8 and
  12.8 mm under the same frame filter. Free-standing shifted
  marker held for 10.815 s and timed out on alignment.
  Directly reusing the free-standing reach options in fixed
  base failed on insufficient visible cube geometry before
  closure in both layouts. Using the documented fixed-base
  setup with the same descent gain change, both lifted and
  descended, then lost grip after 7.585 and 5.615 s. None
  released. Restored the baseline arm gains.

- V246 compared the placement encoder gate against evaluator
  contact labels. The fixed-base nominal baseline stopped on
  one unloaded joint while the last evaluator sample still
  showed contact on both sides of the cube. During placement
  only, the gate now requires both monitored joints to unload
  for three samples. Fixed-base nominal held for 8.435 s
  versus 7.585 s and finished 10.2 mm from the marker center
  versus 48.5 mm, with bilateral contact through the final
  sample. It timed out on alignment. Fixed-base shifted marker
  still lost grip after 5.610 s. Both free-standing layouts
  reproduced their 10.815 s holds and alignment timeouts.
  All four trials issued zero release commands. The gate uses
  encoder residuals only. All 123 regression tests passed.

- V247 extended V246's fixed-base placement window from six
  to eight seconds. In V246 nominal, only two of ten frames
  with at least 4 mm of estimated footprint margin occurred
  during descent, with evaluator gaps of 121.8 and 115.9 mm.
  In V247, nominal held for 9.425 s and then lost grip, ending
  76.4 mm from marker center. Shifted marker reproduced the
  5.610 s hold and lost grip. V248 also disabled the upward
  retreat when clearance was lost, keeping the downward guard.
  The hold times and first failures were unchanged. Neither
  configuration released in either layout. The documented
  six-second baseline remains.

- V249 doubled the fixed-base placement observation rate from
  20 to 40 Hz on V246. V250 also doubled the staged vertical
  correction during valid descent. At descending frames with
  at least 4 mm of observed footprint margin, the minimum
  evaluator gap for nominal and shifted marker was 115.9 and
  49.0 mm in V246, 111.5 and 46.9 mm in V249, and 88.0 and
  35.7 mm in V250. Nominal held for 8.435 s and timed out on
  alignment in both runs. Shifted marker lost grip after
  5.790 s in V249 and 5.685 s in V250. No release was issued.
  Both comparisons used existing options across the two layouts.

- V251 and V252 raised the vertical speed limit only during
  current-frame-confirmed descent above the near-surface region.
  With gain two, the minimum aligned gaps were 88.0 and 41.5 mm
  for nominal and shifted marker. With gain three they were
  107.0 and 60.0 mm. Nominal held 8.435 s and timed out on
  alignment in both trials. Shifted marker lost grip after
  4.845 and 4.820 s, down from 5.685 s in V250. No trial released.
  Neither configuration displaced V250.

- The protocol now requires the camera source for current scene
  poses, including poses already transformed to the robot base.
  A proprioception-labeled object pose now fails at the protocol
  boundary. The Pose type already rejects unknown source labels.
  All 124 skill-lab regression tests passed with EGL.

- V253 and V254 investigated containment in the fixed-base V250
  trials. During descent with a footprint estimate, median absolute
  center disagreement between camera and evaluator was 4.8, 4.4
  and 0.9 mm by axis in nominal, and 4.0, 3.3 and 0.9 mm in
  shifted marker. Evaluator median tilt was 8.4° and 17.5°.
  V253 started leveling the observed cube before descent. Neither
  layout obtained a descending frame with the required 4 mm
  margin. Nominal timed out after a 6.935 s hold and shifted
  lost grip after 4.195 s. V254 allowed lateral corrections
  during valid descent, with the near-surface and downward
  guards still active. Minimum aligned gaps were 88.9 and
  43.1 mm versus V250's 88.0 and 35.7 mm. Nominal timed out
  and shifted lost grip. None of the four trials released.

- V255 scored the observed footprint directly when selecting yaw on
  V250, and V256 scored the footprint as if the cube were centered
  over the marker. Both reproduced the nominal alignment timeout
  after an 8.435 s hold, with the same 88.0 mm minimum aligned gap.
  Shifted marker lost grip after 5.500 and 5.750 s respectively.
  Its aligned gap increased from 35.7 mm to 40.2 and 42.7 mm,
  even though V256 reduced final center error to 41.7 mm from
  50.5 mm. Neither yaw variant produced a release in either layout.

- V257 and V258 used two and three recent footprint confirmation
  votes at 40 Hz on V250, still requiring a valid current fit.
  Nominal's aligned descending frames rose from four to thirteen
  and eleven. The minimum aligned gap was 82.5 and 86.5 mm
  versus 88.0 mm. Nominal held for 8.435 s and timed out on
  alignment in both runs. Shifted marker lost grip after 5.670
  and 5.630 s with minimum aligned gaps of 40.2 and 41.2 mm,
  versus 35.7 mm in V250. Neither trial configuration released.
  V259 repeated shifted V257 with trace fields for footprint
  readiness, release alignment, and consecutive confirmation
  frames. The outcome reproduced exactly. Thirty frames passed
  the footprint check and none passed the full release check.

- V260 and V261 requested 65 and 45 mm transfer hover gaps
  on fixed-base V257, based on the current RGB-D marker height
  and registered cube orientation. No trial obtained a valid
  descending footprint. Nominal timed out with a 6.935 s hold
  at both heights. Shifted marker lost grip after 2.360 and
  2.345 s, versus 5.670 s in V257. All four issued zero release
  commands. The 45 mm hidden-object control stopped at pregrasp
  before advancing physics. The original transfer height remains.

- V262 tested 0.08 rad of optional preload on fixed-base V257.
  The old trigger activated on 38 nominal and 89 shifted-marker
  observations. V264 replaced the stored initial cube location
  with the distance from the current camera-fitted cube center
  to the encoder-derived thumb–middle pinch axis. This activates
  on 300 and 184 observations. Both versions held for 8.435 and
  5.670 s, respectively. Nominal timed out on alignment and
  shifted marker lost grip. Neither released. The current-frame
  trigger is retained, and preload remains off by default.
  Independent contact traces for V260 and V261 showed the last
  bilateral contact 95 and 125 ms before first cube-table
  contact. All 125 skill-lab regression tests passed.

- V265 inspected the calibrated hand limits and raised placement
  finger stiffness by 30%, scaling damping by the square root
  of the gain while preserving actuator limits. The monitored
  joints had enough travel for 0.08 rad of preload, but both
  had actuator command limits of ±0.7. Nominal held for 8.435 s
  and timed out on alignment, with an 85.8 mm minimum aligned gap.
  Shifted marker held for 5.685 s and lost grip, with a 37.9 mm
  minimum aligned gap. The V257 gaps were 82.5 and 40.2 mm.
  Neither layout released. Restored the original finger stiffness.

- V266 and V267 changed the thumb-base closure target on V257
  to −0.12 and +0.12 rad. At −0.12 rad, nominal lost grip
  during lift after holding for 0.180 s. Shifted marker held
  for 7.880 s versus 5.670 s, but timed out on alignment with
  a 63.7 mm minimum aligned gap versus 40.2 mm. At +0.12 rad
  both failed in reach, nominal on lost visibility and shifted
  on failure to settle. Neither setting released in either layout.
  V268 repeated shifted V264 with evaluator-only grip actuator
  clipping telemetry. Both monitored joints were saturated in
  all 84 samples with bilateral contact. The trial reproduced
  the 5.670 s hold and grip loss. Zero thumb-base offset remains
  the shared baseline.

- V269 kept the original grasp through lift and applied a
  −0.12 rad thumb-base offset over 400 ms at the start of
  placement. Both fixed-base layouts timed out on alignment
  without release. Nominal held 8.435 s and reached an 84.4 mm
  minimum aligned gap versus 82.5 mm in V257. Shifted held
  5.480 s and reached 48.3 mm versus 5.670 s and 40.2 mm in
  V257. The shifted evaluator recorded last bilateral contact
  at 3.880 s versus 4.190 s, despite the timeout label.
  The transfer-only thumb offset was removed.

- V270 logged the distance between each encoder-derived fingertip
  geometry center and the current RGB-D cube fit. It reproduced
  the fixed-base V257 results: nominal held 8.435 s and timed out
  on alignment, and shifted held 5.670 s before encoder grip loss.
  Among samples matched to bilateral contact, nominal median
  thumb and middle gaps were 11.1 and 33.1 mm, and shifted gaps
  were 27.5 and 30.1 mm. The shifted medians rose to 93.5 and
  104.8 mm after contact loss. Both distances first exceeded
  60 mm at 4.325 s, after first table contact at 4.275 s.
  This signal distinguished a detached cube in this trial, but
  did not warn before the drop. It remains diagnostic.

- V271 preserved the wrist orientation measured by encoders at
  descent entry on fixed-base V257. V272 also halved the
  descent IK orientation weight from 0.04 to 0.02. Nominal
  held for 8.435 s and timed out in both, with minimum aligned
  gaps of 77.3 and 76.5 mm versus 82.5 mm. Shifted marker held
  for 5.855 and 5.755 s versus 5.670 s, but its minimum aligned
  gaps increased to 45.7 and 53.2 mm from 40.2 mm and both runs
  lost grip. None issued a release. These comparisons used
  existing options. All 125 skill-lab regression tests passed.

- V273 compensated horizontal wrist position for rotation
  about the currently observed cube center on fixed-base V257.
  V274 also preserved the encoder wrist orientation at descent
  entry. V275 instead allowed horizontal corrections during
  otherwise valid descent. Neither variant reached that stage.
  All three reproduced the same outcome: nominal held for
  6.935 s and timed out, while shifted marker lost grip after
  4.945 s and ended 128.2 mm from marker center, up from 43.8 mm
  in V257. No frame met the footprint criterion and no release
  was commanded. Compensation remains off in the baseline.

- V276 chose the best-supported marker height band from the
  current RGB-D detection on fixed-base V257. V277 also
  rejected outlines with an aspect ratio below 0.8. Against
  projected evaluator cube geometry, the shifted marker's
  observed 4 mm clearance decision disagreed on 32 of 63
  descending frames with an estimated margin in V270 and
  V276, and 11 of 54 in V277. Nominal disagreements were
  3 of 237, 1 of 229, and 7 of 239. Nominal held for 8.435 s
  and timed out in both new runs. Shifted marker lost grip
  after 5.670 s in V276 and 5.380 s in V277, with aligned
  gaps of 40.0 and 41.1 mm. None released. The aspect check
  improved the measured threshold agreement in the shifted run
  but worsened the hold, so baseline options remain.

- V278 and V279 changed the encoder-based lift request on
  fixed-base V257 from 120 mm to 90 and 150 mm. At 90 mm,
  nominal timed out with no valid descending footprint after
  a 6.935 s hold. Shifted marker lost grip after 5.520 s with
  a minimum aligned gap of 44.1 mm. At 150 mm, nominal held
  for 8.500 s and finished 7.1 mm from the marker center, but
  the lowest aligned gap increased to 110.4 mm from 82.5 mm.
  Shifted marker lost grip after 4.680 s before valid descent.
  Two runs each required one camera reveal update, versus none
  in V257. Neither height produced a release in either layout.
  The shared 120 mm lift request remains.

- V280 and V281 reduced free-standing V230's wrist smoothing
  gain from 0.35 to 0.20 and 0.275. All four trials held for
  9.315 s and timed out before descent. Only shifted V281
  obtained a valid footprint, on one frame. Neither setting
  improved on V230 or produced a release.
- V282 required free-standing manipulation support soles
  to be within 25 mm of the RGB-D floor and reset the velocity
  estimate on support-set changes. Both layouts always had
  at least one estimated support sole, held for 10.815 s,
  remained upright and timed out without release, reproducing
  V230. The support check is retained. All 130 regression
  tests passed with EGL.

- V283 doubled the free-standing post-descent grace period
  from 1.5 to 3 seconds on V282. V284 additionally held the wrist
  command during release confirmation. Both variants reproduced
  the same trajectory and issued no releases. Nominal held for
  11.090 s and shifted marker for 11.955 s before encoder grip
  loss. Neither gained any new valid descending frames during
  the extra time. The 1.5 s grace remains the baseline.
- V285 kept the descent phase active after alignment was lost,
  retaining the current-frame guard against downward motion
  and the three-second grace. Both layouts lost grip much
  sooner, after 4.190 and 5.605 s, with unchanged minimum
  aligned descending gaps of 61.8 and 95.1 mm under the 4 mm
  footprint filter. Neither released. The baseline still exits
  descent when the observed lateral error exceeds its limit.

- V286 and V287 let the free-standing V282 controller accept
  a hover gap up to 15 or 25 mm below its 65 mm target before
  commanding an upward correction. With 15 mm, nominal never
  descended and timed out after a 9.315 s hold. Shifted held
  10.815 s, descended and reached an 89.9 mm minimum gap with
  at least 4 mm of footprint margin versus 95.1 mm in V282.
  At 25 mm both timed out before descent after holding 9.315 s.
  No trial released. The zero deadband remains the baseline.
  In the V282 descent frames with an onboard gap estimate,
  median absolute gap error against the evaluator was 2.0 mm
  nominal (14 frames) and 1.0 mm shifted (five frames).

- V288 and V289 compared horizontal wrist behavior on
  free-standing V282. At nominal descent entry, the
  commanded wrist height was 16.6 mm below encoder tracking,
  and lateral cube-to-marker error rose from 4.0 to 18.9 mm
  before footprint clearance was lost. V288 anchored the
  horizontal target to the measured wrist at valid descent entry.
  V289 instead allowed ongoing horizontal visual correction.
  With the 4 mm footprint filter, V288 reached 85.6 and
  89.6 mm gaps, and V289 reached 62.2 and 95.1 mm, versus
  61.8 and 95.1 mm in V282. All four held 10.815 s and
  timed out with no release. The baseline remains unchanged.

- V290 restricted yaw updates to frames with a current
  horizontal cube-to-marker offset below 30 mm on free-standing
  V282. V291 also reduced the yaw limit from 0.25 to 0.12 rad.
  All four runs ended 14–16 mm from marker center, but none
  obtained a valid footprint frame or began descent. All held
  9.315 s before timing out, versus 10.815 s with descent in
  V282. Neither option produced a release.

- V292 preserved the encoder-measured wrist orientation
  through lift on fixed-base V257. Nominal held 6.780 s
  and timed out without a valid footprint. Shifted marker
  increased the aligned descending frames from 29 to 47
  and reduced minimum gap from 40.2 to 37.3 mm, but lost
  grip after 5.320 s versus 5.670 s. Neither issued release.
  The shared lift setting remains.
- The skill protocol rejects `move_hand_world` before
  stage execution. The legacy primitive sends an authored
  world-frame hand goal without resolving it from an onboard
  observation. The valid-package regression verifies that no
  motion or host advance occurs. All 132 regression tests passed.

- V293 lengthened the fixed-base lift ramp from 0.75 to
  1.00 s on V257. Shifted marker reached an 11.8 mm evaluator
  gap at the only frame that met the full release condition,
  versus a 40.2 mm minimum aligned gap in V257. It lost grip
  after 5.770 s without accumulating the required confirmations.
  Nominal held for 8.585 s and timed out at an 86.0 mm minimum
  aligned gap. V294 also preserved lift wrist orientation:
  nominal timed out and shifted lost grip, with minimum
  gaps of 84.5 and 45.4 mm. None released.
- Object pose estimation, stationary reach, floor estimation,
  and navigation share the calibrated depth input check.
  Depth must match the RGB image dimensions and have
  finite, positive focal lengths. The tests cover mismatched
  image dimensions and prevent a supplied detection from
  authorizing reach on a depthless frame. All 133 regression
  tests passed.

- V295 held the wrist command during the release confirmation
  on V293. Both layouts reproduced V293, including a single
  shifted-marker release-aligned frame. V296 began the near-surface
  slowdown at 55 rather than 35 mm. Shifted marker still had
  only one aligned frame and lost grip after 5.710 s. Its
  last bilateral contact occurred 115 ms before table contact.
  Nominal was unchanged, so the 35 mm threshold was restored.
- V297 made footprint release also require the current RGB-D
  cube fit to be near both encoder-derived fingertips, using
  calibrated bounds and a 25 mm allowance for estimation error.
  The evaluator showed that the previous qualifying frame was
  already 75 ms past bilateral contact loss, with 53.5 mm of
  cube displacement in the wrist frame. The new guard rejects
  that frame because the middle fingertip gap was 77.0 mm.
  The shifted trial reproduced the 5.770 s hold and grip loss
  with zero release confirmations. All 133 regression tests passed.

- V298–V301 tested initial palm yaw at 20°, 30°, 23°, and
  27° around the shared 25° fixed-base V293 setting. Both
  nominal trials at the wider offsets lost grip at lift after
  raising the cube by only 21–22 mm. The shifted trial lost
  visibility during reach at 20° and never settled at 30°.
  All four runs at the closer offsets stopped at reach settling,
  despite final wrist position errors as low as 8.2 mm.
  No variant reached placement. The 25° setting remains.

- V302 and V303 raised the initial pregrasp and above-object
  targets by 15 and 30 mm on fixed-base V293. At 15 mm
  the cube fell below the visibility threshold during reach
  in both layouts. At 30 mm the approach eliminated reported
  middle-finger table contacts, leaving 34 index-finger contact
  ticks in both layouts. Nominal and shifted then lost grip
  after holds of 3.310 and 3.620 s, down from 8.585 and
  5.770 s. No trial released. The original approach height remains.

- V304 and V305 closed the fingers to 8% and 15% of travel
  during the raised V303 approach to reduce table interference.
  Both reduced index-finger table contact from 34 to 10
  pregrasp ticks in each layout. Neither settled the reach.
  At 8%, final wrist errors were 29.9 and 29.7 mm. At 15%,
  they increased to 92.1 and 101.2 mm. None reached lift or
  released. The open-hand approach remains.

- V306 and V307 set the thumb closure delay to 120 and
  300 ms on fixed-base V293, versus 250 ms. At 120 ms,
  nominal held 4.180 s before losing grip during placement,
  and shifted lost grip at lift after raising the cube only
  5.3 mm. At 300 ms, nominal held 8.590 s and timed out at
  a 110.2 mm minimum aligned gap. Shifted held 5.945 s and
  lost grip with a 39.4 mm minimum aligned gap. Both gaps
  exceeded V293's 86.0 and 11.8 mm. No release was issued.
  The shared 250 ms delay remains.

- V308 and V309 set fixed-base V293 index curl to 0.80 and
  1.15 rad. Nominal holds lasted 8.600 and 8.585 s before
  `place:not_aligned`. Both made index contact throughout lift
  and placement (440 and 1500 steps) and neither released.
  In the shifted layout the first failure was grip loss after
  5.475 and 5.625 s, versus 5.770 s on V293. Index contact
  covered 10 and 334 lift steps and 0 and 38 placement steps,
  versus 104 and 43 on V293. The stronger curl improved lift
  contact but did not sustain it in transfer.

- V310 limited V309 yaw steering to within 30 mm of the
  observed marker center. V311 capped yaw at 0.10 rad and held
  the measured wrist orientation on entry to descent. Nominal
  held 8.585 s in both runs and timed out at `place:not_aligned`.
  Maximum observed footprint margins were 7.0 and 5.8 mm,
  versus 10.7 mm on V309. Shifted marker lost encoder-confirmed
  grip after 4.680 and 4.415 s, versus 5.625 s on V309. No run
  issued release. Both yaw variants were discarded.

- V312 resumed yaw steering when an observed footprint crossed
  the marker boundary while the cube remained more than 60 mm
  above the surface. V313 also raised the yaw cap from 0.25 to
  0.40 rad. Nominal attempted realignment once and five times,
  respectively. V313 reduced the lowest independently measured
  gap on footprint-ready frames to 85.6 mm from 113.0 mm, and
  both timed out after holding 8.585 s. Shifted marker lost
  grip at 5.625 and 5.465 s, versus 5.625 s on V309. None
  produced a release-aligned frame. Removed the experimental
  switch. All 133 regression tests passed with EGL.

- Navigation V150 lowered the V115 walk reference from 0.30
  to 0.18 m/s. V151 also lengthened the swing period from 24
  to 32 control ticks. Straight fell before arrival at minimum
  ranges of 0.342 and 0.763 m. Off-axis fell at 0.927 and
  0.799 m. V115 reached 0.295 and 0.696 m respectively.
  Both blocked controls passed with 4.75 mm displacement,
  and none of the six runs touched a wall. Kept the V115
  speed and swing references for comparison.

- Navigation V152 required a sole from each foot to be within
  20 mm of the RGB-D floor in either direction before ending
  the swing wait during braking. V153 used the latest encoder
  sample for that decision and logged each foot's nearest
  sole clearance. With the default deceleration and swing
  clearance, both reached 0.220 m straight at 0.974 m/s on
  entry and fell. Off-axis fell at 0.713 m. V154 repeated
  the comparison at V134's 0.25 m/s² deceleration and 35 mm
  swing clearance. It reproduced V134's 55 mm straight
  approach, 1.040 m/s entry, and fall. Off-axis fell at
  0.696 m. All three blocked controls passed with zero wall
  contacts in all nine runs. The support check and trace are
  retained. All 133 regression tests passed with EGL.

- Navigation V155–V158 tested earlier range-based braking on
  V154. The assumed deceleration was 0.15, 0.15, 0.175, and
  0.20 m/s², versus 0.25 m/s². V156 disabled the swing wait
  and reproduced V155, which had zero swing-wait ticks. All
  four straight trials fell at 0.593 m. Off-axis improved
  from 0.696 m on V154 to 0.320, 0.320, 0.305, and 0.292 m.
  V158 entered at 1.153 m/s and fell without settling.
  All four blocked controls passed with no wall contacts in
  any trial. No shared setting from this sweep improved both
  walking layouts, so V154 remains the comparison.

- Navigation V159 and V160 estimate braking velocity from
  encoder-derived COM offsets to the soles shared by two
  consecutive support samples. This preserves the velocity
  estimate across partial support changes without introducing
  a jump from a changing support centroid. The estimate still
  resets when no sole is shared. With V154's 0.25 m/s²
  assumption, straight reached 10 mm versus 55 mm but entered
  at 1.061 m/s and fell. Off-axis reproduced the fall at
  0.696 m. At 0.20 m/s², straight and off-axis fell at
  0.566 and 0.311 m before arrival. Both blocked controls
  passed and no trial touched a wall. Retained the velocity
  calculation. All 133 regression tests passed with EGL.

- Navigation V161 and V162 updated V159's RGB-D route and
  range estimate every 80 and 40 ms versus 160 ms. Straight
  fell before arrival at 0.312 and 0.555 m versus 0.010 m
  on V159. Off-axis fell at 0.391 and 0.420 m versus
  0.696 m. Both blocked controls passed with 4.75 mm
  displacement and there were no wall contacts across the
  six trials. The 160 ms cadence remains the comparison.

- V314 weighted the observed marker axis with the smallest
  footprint margin 1.6 times as strongly during alignment.
  Nominal increased from 10 to 19 footprint-ready frames
  and lowered the minimum evaluator gap on those frames
  from 113 to 97 mm. It held 8.585 s and timed out at
  `place:not_aligned`. Shifted increased from 22 to 34
  footprint-ready frames and held 5.780 s versus 5.625 s
  before losing encoder-confirmed grip. V315 also selected
  yaw to maximize the centered footprint margin. It
  reproduced V314 nominal and shortened shifted hold to
  4.440 s with seven footprint-ready frames. None issued
  release. V314 provides the better alignment comparison.

- V316 requested a 55 mm observed hover gap before descent
  on V314. Neither layout produced a footprint-ready frame.
  Nominal timed out after holding 7.085 s and shifted lost
  grip after 2.525 s. V317 instead removed vertical smoothing
  lag and increased the speed bound only during aligned
  descent above the near-surface zone. Nominal improved the
  minimum evaluator gap on footprint-ready frames from 96.9
  to 91.6 mm and still timed out. Shifted dropped from 34
  footprint-ready frames to 15 and lost grip after 5.645 s
  versus 5.780 s. None issued release. Kept V314 for comparison.

- V318 continued horizontal servo corrections during
  descent on V314. Nominal gained six footprint-ready
  frames but still timed out at a minimum aligned evaluator
  gap of 97.5 mm. Shifted held 5.800 s versus 5.780 s with
  32 versus 34 footprint-ready frames. V319 additionally
  compensated for the change in cube center predicted from
  commanded wrist rotation. Nominal had 17 footprint-ready
  frames at a minimum gap of 111.9 mm. Shifted lost grip
  at 4.385 s with zero footprint-ready frames. None issued
  release. V314 remains the comparison.

- V320 and V321 commanded an additional 0.04 and 0.10 rad
  of pinch when the current RGB-D cube center was more than
  15 mm off the encoder-derived pinch axis. Both activated on
  298 nominal and 174 shifted observations. The shifted
  control's thumb and middle actuators were already saturated
  on 87 and 85 of 88 sampled placement ticks. Extra travel
  changed the encoder target errors but reproduced V314's
  physics, including 19 and 34 footprint-ready frames and
  holds of 8.585 and 5.780 s. Nominal timed out and shifted
  lost grip. None issued release. Kept zero additional preload.

- V322 and V323 relaxed 25% and 65% of the commanded
  index closure during transfer on V314. At 25%, nominal
  increased from 19 to 42 footprint-ready frames with the
  fingers near the cube. The smallest evaluator gap on
  those frames improved from 96.9 to 34.9 mm and the RGB-D
  estimate reached 27.6 mm at that frame. It timed out at
  8.585 s. Shifted increased from 34 to 42 such frames
  and reduced the gap from 38.0 to 36.2 mm before grip loss
  at 5.650 s. Its apparent below-marker measurement
  occurred after the cube had left the pinch. At 65%,
  both layouts lost grip after 8.000 and 5.695 s with
  minimum grip-qualified gaps of 47.1 and 36.9 mm.
  No variant released. V322 is the next descent comparison.

- V324 applied direct vertical correction and increased the
  speed bound only during aligned descent on V322. Nominal
  reached a 33.0 mm evaluator gap with the fingers near the
  cube, versus 34.9 mm, and timed out. Shifted held 5.990 s
  versus 5.650 s, but its minimum grip-qualified gap increased
  from 36.2 to 48.5 mm. V325 extended the placement window
  from six to eight seconds and held the wrist on any
  release-confirmation frame. No such frame occurred.
  Nominal lost grip after 8.885 s with the same 34.9 mm
  minimum. Shifted reproduced V322. None issued release.

- V326 allowed up to 2 mm of sideways correction per axis
  without retreating when the current footprint remained
  contained but had less than 4 mm of margin and the cube
  was 15–35 mm above the surface. Downward motion remained
  guarded. The correction applied on 15 nominal and seven
  shifted observations. Both had 36 grip-qualified footprint
  frames versus 42 on V322. Nominal timed out at an evaluator
  gap of 42.8 mm versus 34.9 mm, and shifted lost grip after
  5.660 s with the same 36.2 mm minimum gap. Neither released.
  Removed the experimental switch. All 133 regression tests
  passed with EGL during the comparison.

- V327 held the encoder-derived wrist orientation on entry
  to descent on V322. Nominal increased from 42 to 58
  grip-qualified footprint frames but timed out with a
  minimum evaluator gap of 38.5 mm versus 34.9 mm.
  Shifted lost grip at 5.600 s and reached 37.7 mm versus
  36.2 mm. V328 also anchored horizontal wrist commands
  during aligned descent. Both layouts lost grip, with
  minima of 45.9 and 45.3 mm and 37 and 23 grip-qualified
  footprint frames. No variant issued release.

- V329 leveled the held cube using the current RGB-D face
  fit during descent on V322. V330 began leveling during
  transfer. Both lost grip in both layouts and issued no
  release. V329 held 5.730 s nominal and 5.365 s shifted,
  reaching grip-qualified gaps of 56.0 and 71.4 mm versus
  34.9 and 36.2 mm on V322. V330 held 6.595 and 4.300 s.
  Nominal had no grip-qualified alignment frames and shifted
  reached 70.0 mm. Kept the V322 wrist control.

- Free-standing V331 applied V322's footprint axis weighting
  to the free-standing V192-style controller. The trial also
  supplied V322's index settings, but the opposed-closure
  grasp holds the index open, so those settings had no effect.
  Nominal and shifted lifted 111 and 137 mm and held 10.345
  and 8.630 s before grip loss. They obtained eight and two
  footprint-ready observations and issued no release. V332
  instead ran the fixed-base V322 setup with free-standing
  support and stance feedback enabled. Neither layout settled
  in reach, so the controller did not close the hand or lift.
  The free-standing reach and grasp sequence remains necessary
  to reach the placement phase in these comparisons.

- Free-standing V333 and V334 added index support only
  after the opposed pinch had closed and lifted the cube.
  They ramped to 45% and 85% of the standard index curl
  over 400 ms at the start of placement. At 45%, evaluated
  index contact was absent. At 85%, there were 12 nominal
  and six shifted contact ticks. Nominal hold fell from
  10.345 s in V331 to 8.355 and 8.060 s. Shifted held
  8.680 and 8.580 s versus 8.630 s. All four trials lost
  grip without release. These runs used the standard
  index scale instead of V331's 1.15 while testing the
  post-lift ramp. Removed the experimental switch.
  All 133 regression tests passed with EGL during the comparison.

- Free-standing V335 halved V331's placement observation
  interval from 50 to 25 ms. V336 also used the direct
  vertical correction and doubled descent gain when the
  cube was aligned and clear of the surface. Shifted
  entered descent in both trials, with 18 and 31 descent
  observations versus zero on V331. Both shifted trials
  still had just two grip-qualified footprint frames
  and reached 53.2 mm above the marker before grip loss.
  Nominal reached 52.8 and 53.9 mm versus 50.8 mm and
  lost grip after 8.575 and 8.525 s, versus 10.345 s.
  None issued release. Kept V331 as the comparison.

- Free-standing V337 and V338 changed the latched pinch
  preload from 0.16 rad on V331 to 0.08 and 0.23 rad.
  Both changed encoder target errors by the commanded
  amount but reproduced the 10.345 s nominal and 8.630 s
  shifted holds, including the same alignment counts and
  minimum gaps. At 0.08 rad, the monitored thumb and middle
  motors were still saturated on 181 and 180 of 184 nominal
  placement samples and 147 and 146 of 150 shifted samples.
  All four trials lost grip without release. Kept 0.16 rad.

- Free-standing V339 and V340 changed V331's observed
  pre-descent hover gap from 65 mm to 50 and 80 mm.
  At 50 mm nominal lost grip at 4.060 s without
  a footprint-ready observation. Shifted held 10.815 s
  and timed out at a grip-qualified evaluator gap of 79.3 mm.
  At 80 mm nominal lost grip at 8.980 s after reaching
  64.4 mm. Shifted held 10.815 s with 133 descent
  observations and reached 36.3 mm versus 54.2 mm on V331.
  It timed out before release. The RGB-D marker fit was
  available on 190 of 190 shifted observations at 80 mm.
  No release occurred. The 80 mm hover improved shifted
  descent while the 65 mm comparison remained better in nominal.

- Free-standing V341 and V342 tested shared hover gaps of
  70 and 75 mm. At 70 mm, nominal held 10.815 s and timed
  out with a minimum grip-qualified gap of 68.6 mm.
  Shifted lost grip after 8.795 s without starting descent.
  At 75 mm, both started descent and then lost grip
  after 9.130 and 8.950 s at minimum grip-qualified gaps
  of 52.3 and 61.4 mm. Neither intermediate height
  improved the minimum gap over 65 mm in both layouts.
  No run issued release.

- Free-standing V343 and V344 removed the upward retreat on
  footprint loss while keeping the downward descent guard.
  At the 65 mm hover, nominal lost grip at 5.805 s versus
  10.345 s with retreat, with similar minimum grip-qualified
  gaps of 51.5 and 50.8 mm. Shifted reproduced V331 and
  never entered descent. At the 80 mm hover, nominal
  reproduced V340, while shifted lost grip at 7.505 s
  and reached 63.4 mm versus 36.3 mm with retreat.
  No run issued release. Kept upward retreat enabled.

- Navigation V163 blended standing support into V159's
  gait as the observed stopping room shrank. Straight
  fell at 0.533 m versus 0.010 m. Off-axis entered
  at 0.618 m/s and reached 0.150 m versus 0.696 m
  before falling with zero settled time. V164 also
  added 15% support compensation during gait and fell
  at 0.536 m straight and 0.846 m off-axis. Both blocked
  controls passed with 4.75 mm displacement. No run
  contacted a wall. Kept V159 as the shared comparison.

- Navigation V165 and V166 removed the swing-completion
  wait during braking on V159 and V163, respectively.
  V165 straight fell outside arrival at 0.472 m versus
  0.010 m with the wait. Off-axis moved from 0.696 to
  0.695 m and fell. V166 reproduced V163, whose wait
  never activated. Its off-axis run slowed to 0.07 m/s
  at 0.62 m from the target, resumed gait, and entered
  at 0.618 m/s before falling at 0.150 m minimum range.
  Both blocked controls passed and all six runs had zero
  wall contacts. The off-axis trace distinguishes the
  first brake, which slowed the robot outside arrival,
  from the second brake, during which it accelerated.

- Navigation V167 and V168 added forward swing-foot
  placement during braking to V159 and V163. The landing
  offset reached its 80 mm bound in both walking layouts.
  V167 straight entered at 1.091 m/s and fell at 25 mm
  minimum range. Off-axis fell at 0.703 m. V168 straight
  reproduced V163's fall at 0.533 m. V168 off-axis stayed
  upright through the five-second trial but remained
  0.542 m from the goal at its nearest. Its first failure
  was `goal_not_reached`. Both blocked controls passed
  and none of the six trials touched a wall.

- Navigation V169 and V170 increased V168's stride cap
  from 70 mm to 90 and 100 mm. In V168 the off-axis
  range reached about 0.54 m around 4.2 s and grew to
  about 0.57 m by the cutoff, so it was no longer closing
  at five seconds. At 90 mm straight lost the RGB-D
  floor estimate at 0.163 m minimum range. Off-axis
  fell at 0.760 m. At 100 mm both fell, at 0.345 and
  0.738 m respectively. Both blocked controls passed
  and there were no wall contacts. Kept the 70 mm cap
  for the upright off-axis comparison.

- Navigation V171 and V172 kept V168's 70 mm stride cap
  and compared turn-dependent swing timing with a fixed
  560 ms period, versus the 480 ms baseline. Straight fell
  at 0.597 and 0.500 m. Off-axis fell at 0.633 and 0.593 m,
  whereas the baseline stayed upright and reached 0.542 m.
  Both blocked controls passed and none of the six runs
  touched a wall. Kept the 480 ms swing timing.

- Navigation V173 and V174 increased V168's minimum gait
  share during the approach blend from 0.15 to 0.25 and
  0.35. The new trace showed eight walking ticks at the
  minimum in each visible layout. Straight fell at 0.539
  and 0.541 m. Off-axis fell at 0.562 m with the 0.25
  minimum. At 0.35 it entered at 0.520 m/s and reached
  56 mm, then fell without settling. V168 stayed upright
  but only reached 0.542 m. Both blocked controls passed
  and there were no wall contacts. The default remains
  0.15 and the override reproduces the comparison.

- Navigation V175 reduced swing clearance with the range
  slowdown on V174. V176 also shifted the pelvis reference
  rearward using the observed stopping room. Straight fell
  at 0.541 and 0.544 m. V175 off-axis fell at 0.532 m.
  V176 stayed upright for five seconds with a minimum
  range of 0.536 m and finished 0.708 m from the goal.
  Both blocked controls passed and no run touched a wall.
  The shorter swing and rearward shift did not produce
  a settled arrival.

- Navigation V177 and V178 kept the rearward pelvis correction
  but restored the constant 35 mm swing clearance. They used
  gait blend minima of 0.35 and 0.15. Straight fell at 0.544
  and 0.534 m. Off-axis entered at 0.873 and 0.899 m/s and
  fell at 0.197 and 0.270 m. The rearward correction reached
  46 mm off-axis. V176 with scaled swing clearance stayed
  upright but never arrived. Both new blocked controls passed
  and no trial touched a wall.

- Navigation V179 and V180 required a current RGB-D floor
  proximity check before allocating support compensation
  to a sole during any walking blend. The startup and
  approach blends previously bypassed that check when
  explicit gait support was disabled. V179 reproduced
  V159's falls at 0.010 m straight and 0.696 m off-axis.
  With V174's approach blend, V180 fell at 0.534 and
  0.574 m, and withheld unsupported compensation on 35
  off-axis physics substeps. Both blocked controls passed
  and no trial touched a wall. Retained the support gate.

- Navigation V181 and V182 discard sole samples outside the
  25 mm floor tolerance before choosing the lowest plausible
  support height. An implausibly low sample had been able
  to disqualify all plausible support. V181 reduced
  off-axis substeps without support from 35 to three,
  but still fell at 0.573 m. Straight reproduced V180's
  fall at 0.534 m. With a 0.15 gait blend minimum, V182
  fell at 0.548 m straight and 0.280 m off-axis. Both
  blocked controls passed with no wall contacts in any trial.
  Retained the corrected sole selection.

- Free-standing V345 and V346 applied the navigation sole
  selection correction to manipulation. The controller now
  discards depth-inconsistent sole heights before selecting
  the lowest plausible support. At the 65 and 80 mm hover
  settings it reproduced the V331 and V340 hold times and
  first failures in both layouts. All four trials recorded
  zero substeps without estimated support and zero release.
  Retained the correction. All 133 regression tests passed
  with EGL.

- Navigation V183 and V184 lowered V182's body yaw cap
  from 0.55 rad to 0.20 and 0.35 rad. Both reproduced
  the straight fall at 0.548 m. The 0.20 rad cap made
  off-axis fall farther from the goal, at 0.792 m versus
  0.280 m on V182. At 0.35 rad, off-axis reproduced
  V182's 0.280 m minimum range and 1.201 m/s entry speed
  before falling. Both blocked controls passed and no
  trial touched a wall. Kept the existing yaw cap.

- Navigation V185 and V186 let encoder-derived sole heights
  override the scheduled swing side with approach gait minima
  of 0.15 and 0.35. Straight made four overrides in each run
  and fell at 0.548 and 0.533 m. Off-axis made 18 overrides
  in each run and fell at 0.661 m, versus 0.280 and 0.573 m
  on the respective controls V182 and V181. Both blocked
  controls passed and no trial touched a wall. The scheduled
  swing side remains the default.

- Navigation V187 applied lateral landing correction from
  camera-derived lean on V182. V188 used the 80 ms lean
  prediction with the smaller correction cap. Corrections
  reached about 30 and 15 mm. Straight fell at 0.557 and
  0.560 m, versus 0.548 m on V182. Off-axis fell at 0.746
  and 0.772 m, versus 0.280 m. Both blocked controls passed
  and no trial touched a wall. Kept the uncorrected landing
  reference for this controller.

- Navigation V189 and V190 refreshed the RGB-D floor estimate
  every 40 and 20 ms on V182, versus 80 ms. Route planning
  remained at 160 ms. Straight fell at 0.500 and 0.494 m
  versus 0.548 m. Off-axis fell at 0.846 and 0.576 m versus
  0.280 m. Both blocked controls passed and no trial touched
  a wall. Kept the 80 ms floor cadence for this comparison.

- Fixed-base V347 and V348 reduced V322's near-surface
  descent step cap from 4 mm to 2 and 1 mm. Nominal
  increased from 42 grip-qualified footprint observations
  to 54 and 70. The minimum evaluator gap improved from
  34.9 mm to 33.0 and 32.6 mm. The camera estimate reached
  26.8 mm at the smaller cap, above the 25 mm release
  limit. Both nominal runs timed out after 8.585 s.
  Shifted reproduced V322's 5.650 s grip loss and 36.2 mm
  grip-qualified gap. No run issued release.

- Fixed-base V349 increased vertical speed above the
  near-surface zone on V348 while keeping the 1 mm cap
  near the surface. V350 also used the direct vertical
  command during that faster segment. Nominal timed out
  with minimum grip-qualified RGB-D gaps of 32.8 and
  33.9 mm versus 26.8 mm on V348. Shifted held 6.115
  and 5.990 s versus 5.650 s but lost grip with larger
  minimum observed gaps of 44.3 and 46.3 mm.
  Neither produced a release-confirmation frame.

- Fixed-base V351 and V352 reduced V348's descent gain
  from 2 to 1 and 1.5. Nominal timed out with minimum
  grip-qualified RGB-D gaps of 34.4 and 30.0 mm.
  Shifted held 6.140 s in both runs, versus 5.650 s,
  and lost grip at minimum observed gaps of 35.5 and
  34.4 mm. V353 instead retained gain 2, extended the
  placement window to eight seconds, and held the wrist
  during release confirmation. Nominal entered the 25 mm
  window at 23.7 mm and collected four of seven required
  confirmations before losing grip at 8.660 s. Shifted
  reproduced V348. No variant issued release.

- Fixed-base V354 and V355 raised V353's near-surface
  step cap from 1 mm to 1.5 and 2 mm. Nominal lost grip
  at 8.495 and 8.935 s, with minimum grip-qualified
  observed gaps of 25.2 and 26.9 mm. Shifted reproduced
  the 5.650 s grip loss and 33.8 mm observed gap.
  Neither reached the release window. The V353 evaluator
  trace also showed 37.9–39.5 mm of cube displacement
  relative to its initial wrist grasp across the four
  confirmation frames. Nominal was already slipping
  during those confirmations. Kept the seven-frame gate.

- Fixed-base V356 and V357 lowered V353's transfer index
  relaxation from 25% to 12% and 18%. At 12%, nominal
  held 10.585 s and timed out with a minimum grip-qualified
  RGB-D gap of 61.4 mm. At 18% it lost grip at 7.420 s
  and reached 65.8 mm. Shifted lost grip at 5.675 s under
  both settings, with minimum observed gaps of 34.0 and
  35.2 mm. Neither produced a release-confirmation frame.
  Kept the 25% setting as the descent comparison.

- Fixed-base V358 and V359 raised V353's transfer index
  relaxation from 25% to 30% and 40%. At 30% nominal
  lost grip at 8.040 s after reaching a grip-qualified
  RGB-D gap of 49.5 mm. Shifted reached 33.3 mm and
  lost grip at 5.680 s. At 40% both layouts reached
  within 4.4 mm of the 25 mm release window, at minimum
  gaps of 29.3 and 29.4 mm. Both lost grip after 8.310
  and 5.710 s. No run recorded a release-confirmation frame.

- Fixed-base V360 and V361 varied V359's wrist target
  smoothing gain from 0.35 to 0.25 and 0.45. At 0.25
  nominal and shifted lost grip at 7.975 and 6.205 s,
  with grip-qualified observed gaps of 33.4 and 30.4 mm.
  At 0.45 they lost grip at 8.310 and 6.000 s, with
  observed gaps of 41.5 and 47.2 mm. Both produced larger
  gaps than V359's 29.3 and 29.4 mm. Neither produced
  a release-confirmation frame. Kept the 0.35 gain.

- Fixed-base V362 chose the dominant RGB-D marker plane
  around the current detection on V359. Nominal lost grip
  at 8.290 s with a 28.7 mm minimum observed gap. Shifted
  reached 24.5 mm and recorded one release-confirmation
  frame before losing grip at 5.760 s. The evaluator gap
  was 24.0 mm on that frame, with 38.3 mm of displacement
  relative to the initial wrist grasp. V363 also required
  a near-square marker fit and lost grip in both layouts
  at minimum observed gaps of 33.8 and 39.1 mm. No run
  issued release. The dominant plane is the closer shifted
  comparison, while both closest cases still show grip slip.

- Fixed-base V364 and V365 changed V362's encoder lift
  height from 120 mm to 105 and 135 mm. At 105 mm both
  lost grip sooner, after 7.570 and 4.685 s, with minimum
  grip-qualified RGB-D gaps of 32.3 and 26.3 mm. At
  135 mm both held longer, for 8.710 and 5.900 s, but
  reached only 36.8 and 38.5 mm. Neither produced a
  release-confirmation frame. Kept the 120 mm lift for
  the closer shared comparison.

- Fixed-base V366 and V367 changed V362's lift ramp from
  1.0 s to 0.9 and 1.1 s. At 0.9 s, nominal and shifted
  lost grip at 8.430 and 5.575 s with grip-qualified
  observed gaps of 29.5 and 35.8 mm. At 1.1 s, nominal
  held 9.190 s versus 8.290 s and reached 30.9 mm.
  Shifted held 5.750 s and reached 24.1 mm for one
  confirmation before losing grip. V362 also had one
  shifted confirmation. No trial issued release.

- Fixed-base V368 and V369 shifted V362's camera-derived
  approach target laterally by −5 and +5 mm. Nominal
  reach did not settle with either offset, and shifted
  reach did not settle at +5 mm. At −5 mm shifted lifted
  148 mm, held 4.840 s, then lost grip at a minimum
  grip-qualified observed gap of 32.1 mm versus 24.5 mm
  on V362. No run issued release. Kept the unshifted
  camera-derived target.

- Fixed-base V370 and V371 applied transfer-only wrist
  yaw offsets of −0.06 and +0.06 rad on V362. Negative yaw
  improved nominal to one confirmation at a 20.4 mm
  observed gap and extended shifted hold from 5.760 to
  6.275 s, but the shifted gap increased to 34.0 mm.
  Positive yaw lost grip in both layouts at minimum
  observed gaps of 29.4 and 48.8 mm. Neither issued
  release. The negative offset remains a comparison for
  nominal placement, with the zero-offset control for
  the closer shifted attempt.

- Fixed-base V372 preserved the encoder-derived wrist
  orientation through lift on V362. V373 also preserved
  it on descent entry. Both shortened nominal hold from
  8.290 s to 5.375 and 5.345 s. Shifted hold increased
  from 5.760 s to 6.590 and 6.600 s, but the minimum
  grip-qualified RGB-D gap increased from 24.5 mm to
  49.8 and 51.9 mm. All four trials lost grip and none
  reached release confirmation. Kept V362 for comparison.

- Fixed-base V374 and V375 changed V362's middle-finger
  curl scale from 1.25 to 1.10 and 1.40. At 1.10,
  nominal reached 27.8 mm with 89 grip-qualified
  observations before losing grip at 7.275 s. Shifted
  lost grip at 4.615 s with a 72.0 mm minimum. At 1.40
  both held slightly longer than V362, but their minimum
  observed gaps grew to 31.9 and 47.0 mm. No variant
  recorded a confirmation or issued release. Kept 1.25.

- Fixed-base V376 and V377 lowered V362's placement gain
  from 1.0 to 0.75 and 0.85. In V362 the evaluator measured
  about 16 mm of wrist-relative slip one second into shifted
  placement, after almost none at the first observation.
  The lower gains yielded one nominal confirmation each at
  observed gaps of 24.1 and 23.2 mm before grip loss.
  Shifted lost grip after 5.610 and 5.925 s at observed
  gaps of 38.4 and 36.8 mm, versus 24.5 mm on V362.
  No variant issued release.

- Fixed-base V378 and V379 changed V362's arm tracking
  gain from 35 to 31 and 39 across all arm phases. At
  31 both layouts lost encoder-confirmed grip during
  lift. At 39 shifted reach did not settle. Nominal
  reached placement, then lost grip at 7.865 s with
  a minimum grip-qualified observed gap of 52.0 mm.
  None issued release. Kept the gain at 35. This sweep
  changed the reach and lift dynamics as well as transfer.

- Fixed-base V380 and V381 changed arm gain only during
  placement to 31 and 39, keeping V362's gain of 35
  through reach, closure and lift. All four reached
  placement. The higher gain extended nominal and shifted
  holds to 8.855 and 6.160 s from 8.290 and 5.760 s.
  Both gains increased the minimum grip-qualified observed
  gaps to about 35 mm nominal and 39–42 mm shifted.
  All four lost grip without a release-confirmation frame.
  Removed the experimental gain override.

- Fixed-base V382 tested whether the segment joining the
  two encoder-derived fingertip geometry centers crossed
  the interior of the current RGB-D cube fit, inset by 5 mm.
  Initial trace writes failed on a NumPy boolean and were
  rerun after conversion. V382b rejected the shifted frame
  with 38.3 mm of evaluator slip, but rejected every registered
  placement observation in both layouts (310 nominal and
  182 shifted), including the early held cube. Both hold
  times reproduced V362. Removed the experimental gate
  because the fingertip geometry centers did not represent
  the contact points. All 133 regression tests passed
  during the comparison.

- Fixed-base V383 logged distances from the calibrated
  fingertip collision meshes to a cube proxy fitted from
  the current head RGB-D frame. Encoder kinematics place
  the fingers. At entry to placement both fingertip meshes
  were within 2.2 mm of the fitted cube in each layout.
  On the shifted frame admitted by the center-distance
  release check, the mesh gaps were 2.3 and 27.9 mm while
  the independent evaluator measured 38.3 mm of slip.
  The diagnostic reproduced V362's holds of 8.290 and
  5.760 s. Both lost grip without release. The mesh gaps
  are logged for comparison with physical contact.

- Fixed-base V384 required both calibrated mesh distances
  to be at most 10 mm for footprint release, using the
  current camera fit and joint encoders. Both layouts passed
  the grip check at the first placement observation.
  Nominal passed it on 298 of 310 observations and shifted
  on 167 of 182. The 27.9 mm middle-finger separation
  rejected V383's one shifted confirmation. Both layouts
  reproduced the same grip-loss times and no release.
  Retained the mesh gate. All 133 regression tests passed.

- Fixed-base V385 and V386 held the wrist command during
  descent when the current cube mesh was more than 10 mm
  from either fingertip. V385 applied the pause to V353,
  and V386 applied it to V384. The controller paused
  on four and seven observations in V385, and zero and
  six in V386, nominal and shifted respectively. All
  hold times and grip-loss failures matched their controls.
  V385 reproduced four nominal confirmation frames even
  with the mesh gate. No run issued release. Removed the
  experimental pause since it did not restore the grip.

- Fixed-base V387 and V388 tried earlier wrist pauses
  at 3 and 6 mm fingertip mesh separation on V384.
  Both paused on two nominal and six shifted observations,
  and reproduced the 8.290 and 5.760 s grip losses.
  At the first nominal observation above either threshold
  (9.9 mm), the independent contact trace already showed
  loss of both contacts. At the first shifted observation
  above either threshold (11.5 mm), middle-finger contact
  had already ended. No run issued release. Removed the
  experimental pause.

- Fixed-base V389 and V390 let the horizontal servo
  continue on aligned descent frames, applying the change
  to the V353 and V384 settings with the current mesh gate.
  V389 nominal lost grip at 8.655 s at a minimum observed
  grip-qualified gap of 28.7 mm and did not reproduce
  V385's four confirmations. Shifted held 6.240 s versus
  5.650 s but reached 39.4 mm. V390 lost grip at 8.540
  and 5.605 s with minimum gaps of 34.4 and 38.8 mm.
  No run issued release. Kept the horizontal hold.

- Navigation V191 and V192 widened the swing landing stance
  in V182 from 210 mm to 220 and 240 mm. Straight fell
  at 0.569 and 0.516 m versus 0.548 m. Off-axis fell at
  0.540 and 0.463 m versus 0.280 m. Both blocked controls
  passed and none of the six runs touched a wall.
  Kept the 210 mm stance width for comparison.

- Navigation V193 and V194 replayed V169's 90 mm stride
  with the corrected support selection, with and without
  the dense floor retry. The recorded V169 failure frame
  had insufficient plane support at stride 4, 2 and 1,
  with 210/1052, 758/4188 and 1521/16685 inliers.
  Both new straight runs entered at 0.783 m/s and fell
  at 0.107 m without losing the floor estimate. Both
  off-axis runs fell at 0.760 m. Dense recovery never
  activated. Both blocked controls passed and no trial
  touched a wall.

- Navigation V195 and V196 changed the stopping-distance
  deceleration assumption from 0.25 to 0.20 and 0.30 m/s²
  on V193. Straight entered at 0.939 and 0.893 m/s versus
  0.783 m/s. The former fell at 0.144 m, and the latter
  lost its floor estimate at 0.139 m. Off-axis fell at
  0.624 and 0.760 m. Both blocked controls passed.
  V197 enabled dense floor recovery on V196 straight.
  It recovered the floor once and fell at 0.117 m.
  No trial touched a wall. Kept the 0.25 m/s² comparison.

- Navigation V198 and V199 extended V193's gait blend ramp
  from 400 ms to 600 and 800 ms. Straight fell before arrival
  at 0.760 and 0.437 m versus 0.107 m on V193. Off-axis
  fell at 0.463 and 0.523 m versus 0.760 m. Neither
  entered the arrival zone. Both blocked controls passed
  and no trial touched a wall. Kept the 400 ms ramp.

- Navigation V200 and V201 extended V193's clearance
  slowdown radius from 0.70 m to 0.80 and 0.90 m.
  At 0.80 m straight reproduced the 0.783 m/s entry
  and fall at 0.107 m. At 0.90 m it entered at 0.787
  m/s and fell at 0.105 m. Both off-axis trials reproduced
  the fall at 0.760 m. The controller uses the smaller
  of this slowdown multiplier and the range-braking
  multiplier. Both blocked controls passed and no trial
  touched a wall. Kept the 0.70 m comparison.

- Navigation V202 disabled V193's forward braking foot
  offset, which reached its 80 mm cap straight but was
  never applied off-axis. V203 also enabled rearward
  pelvis correction. Straight entered at 0.771 m/s
  under both variants, versus 0.783 m/s, and fell
  at 0.111 and 0.112 m. Both off-axis runs reproduced
  the fall at 0.760 m. Both blocked controls passed
  and no trial touched a wall.

- Navigation V204 removed the target-range feedforward
  braking term from V203 while retaining support feedback.
  V205 also disabled swing landing assistance and reproduced
  V204, which made no landing assistance updates. Straight
  started standing recovery with both feet in contact at
  0.835 m/s, then entered the arrival zone at 0.788 m/s
  and fell at 0.187 m. Off-axis reached 0.215 m and fell
  after entering at 0.644 m/s, versus a fall outside arrival
  at 0.760 m on V203. Both blocked controls passed and no
  run touched a wall.

- Navigation V206 and V207 increased V205's support
  velocity damping from 1.7 to 2.5 and 3.4. Straight
  entered at 0.812 and 0.813 m/s versus 0.788 m/s
  and fell at 0.179 and 0.181 m. At 2.5 off-axis
  fell before arrival at 0.496 m. At 3.4 off-axis
  stayed upright for five seconds and reached 0.474 m,
  failing to enter the arrival zone. Both blocked controls
  passed with no wall contacts. Kept the 1.7 default and
  retained the override for reproduction.

- Navigation V208–V211 increased V207's minimum gait
  share to 0.25, 0.35, 0.45 and 0.55. The off-axis
  control had stopped closing near 0.48 m before
  the cutoff and never reduced gait share below 0.379,
  so the first two overrides had no effect there.
  At 0.45 and 0.55 off-axis stayed upright but only
  reached 0.480 and 0.464 m. Straight reached 54 and
  37 mm at the higher settings, entering at 0.880
  and 0.861 m/s before falling. At the two lower
  settings it fell or lost the floor estimate.
  All four blocked controls passed without wall contact.

- Navigation V212 and V213 reduced the nominal walk
  speed on V211 from 0.30 to 0.24 and 0.27 m/s.
  At 0.24, straight fell before arrival at 0.823 m.
  At 0.27, straight entered at 0.497 m/s versus
  0.861 m/s, then fell at 0.115 m. Off-axis fell
  at 0.864 and 0.820 m, while V211 stayed upright
  and reached 0.464 m. Both blocked controls passed
  and no trial touched a wall.

- Navigation V214 and V215 raised the per-axis support
  braking acceleration cap on V213 from 0.8 to 1.1 and
  1.5 m/s². Straight completed five seconds without
  crossing the fall threshold in both trials. At 1.1 it
  entered at 0.542 m/s, reached 0.235 m, and drifted
  out to 0.470 m with zero settled time. At 1.5 it
  reached 0.378 m without entering the arrival zone.
  Off-axis reproduced the fall at 0.820 m. Both blocked
  controls passed and no trial touched a wall. Retained
  the override with its 0.8 m/s² default. All 133 tests passed.

- Navigation V216 and V217 used damping 1.7 and 2.5
  with V214's 1.1 m/s² brake cap. Straight entered at
  0.500 and 0.493 m/s but fell at 0.117 and 0.113 m.
  Off-axis reproduced the fall at 0.820 m. In V214's
  surviving straight trace, the marker became unobserved
  after arrival at tick 192. The controller stayed in
  standing recovery as evaluator range grew from about
  0.24 to 0.47 m. Both new blocked controls passed and
  no run touched a wall.

- Navigation V218 and V219 lengthened V214's interpolation
  from the measured recovery posture to neutral standing from
  500 ms to 800 and 1200 ms. Straight reached 92 and 95 mm,
  entering at 0.503 and 0.588 m/s before falling. V214 stayed
  upright but drifted out of arrival. Off-axis reproduced
  the fall at 0.820 m, and both blocked controls passed.
  No run touched a wall. Restored the 500 ms interpolation.

- Navigation V220–V222 shortened V214's transition to
  neutral standing from 500 ms to 200, 300 and 400 ms.
  Straight stayed upright for five seconds in all three
  runs but remained outside arrival, reaching 0.460,
  0.437 and 0.391 m. V214 entered and later drifted
  out of the arrival zone. The 200 and 300 ms off-axis
  runs reproduced the fall at 0.820 m and both blocked
  controls passed. V222 was a straight-only diagnostic.
  No trial touched a wall. Restored the 500 ms transition.

- Navigation V223 and V224 varied the speed threshold
  for resuming gait after a braking pause from 0.12 to
  0.08 and 0.16 m/s on V214. Straight entered at
  0.488 and 0.163 m/s, then fell at 0.118 and 0.052 m.
  V224 was still executing a step on entry; its next
  route update lost the marker and stopped stepping.
  It never met the settled-arrival criteria. Off-axis
  reproduced the fall at 0.820 m. Both blocked controls
  passed and no run touched a wall. The default remains
  0.12 m/s, with an override for reproduction.

- Navigation V225 and V226 shortened V224's route update
  interval from 160 ms to 80 and 40 ms. At 80 ms straight
  entered at 0.567 m/s versus 0.163 m/s and fell at 0.189 m.
  At 40 ms straight fell outside arrival at 0.428 m.
  Off-axis fell at 0.802 and 0.820 m. Neither variant
  recorded settled arrival. Both blocked controls passed
  and no trial touched a wall. Kept the 160 ms comparison.

- Navigation V227 and V228 scaled the forward references
  to 60% and 80% when the current RGB-D goal range was
  below 0.50 m. Straight entered at 0.124 and 0.129 m/s
  versus 0.163 m/s on V224. At 60% it reached 32 mm
  before losing the floor estimate. At 80% it fell at
  150 mm. V229 retried the floor fit on V227 straight,
  recovered it once, and then fell with zero settled time.
  Both off-axis runs reproduced the fall at 0.820 m.
  Both blocked controls passed and no trial touched a wall.
  The scale defaults to 1.0 and can reproduce the trials.

- Navigation V230 and V231 reduced V229's final forward
  scale from 0.60 to 0.30 and 0.45. Straight entered at
  0.172 and 0.126 m/s and fell at 0.193 and 0.019 m.
  Neither settled. In V229, the evaluator recorded 49
  ticks in the arrival region, none below the 0.10 m/s
  settling limit and only nine with both feet contacting
  the floor. Off-axis reproduced the fall at 0.820 m
  in both new runs. Both blocked controls passed and no
  trial touched a wall.

- Navigation V232 and V233 scaled swing clearance with
  the range slowdown, with final forward scales of 0.45
  and 0.60. Straight stayed upright for five seconds on
  both settings, reaching 0.432 m in each trial without
  entering arrival, versus 0.019 and 0.032 m before
  falling on the constant-clearance comparisons. Off-axis
  fell at 0.820 m in both runs. Both blocked controls
  passed and no trial touched a wall.

- Navigation V234 and V235 tested constant swing clearances
  of 25 and 30 mm on V231, versus its constant 35 mm.
  Changing the constant affects the full walk, including
  before the final approach. Straight fell at 0.628 and
  0.675 m versus 0.019 m. Off-axis fell at 0.820 and
  0.828 m. Both blocked controls passed, and no trial
  touched a wall. Neither intermediate constant preserved
  the upright straight runs seen with range-scaled clearance.

- Navigation V236 and V237 reduced the 35 mm swing height
  to 65% and 85% only when the current RGB-D goal range
  was below 0.50 m. Straight entered at 0.164 and 0.303
  m/s versus 0.126 m/s on V231, then fell at 0.022 and
  0.112 m. Off-axis never reached the scaling region and
  reproduced the fall at 0.820 m. Both blocked controls
  passed and no run touched a wall. Removed the
  experimental height override.

- Navigation V238 and V239 enabled swing landing assistance
  on V231 and V229. In the V214 survivor, the evaluator
  found both feet down on all 62 standing ticks inside
  arrival. In V231 only four of 43 such ticks had both
  contacts. The new straight trials applied 24 landing
  corrections each but still had both contacts on only four
  of 42 standing ticks inside arrival. They fell at 18 and
  29 mm. Off-axis reproduced the fall at 0.820 m. Both
  blocked controls passed and no trial touched a wall.

- Navigation V240 and V241 added a bounded horizontal
  correction toward the neutral ankle location during
  V238 and V239's swing lowering. Straight reproduced
  entry speeds of 0.126 and 0.124 m/s and fell at 18
  and 30 mm. Both feet contacted the floor on only four
  of 42 standing ticks inside arrival, as before.
  Off-axis reproduced the fall at 0.820 m, and both
  blocked controls passed without wall contact.
  Removed the experimental recentering.

- Navigation V242 and V243 lowered V238's landing-assistance
  activation height from 25 mm to 10 and 15 mm. At 10 mm
  straight fell before arrival at 0.414 m. At 15 mm
  straight applied 26 corrections versus 24 and fell at
  17 mm. Both feet still contacted the floor on only four
  of 42 standing ticks inside arrival. Off-axis reproduced
  the fall at 0.820 m. Both blocked controls passed and
  no trial touched a wall. Restored the 25 mm threshold.

- Navigation V244 and V245 raised the swing recovery
  lowering cap from 35 mm to 50 and 70 mm per update
  on V238. Straight applied 24 landing corrections in
  both runs. Both feet still contacted the floor on
  only four of 42 standing ticks inside arrival, and
  both runs fell at about 17 mm. Off-axis reproduced
  the fall at 0.820 m. Both blocked controls passed and
  no trial touched a wall. Restored the 35 mm cap.

- Navigation V246 and V247 changed the standing controller's
  center-of-mass position gain from 3.0 to 1.5 and 5.0.
  Straight fell outside arrival at 0.426 m with 1.5.
  At 5.0 it stayed upright through five seconds, entered
  at 0.561 m/s and reached 0.266 m before drifting out.
  Neither achieved any settled time. Off-axis reproduced
  the fall at 0.820 m. Both blocked controls passed and
  no trial touched a wall. The default remains 3.0 and
  the override reproduces the comparison.

- Navigation V248 and V249 changed V247's final forward
  scale from 0.45 to 0.30 and 0.60. At 0.30 straight
  fell at 0.264 m. At 0.60 it stayed upright, reached
  0.209 m, and met all independent settling criteria for
  0.220 s continuously, versus zero on V247 and 0.500 s
  required. The marker was unobserved during that interval.
  The robot drifted out and finished 0.425 m from goal.
  Off-axis reproduced the fall at 0.820 m in both runs.
  Both blocked controls passed and no trial touched a wall.

- Navigation V250 and V251 increased V249's standing
  damping from 3.4 to 3.8 and 4.2. V249's 0.220 s
  settled period ended at tick 211 when evaluator speed
  rose to 0.109 m/s despite both feet remaining down
  and the robot still being inside arrival. At 3.8 the
  straight run fell after reaching 74 mm and never settled.
  At 4.2 it stayed upright but reached only 0.430 m.
  Both off-axis runs reproduced the fall at 0.820 m.
  Both blocked controls passed without wall contact.
  Kept 3.4 for the settled-duration comparison.

- Navigation V252 and V253 widened V249's swing landing
  stance from 210 mm to 220 and 230 mm. Straight fell
  before arrival at 0.640 and 0.356 m, versus 0.209 m
  and 0.220 s of settled time on V249. Off-axis fell
  at 0.809 m at 220 mm and lost its floor estimate at
  a minimum range of 0.871 m at 230 mm. Both blocked
  controls passed and no trial touched a wall.
  Kept the 210 mm stance for this comparison.

- Navigation V254 and V255 varied V249's previous-sample
  weight in the RGB-D range-rate filter from 0.45 to 0.25
  and 0.65 at the 160 ms route interval. Straight fell
  before arrival at 0.520 and 0.648 m. Off-axis fell at
  0.828 and 0.797 m. Both blocked controls passed and no
  trial touched a wall. Restored the 0.45 weight.

- Navigation V256 disabled camera-derived yaw-rate
  feedback on V249. V257 retained yaw-rate feedback
  and instead disabled stance-guided pelvis steering.
  Straight fell before arrival at 0.668 and 0.387 m,
  versus 0.209 m and 0.220 s of settling on V249.
  Off-axis fell at 0.827 and 0.786 m, versus 0.820 m.
  Both blocked controls passed with no wall contacts.
  Kept both feedback paths for the shared comparison.

- Fixed-base V391 and V392 changed V384's commanded cube
  bottom gap from 12 mm to 7 and 16 mm during descent.
  Both reproduced the baseline holds (8.290 and 5.760 s),
  grip loss, and observed placement traces in both layouts.
  The minimum mesh-qualified observed gaps were 28.7 mm
  nominal and 34.6 mm shifted. The near-surface command
  remains bounded to 1 mm per update in these settings.
  Neither issued release. Removed the target-gap override.

- Fixed-base V393 and V394 varied V384's near-surface
  downward step cap from 1 mm to 0.6 and 1.4 mm. Nominal
  reproduced its 8.290 s grip loss with a minimum mesh-qualified
  observed gap of 28.7 mm. Shifted reproduced V384 at 0.6 mm.
  At 1.4 mm it held 5.765 s versus 5.760 s and reached
  33.5 mm versus 34.6 mm. Neither generated a release
  confirmation. Kept the 1 mm comparison.

- Fixed-base V395 and V396 changed V384's grasp pitch
  from zero to −0.035 and +0.035 rad. At negative pitch
  neither layout settled in reach. At positive pitch,
  nominal lost the object detection and shifted lost
  the observed support estimate during reach. Neither
  entered closure. Kept the zero-pitch grasp.

- Fixed-base V397 and V398 ramped wrist pitch by −0.035
  and +0.035 rad during the first 750 ms of placement.
  The first launch hit an indentation error in the
  experimental edit and was rerun after correction.
  All four trials reached placement and lost grip.
  Negative pitch reached mesh-qualified RGB-D gaps of
  41.0 and 33.7 mm. Positive pitch reached 39.6 and
  38.2 mm. No run met release confirmation. Removed
  the experimental pitch override.

- Fixed-base V399 and V400 changed V384's thumb closure
  delay from 250 ms to 200 and 275 ms. At 200 ms both
  holds shortened slightly and reached mesh-qualified
  observed gaps of 38.8 and 35.3 mm. At 275 ms nominal
  held 8.870 s and shifted 7.020 s, versus 8.290 and
  5.760 s. Minimum observed gaps increased to 41.4 and
  38.8 mm. Both variants lost grip in both layouts
  without release confirmation. The 275 ms delay is a
  comparison for longer transfer holds.

- Fixed-base V401 and V402 varied V400's descent gain
  from 2 to 1.5 and 2.5 with its 275 ms thumb delay.
  Both preserved roughly 7.02 s of shifted hold and
  a minimum mesh-qualified RGB-D gap of about 39 mm.
  Nominal improved from 41.4 mm to 30.0 and 34.7 mm.
  Both lost grip in both layouts with no confirmation
  frames. The longer shifted hold did not translate
  into a closer aligned approach from this gain change.

- Fixed-base V403 initialized the held cube fit from the
  visible face and encoder-derived finger separation on V401.
  It used the face on 16 nominal and 158 shifted observations.
  Both runs lost grip at minimum mesh-qualified gaps of 38.0
  and 39.1 mm. V404 also initialized visual registration from
  the current pinch midpoint when it agreed with detection.
  Nominal held 9.620 s versus 8.255 s and obtained one
  mesh-qualified confirmation at 24.7 mm. Shifted reproduced
  the roughly seven-second grip loss and 39 mm gap.
  None issued release.

- Fixed-base V405 and V406 used the pinch midpoint to
  initialize registration without the face initializer,
  at descent gains 1.5 and 2.0. Both nominal runs held
  9.130 s and reached a minimum mesh-qualified gap of
  25.5 mm, just outside the release window. V404 with
  both initializers held 9.620 s and recorded one
  confirmation. Both shifted runs lost grip at 7.040 s
  with minimum observed gaps of 38.9 and 38.3 mm.
  Neither issued release.

- Fixed-base V407 and V408 enabled the held-cube fit with tilted
  registration retained for the release footprint check. V408 also
  enabled the visible-face initializer. The fit updated on 195 and
  271 nominal observations respectively, and on 203 shifted
  observations in each run. Nominal hold times were 9.210 and 9.015 s.
  At the closest mesh-qualified frame, RGB-D estimated gaps of 26.4
  and 27.0 mm while the evaluator measured 36.1 and 36.7 mm. Both
  shifted runs held 7.155 s, with observed gaps of 34.2 and 34.3 mm
  and evaluator gaps of 34.9 and 34.6 mm at those frames. The first
  failure in all four runs was encoder-detected grip loss during
  placement. None recorded a release confirmation or issued release.

- V409 targets the marker height estimate. At the closest V407 and
  V408 nominal frames, the marker estimate was 8.8 and 8.7 mm high,
  while the cube center was 1.2 and 0.5 mm high. The remainder of
  the gap error was 2.1 and 1.4 mm. V409 changed the dominant-plane estimate to
  evaluates height at the current RGB-D outline center when the visible
  points span both plane axes and the fit agrees with the robust depth
  cluster. In a synthetic tilted RGB-D view with asymmetric occlusion,
  this reduced the center-height error from 0.96 mm to below 0.001 mm.
  In physical runs, nominal held 8.645 s and shifted held 7.135 s.
  At the closest mesh-qualified frames the observed gaps were 28.1
  and 33.5 mm and the evaluator gaps were 38.2 and 35.8 mm.
  Both first failed on encoder-detected grip loss with zero release
  confirmations. Nominal marker height error increased to 9.8 mm
  and hold shortened by 0.370 s compared with V408. The fit change
  was reverted. Subsequent evaluation traces also report residuals
  in the robot base frame and reference the top of the marker geom.
  The top is 1 mm above the marker body origin on these fixtures.

- A static EGL capture measured the same marker surface height with
  visual opacity 0.65 and 1.0 in both layouts. An evaluator-only
  tilt check then pitched the base by ±1° in the nominal fixture.
  Comparing the RGB-D projection with a world-axis reference gave
  errors of −11.4 and +9.6 mm. Using the robot base frame reduced
  both residuals to about −1 mm. V410 scores that same-frame residual
  during the physical transfer. V411 enables the existing single-frame
  floor estimate for fixed-base placement and uses it to level the
  marker fit and release geometry. Both layouts use the same flags.

- V410 reproduced first failure on grip loss. In the nominal layout,
  the closest mesh-qualified frame estimated 27.0 mm of clearance
  against 36.7 mm measured. The marker surface residual in the base
  frame was −1.3 mm and the cube center was 7.9 mm low after 35.1 mm
  of measured cube motion within the grasp. In the shifted layout,
  the corresponding gaps were 34.3 and 34.6 mm, with the marker 1.4 mm
  low and the cube center 0.2 mm high. The last bilateral contact was
  95 ms before first table contact. Neither layout confirmed release.
  The guarded descent now cancels a pending downward wrist command
  along the same up axis used for its new correction when floor leveling
  is active.

- V411 completed 335 nominal and 219 shifted floor observations.
  Nominal held 9.110 s and reached 26.9 mm of observed clearance
  against 33.8 mm measured. The fitted footprint was 2.9 mm outside
  containment at that frame. Shifted held 6.605 s and reached 10.0 mm
  by both measurements, but the marker fit could not establish a
  footprint at that frame. In both runs the cube lost bilateral
  contact 80–105 ms before touching the table. Both first failed on
  encoder-detected grip loss with zero confirmations or releases.
  V412 repeats the comparison with the floor-aligned wrist guard.
  Shifted again first lost grip, holding 6.585 s. Its closest
  mesh-qualified frame had gaps of 20.4 mm observed and 20.8 mm
  measured, without a release-ready footprint or release command.
  Nominal held 9.170 s and first lost grip, with 26.2 mm observed
  versus 36.9 mm measured at the closest qualified frame. Neither
  layout obtained any release confirmations.

- Navigation V258 used a 0.65 final approach scale and omitted V249's
  pre-arrival stop and swing-finish options. It is therefore a combined
  change. Straight and off-axis fell at minimum ranges of 0.548 and
  0.820 m. The blocked control passed and all three had zero wall
  contacts. V259 restores both options to isolate the scale change.
  Straight then entered arrival and reached 0.218 m before falling
  without any settled time. Off-axis reproduced the fall at 0.820 m.
  The blocked control passed and all had zero wall contacts. V260
  keeps V249's 0.60 final scale and changes its nominal walking speed
  from 0.27 to 0.26 m/s across the three layouts.
  V260 fell in straight and off-axis at 0.697 and 0.844 m with
  zero settled time. The off-axis run first rejected clearance on
  tick 80 after losing ground-tile coverage. Straight fell with no
  prior clearance rejection. The blocked control passed and all
  three had zero wall contacts. V261 returns to 0.27 m/s and enables
  the predictive lateral landing correction. That correction now
  includes lateral base velocity inferred from current support-sole
  kinematics, encoder rates, and camera-derived attitude and angular
  rate, with the existing 15 mm correction cap.

- V261 reached the lateral correction cap in both walking layouts.
  Straight fell at 0.566 m and off-axis at 0.871 m, with zero settled
  time. The blocked control passed and all three had zero wall contacts.

- The protocol previously dispatched archived whole-body mobile
  packages to a host callback with scene inputs and asked the host to
  check a scene-keyed corridor precondition. The adapter now reports
  `onboard_wholebody_mobile_unavailable` before observation,
  precondition checks, or host execution. The packages still load for
  inspection. Regression coverage exercises all three archived packages.

- Protocol v2 navigation accepted world-coordinate goals and could
  dispatch its archived route-planning and waypoint callbacks through
  a custom host. The protocol now reports `onboard_navigation_unavailable`
  before querying host preconditions. Composite packages propagate that
  result and stop before subsequent actions. This archive path is
  independent of the RGB-D physical navigation harness. The protocol
  and rendered-camera regression suites passed all 14 tests.
  Physical navigation V262 tests a 520 ms swing period on the shared
  V249 configuration across straight, off-axis, and blocked layouts.
  Off-axis entered arrival at a minimum range of 0.285 m, versus
  0.820 m at 480 ms, then fell without settling. Straight fell at
  0.745 m. The blocked control passed and all had zero wall contacts.

- The onboard navigation decision now detects the goal directly from
  its current RGB-D frame. It previously accepted a caller-provided
  pose based on source, frame, and timestamp labels. The physical
  harness and rendered-camera tests now exercise the sensor-only
  entry point. V263 tests a shared 500 ms swing period through it.
  Straight and off-axis fell at 0.621 and 0.806 m without settling.
  The blocked control passed and no trial touched a wall.

- V264 uses the fitted RGB-D floor for both leveling and height
  classification in the clearance check. Previously the planner
  inferred a second floor height from a histogram of leveled points.
  Swept-footprint coverage and obstacle checks still run on current
  depth returns. All 10 navigation regression tests passed. The
  physical comparison uses V262's 520 ms swing period in all layouts.
  V264 reproduced the straight and off-axis falls at 0.745 and
  0.285 m, zero settling, and the passing blocked control. All three
  had zero wall contacts.

- Fixed-base V413 applies the RGB-D-derived vertical axis to the
  transfer height floor, retreat height, and wrist smoothing. In V412,
  the guard used the floor-aligned axis while smoothing could still
  constrain motion along the robot's z axis. Both layouts run the same
  V412 flags for this comparison.
  V413 held 8.940 s nominal and 6.510 s shifted, then lost grip.
  The observed and measured gaps at the closest qualified frames were
  26.8 versus 35.5 mm nominal and 30.5 versus 31.4 mm shifted.
  Neither layout confirmed or issued release.

- V414 distinguishes a center estimate from a raw visible-surface
  estimate when initializing held-cube registration. The prior code
  shifted every seed 35 mm into the scene, even when the current
  RGB-D top or face fit or encoder-derived pinch estimate already
  supplied a center. V414 applies that shift only to a raw surface
  detection. The two fixed-base trials share all V413 flags.
  A synthetic front-face depth check recovered the center to within
  1 mm from both seed types. The hidden-object control passed before
  pregrasp motion. The shifted-object trial failed to settle in reach
  and never lifted the cube.
  V414 nominal held 9.360 s and shifted held 6.400 s. At the closest
  qualified frames the observed versus measured gaps were 26.1 versus
  37.3 mm and 29.4 versus 30.4 mm. Both first lost grip with zero
  release confirmations or commands.

- V415 supplies robot-only calibration to the tabletop camera pose
  and floor-estimation helpers, with fingertip geometry resolved in that
  calibration model. The composed MuJoCo model still drives physics
  and the head sensor. V415 repeats the nominal and shifted-marker
  comparisons using the V414 flags.
  Both V415 trials reproduced V414's holds of 9.360 and 6.400 s
  and first failed on grip loss with zero releases.

- V416 also runs encoder forward kinematics, wrist IK, gravity
  compensation, and stance support on the robot-only calibration.
  Actuator encoders are mapped by joint name and simulated contact
  scoring keeps its own body and geometry IDs. The hidden-object
  control passed before motion. Both visible runs reproduced the prior
  lift and hold results and lost grip without releasing.

- V414's independent contact trace showed bilateral contact ending
  80 ms before first table contact in both layouts. The monitored
  thumb command saturated on 172 of 173 nominal samples and 106 of
  107 shifted samples. V417 fixed-base adds held-center translation
  compensation during commanded wrist rotation with the same settings
  in both layouts. V417 free-standing repeats the V192 controller in
  both layouts with the robot-only model to verify the standing path.
  Both free-standing runs stayed upright, lifted 111 and 136 mm,
  and held for 10.815 and 9.315 s. Both timed out on alignment with
  zero releases. Nominal produced three footprint-ready frames. Its
  closest mesh-qualified gap was 29.6 mm observed versus 37.3 mm
  measured. Shifted produced no footprint-ready frame. In V417
  fixed-base the shifted hold fell from 6.400 to 4.990 s. Nominal
  held 8.230 s and reached 20.8 mm observed against 29.2 mm measured
  at its closest mesh-qualified frame. Both fixed-base runs first
  lost grip and registered zero release confirmations.

- V418 tests wrist IK at the current RGB-D cube center using the
  Jacobian of that point in the encoder-derived wrist frame. This
  accounts for wrist rotation inside the solve. V417 used a lateral
  adjustment based on the full requested wrist rotation before IK.
  Both fixed-base cases use the same V417 flags. The elbow column
  of the point Jacobian agreed with a finite difference to 1.2e-7.
  Shifted lost grip at 3.970 s without a mesh-qualified descent frame.
  Nominal held 7.085 s and first lost grip. Its closest qualified frame
  showed 16.2 mm observed versus 30.2 mm measured. Neither released.

- Free-standing V419 enables the current RGB-D held-center fit on
  V417, using the corrected registration seed in both layouts. This
  isolates the fit from changes to the standing controller or release
  criteria.
  The fit updated once nominal and 95 times shifted. Both stayed
  upright and reproduced the alignment timeouts at 10.815 and 9.315 s
  with zero release commands. Nominal reproduced the 29.6 mm camera
  gap against 37.3 mm measured. Shifted still had no qualified descent.

- V420 limits cube-center IK to descending frames where the current
  marker fit contains the cube footprint and both fingertips remain
  near the registered cube. This keeps wrist tracking during transfer
  and while reacquiring alignment. Both fixed-base layouts use the
  same settings. Shifted held 5.790 s and first lost grip, versus
  3.970 s in V418 and 6.400 s in V416. Its closest mesh-qualified
  frame was 28.6 mm observed versus 29.2 mm measured. It issued no
  release. Nominal held 8.420 s, reached 14.9 mm observed versus
  15.8 mm measured, and obtained two consecutive confirmations out
  of seven required. The following frame's footprint margin fell from
  6.0 mm to approximately zero and the observed gap increased 7.8 mm,
  while the evaluator gap decreased only 0.5 mm. Nominal then lost
  grip without release. V421 uses V416 and holds the measured wrist
  attitude from descent entry while continuing to track position. It
  held 8.710 s nominal and 6.670 s shifted. Closest mesh-qualified
  gaps were 23.5 mm observed versus 30.8 mm measured, and 33.0 mm
  versus 33.9 mm. Both first lost grip without release confirmation.

- In V420 nominal's confirmation reset, the registered cube center's
  lateral and vertical errors each changed by about 8 mm in 25 ms.
  Marker height error stayed below 0.05 mm. V422 changes held-cube
  ray sampling to a grid in the current image, selecting a nearby ray
  per occupied cell before bounding the sample count. The initial grasp
  retains its prior sampling. A synthetic partially occluded face was
  recovered to within 1 mm at three nearby occlusion boundaries. The
  physical comparison uses V420's settings in both layouts.
  V422 held for 7.135 s nominal and 6.315 s shifted. The closest
  qualified gaps were 18.5 mm observed versus 26.7 mm measured, and
  23.3 mm versus 24.1 mm. Nominal logged one confirmation, shifted
  none. Both first failed on grip loss without issuing release.
  V423 preserves a dense, bounded sample if the visible mask occupies
  fewer than 40 cells. A synthetic 240-pixel mask supplied 160 rays per
  fit initialization and recovered the center within 1 mm. Both V423
  layouts use the same controller settings as V422.
  Shifted reproduced V422's 6.315 s hold, 23.3 mm observed versus
  24.1 mm measured gap, and grip loss without release.
  Nominal held 6.540 s with 23.4 mm observed versus 27.6 mm measured.
  Both first lost grip with zero confirmations. Restored the previous
  sampler after the nominal regression. V424 combines V420's
  descent-only cube-center IK with V421's held descent wrist attitude.
  V424 held for 8.705 s nominal and 5.365 s shifted. Its closest
  qualified gaps were 21.0 mm observed versus 25.0 mm measured and
  28.2 mm versus 28.9 mm. Both lost grip before confirming release.

- In V264 off-axis, both feet were scored on the floor from ticks
  159 through 174 while the controller requested a braking pause.
  Evaluator speed nevertheless rose from 0.608 to 1.303 m/s at
  arrival. The straight run fell outside arrival after ground-tile
  coverage was lost. V265 adds the existing camera range-rate term
  to support braking on V264, using the same settings in all three
  layouts.
  V265 reproduced the straight fall at 0.745 m. Off-axis fell at
  0.337 m with no arrival or settled time. The blocked control
  passed, and all three had zero wall contacts.
  V266 tests the existing range-rate adjustment to swing-foot landing
  on V264, with the same settings across the three layouts.
  Straight reproduced the fall at 0.745 m. Off-axis fell at 0.791 m
  and neither settled. The blocked control passed with zero wall
  contacts in all layouts. V267 returns to the V264 controller and
  extends its measured-stance to nominal pose blend from 25 to 45
  controller ticks after stopping.
  V267's off-axis trial entered arrival at 1.304 m/s and fell at
  0.263 m without settling. Straight reproduced the fall at 0.745 m.
  The blocked control passed and all three avoided wall contact.
  V268 tests a 12-tick blend using the same settings in all layouts.
  Off-axis fell at 0.320 m and straight at 0.745 m. Neither settled.
  The blocked control passed and all three avoided wall contact.
  V269 returns to V264 and blends support-relative center-of-mass
  velocity with the estimate from the current near-floor sole and
  joint encoders. The stance damping can use this estimate when the
  camera cannot see the goal. Metrics count the control substeps that
  used the blend.
  V269 applied the blend on 40 straight and 116 off-axis substeps.
  Both fell, at 0.745 and 0.307 m, with no settled time. The blocked
  control passed with zero wall contacts across all runs. V270 tests
  floor-attitude ankle feedback during supported recovery, enabled
  only when both feet are estimated near the floor. It uses the V264
  baseline and one shared controller across the three layouts.
  V270 off-axis applied 32 recovery corrections, entered at
  1.298 m/s and fell at 0.198 m without settling. Straight again
  fell at 0.745 m. At a 480 ms swing period, V271 fell at 0.407 m
  straight and 0.820 m off-axis. Both blocked controls passed and
  all six trials avoided wall contact.
  V272 halves the ankle recovery feedback gain on the 480 ms
  configuration, keeping the same joint-angle cap and using a common
  controller for straight, off-axis, and blocked cases.
  Straight entered at 0.373 m/s and reached 12.9 mm from the goal.
  It stayed above the settling speed limit of 0.10 m/s and fell.
  Off-axis reproduced its fall at 0.820 m. The blocked control
  passed without wall contact, as did the contact check for both
  walking runs. While the straight controller stood with both feet
  on the floor, its evaluated speed rose from 0.43 to 0.95 m/s
  near the goal. V273 adds the existing visual range-rate support
  brake to V272. V274 retains V272's ankle gain and uses a 520 ms
  swing period to test the off-axis improvement across all layouts.
  V273 straight stayed upright but reached only 0.500 m from the
  goal. Off-axis reproduced the fall at 0.820 m. V274 reached
  0.203 m off-axis after entering at 1.293 m/s and fell without
  settling. Straight fell at 0.745 m. Both blocked controls passed
  and all six trials had zero wall contacts.
  V275 tests half-strength visual range-rate braking on V273, between
  the gain that fell after arrival and the gain that stayed upright
  outside arrival. The change applies equally to all layouts.
  Straight stayed upright and reached 0.487 m. Off-axis reproduced
  the fall at 0.820 m. Neither settled inside arrival. The blocked
  control passed, and all three avoided wall contact.
  In V275 straight the planner kept authorizing steps near 0.50 m,
  but closing speed oscillated around zero. V276 replaces the abrupt
  final-approach speed change at 0.50 m with a continuous ramp to the
  final scale at the 0.30 m arrival boundary. The ramp applies to both
  body progression and swing-foot travel.
  V276 straight stayed upright and reached 0.469 m. Its final step
  requests used speed scales of roughly 0.41–0.48 with closing speed
  alternating around zero. Off-axis again fell at 0.820 m. The blocked
  control passed and all trials avoided wall contact. V277 tests a
  bounded minimum stride scale when both feet are estimated near the
  floor, the current target is close and closing slowly, stopping room
  remains, and the current planner authorizes a step. The minimum
  falls to zero at the arrival boundary.
  V277 applied the minimum on 135 straight ticks and reached 0.400 m
  upright. Off-axis reproduced its early fall and never used the
  minimum. The blocked control passed with zero wall contacts in all
  runs. V278 tests a continuous swing period of 480–520 ms based on
  the current bounded turn request, with a common controller across
  layouts and the V276 approach settings.
  V278 used up to 520 ms in both walking layouts. Straight fell at
  0.368 m and off-axis at 0.818 m. Neither settled. The blocked
  control passed. None contacted a wall. V279 returns to V277 and
  holds the short-stride minimum until 0.36 m instead of 0.43 m,
  still tapering to zero at the 0.30 m arrival boundary.
  V279 straight reached 0.399 m upright but never entered arrival.
  It used the minimum on the same 135 ticks as V277 and still
  oscillated around 0.43 m during the final steps. Off-axis fell at
  0.820 m before activating the minimum. The blocked control passed
  and all trials avoided wall contact. V280 uses the 520 ms controller
  and tests a walking ankle feedback gain of 0.12 versus 0.08, before
  the robot transitions to supported recovery.
  It fell at 0.632 m straight and 0.659 m off-axis, with no settled
  time or wall contacts. The blocked control passed. V281 tests the
  opposite gain change, to 0.04 with the same 520 ms settings.
  V281 fell at 0.720 m straight and 0.399 m off-axis, without
  entering arrival or settling. The blocked control passed, and all
  three avoided wall contact. V282 returns the walking ankle gain to
  0.08 and advances the pelvis shift toward the encoder-derived
  stance foot earlier in each swing. The lateral displacement cap
  is unchanged. All three layouts use the same phase profile.
  V282 fell at 0.762 m straight and 0.841 m off-axis. Neither
  settled. The blocked control passed and all avoided wall contact.
  V283 returns to the kinematic support brake. It estimates motion
  at the floor-facing surface of each currently near-floor sole and
  uses the median velocity estimate. V269 instead used the center
  of the single nearest sole sphere. Both rely on calibrated robot
  kinematics, encoders, and RGB-D attitude. V283 uses shared 520 ms
  settings across the layout matrix.
  V283 applied the kinematic brake on 40 straight and 116 off-axis
  substeps. Both fell before arrival at 0.745 and 0.320 m. The
  blocked control passed and all avoided wall contact. V284 returns
  to V279's upright straight comparison and raises the bounded
  minimum stride scale from 0.60 to 0.80. The current clearance and
  braking conditions still gate the change in every layout.
  V284 used this minimum on 130 straight ticks and remained upright,
  but reached only 0.493 m versus 0.399 m on V279. Off-axis reproduced
  the early fall at 0.820 m. The blocked control passed and all
  layouts avoided wall contact.
  V285 returns to a 520 ms swing and tests a 0.35 rad body yaw
  cap on V274. The current RGB-D planner still selects the clearance
  heading, and the cap applies to the body reference in every layout.
  V285 fell at 0.745 m straight and 0.775 m off-axis. V286 repeated
  the V249 controller with the current continuous final-approach ramp.
  Straight entered arrival and fell at 0.211 m without settling.
  Off-axis fell at 0.820 m. Both blocked controls passed with no
  wall contacts across the six runs.
  V287 samples the RGB-D floor every 40 ms instead of 80 ms on
  V270's 520 ms controller, with the route planning interval and gait
  unchanged across the layout matrix.
  Straight and off-axis fell at 0.815 and 0.781 m, respectively.
  The blocked control passed. All three avoided wall contact.
  V288 uses the same 40 ms cadence with a 0.65 floor-attitude update
  gain. New traces record the observed rotation and angular rate to
  compare recovery behavior with the independent trajectory.
  V288 fell at 0.747 m straight and 0.827 m off-axis with no settled
  time. The blocked control passed and there were no wall contacts.
  Off-axis observed about 0.29 rad of pitch before clearance was lost,
  then pitch reached 0.63 rad before the fall. V289 returns to V270's
  settings and tests the existing 0.22 rad attitude gate to enter
  support recovery before tilt grows past that range.
  V289 fell at 0.685 m straight and 0.790 m off-axis. Neither settled.
  The blocked control passed and all three avoided wall contact.
  V290 tests a gentler 0.18 rad turn as the first heading candidate
  when the observed goal requires a larger turn. It checks the same
  swept footprint as every other heading and retains the standard
  candidates if the gentler heading is blocked. The synthetic floor
  test covers both the preference and missing-ground rejection. All
  11 navigation regression tests passed.
  V290 straight reproduced the fall at 0.745 m. Off-axis fell at
  0.927 m, earlier than V270. The blocked control passed and all
  avoided wall contact. V291 returns to V270 and blends 12%
  support compensation into the walking command using soles that
  the current RGB-D floor estimate places near the floor.
  V291 fell at 0.682 m straight and 0.778 m off-axis. Neither
  entered arrival. The blocked control passed without wall contact.
  V292 tests V270's gait with its swing-foot assignment corrected
  when encoder kinematics and observed floor attitude show a foot
  height difference above 25 mm. All layouts use the same rule.
  V292 overrode swing assignment 11 times straight and 38 times
  off-axis. The runs fell at 0.756 and 0.764 m without contact with
  a wall. The blocked control passed. V293 returns to the upright V279 comparison and reduces
  the RGB-D route planning interval from 160 to 120 ms. Controller
  frequency and the floor-estimation cadence stay unchanged.
  V293 straight fell at 0.730 m. Off-axis stopped at 0.827 m after
  losing the floor estimate. Replaying the final current frame at
  sample strides 4, 2 and 1 yielded zero floor candidates in all
  cases. The blocked control passed, and no trial touched a wall.
  V294 reduces walking amplitude continuously when RGB-D attitude
  magnitude increases from 0.10 to 0.28 rad. It keeps the V293
  replanning cadence and still requires current clearance to step.
  V294 fell at 0.520 m straight and 0.831 m off-axis. It avoided the
  V293 off-axis floor-fit failure but did not reach arrival. The
  blocked control passed, and all three avoided wall contact.

- A comparison of 203 complete navigation triplets in the local
  evaluator outputs with a passing blocked case and zero wall contacts
  identified V204 and its equivalent V205 as the closest shared
  configurations across both walking layouts. Their worse minimum
  range was 0.215 m. Both walking layouts still fell without settling.
  V295 replays V204's settings through the current onboard planner.
  V296 adds half-strength recovery ankle feedback with the same
  configuration in straight, off-axis, and blocked cases.
  V295 exactly reproduced V204's distances and entry speeds: 0.187 m
  and 0.788 m/s straight, 0.215 m and 0.644 m/s off-axis. Both fell.
  V296 reached 0.063 m straight at 0.867 m/s on arrival, but fell. It
  fell at 0.519 m off-axis before arrival. V297 lowered the assumed
  stopping deceleration from 0.25 to 0.18 m/s² on V295. Straight
  still fell after entering at 0.960 m/s and off-axis fell outside
  arrival at 0.567 m. All blocked controls passed without wall contact.
  At the first V295 straight braking decision the independently scored
  planar speed was 1.222 m/s, while the filtered camera closing rate
  was 0.535 m/s. V298 estimates stopping distance using the larger of
  the filtered and latest observed closing rates, and still uses the
  filtered rate for resuming gait. All layouts share the settings.
  V298 entered straight at 0.926 m/s and fell at 0.193 m. It fell
  off-axis at 0.703 m before arrival. The first braking decision did
  not move earlier in either layout. The blocked control passed, and
  all avoided wall contact. V299 returns to V295 and extends the
  transition from measured standing recovery pose to nominal from
  25 to 35 controller ticks.
  V299 still fell at 0.204 m straight after entering at 0.832 m/s,
  and at 0.613 m off-axis before arrival. The blocked control passed
  and none touched a wall. V300 keeps V295's 25-tick transition and
  uses cubic easing so the nominal pose blend starts and ends with
  zero commanded blend rate. The change is shared across all layouts.
  V300 reached 0.131 m straight and 0.116 m off-axis, entering at
  0.833 and 0.746 m/s. Straight fell, and off-axis stopped after
  losing the floor estimate. Neither settled. The blocked control
  passed, and no trial touched a wall. Replaying the off-axis failure
  frame at strides 4 and 2 failed, while the full-resolution frame
  yielded 8,271 floor-plane inliers. V301 enables the existing dense
  same-frame recovery for posture only. V302 also raises the support
  brake acceleration cap from 0.8 to 1.4 m/s², since V300 accelerated
  while braking with both feet on the floor. Both retain shared
  settings across the layout matrix.
  V301 recovered the floor once off-axis and reached 0.078 m before
  falling. Straight reproduced the fall at 0.131 m. V302 fell at
  0.131 m straight and 0.553 m off-axis, with no dense recoveries.
  No walking run settled. Both blocked controls passed and all
  avoided wall contact. V303 returns to V301's braking limit and
  adds half-strength ankle attitude feedback during supported
  recovery on the same configuration across layouts.
  V303 straight entered at 0.861 m/s and fell at 0.063 m without
  settling, and off-axis lost the floor estimate at 0.544 m without
  entering arrival. The blocked control passed and all avoided wall
  contact. V304 returns to V301 and adds half-strength visual support
  braking during the standing pause.
  V304 straight entered at 0.789 m/s and fell at 0.227 m. Off-axis
  fell before arrival at 0.540 m. Both blocked trials passed and
  all runs avoided wall contact. V305 returns to V301 and adds
  bounded ankle feedback from RGB-D-derived angular rate alone during
  supported recovery. It leaves the nominal ankle angle target and
  clearance checks in place.
  V305 remained upright off-axis but stopped progressing around
  0.536 m while step commands remained active. Straight reached
  0.128 m after entering at 0.885 m/s, then fell without settling.
  The blocked control passed and all avoided wall contact. V306
  adds the bounded slow-progress stride minimum on V305. V307
  instead halves the recovery angular-rate gain from 0.20 to 0.10.
  V306 used the stride minimum on 74 off-axis ticks and remained
  upright, reaching 0.532 m. Straight reproduced the fall at 0.128 m.
  V307 remained upright off-axis at 0.544 m; straight entered at
  0.848 m/s and fell at 0.104 m. Neither configuration settled.
  Both blocked controls passed and every run avoided wall contact.
  V308 reduces V306's swing period from 480 to 440 ms, testing
  whether a shorter support cycle advances the off-axis run without
  losing balance. All layout settings are shared.
  At 440 ms, V308 stayed upright off-axis and reached 0.337 m
  before drifting back. Straight fell at 0.392 m. Removing rearward
  pelvis range braking in V309 left the straight fall unchanged and
  produced an off-axis fall at 0.368 m. Both blocked controls passed
  and all avoided wall contact. V310 instead returns to V301 and
  adjusts the final already-cleared swing landing toward the
  projected capture point, using the current center of mass and
  onboard velocity estimate. The extra forward reach is bounded by
  the remaining authorized step distance and an 80 mm cap.
  V310 applied the offset on four straight ticks, reaching the 80 mm
  cap. Straight entered at 0.798 m/s versus 0.833 m/s on V301 and
  fell at 0.182 m without settling. Off-axis had no swing completion
  ticks and reproduced the fall at 0.078 m. The blocked control passed
  and no trial touched a wall. V311 also uses capture placement before
  the braking pause when the observed stopping room is below 100 mm,
  the closing rate exceeds 0.25 m/s, and clearance authorizes the step.
  V311 reproduced all V310 results. It activated on four straight
  ticks and no off-axis ticks because stopping room crossed the
  100 mm threshold at the same planning update that requested
  braking. V312 increases the pre-brake window to 420 mm, based on
  the previous off-axis update's approximately 395 mm of stopping
  room. The extra landing distance is still constrained by the
  currently cleared step and the 80 mm cap.
  V312 used the adjustment on 12 straight ticks. Straight entered
  at 0.850 m/s and fell at 0.126 m. Off-axis still applied no offset
  and reproduced the fall at 0.078 m. V313 also permits up to 25 mm of
  lateral landing adjustment from the onboard velocity estimate,
  within the checked lane and without extending the forward limit.
  On V313 off-axis the closest near-floor sole became unavailable
  from tick 56 through the braking decision at tick 64. The last
  earlier sample with usable stance had about 0.55 m of estimated
  stopping room. V314 increases the window to 0.60 m, keeps the
  same clearance and offset caps, and logs whether each tick entered
  the window even if it could not adjust the landing.
  V314 activated the window for 28 straight and 16 off-axis ticks.
  It applied lateral adjustments on 26 and seven ticks. Both fell
  before arrival, at 0.319 and 0.516 m. The blocked control passed
  and no trial touched a wall. V315 ramps forward and lateral
  adjustment from zero at the outer window to the original limit at
  the braking boundary, reducing a sudden landing change when the
  feature first activates.
  V315 brought off-axis arrival speed from 0.746 to 0.410 m/s and
  reached 0.100 m before falling. Straight reached 0.078 m but
  entered at 1.016 m/s and also fell. Neither settled. The blocked
  control passed, with zero wall contacts in all layouts. V316 adds
  supported-recovery angular-rate feedback at gain 0.15. V317 instead
  reduces walking speed from 0.30 to 0.29 m/s. Both compare against
  V315 and use shared settings in the three layouts.
  V316 fell at 0.073 m straight and 0.559 m off-axis. V317 fell at
  0.330 m straight, but entered off-axis at 0.264 m/s and reached
  0.024 m before falling, with no settled time. Both blocked controls
  passed and every run avoided wall contact. V317 off-axis accelerated
  after entering arrival with both feet scored on the floor. V318 uses
  camera range-rate braking only after the current planner detects
  arrival, leaving the prior walking and recovery path unchanged.
  V318 reduced off-axis entry speed to 0.254 m/s, but the robot
  reaccelerated to 0.410 m/s observed closing speed before falling
  0.036 m from the goal. Straight fell 0.330 m away. Neither settled.
  The blocked control passed and all three runs avoided wall contact.
  V319 lowers the observed closing-speed threshold for resuming gait
  from 0.16 to 0.12 m/s. Off-axis entered at 0.917 m/s and fell
  0.155 m from the goal. Straight fell 0.331 m away. Neither settled
  and the blocked control passed. V320 lowers nominal stride from
  90 to 80 mm. V321 adds ankle attitude feedback at gain 0.35.
  The first set of V319–V321 runs also used linear recovery blending.
  The b reruns keep V317's smooth blend to isolate each change.
  V319b reproduced V317. V320b fell at 0.658 m straight and 0.761 m
  off-axis. V321b fell at 0.313 m straight and stayed upright off-axis
  but timed out 0.431 m short. No open trial settled. All blocked
  controls passed and no rerun touched a wall. V322 reduces recovery
  ankle gain from 0.35 to 0.18. Straight fell 0.310 m away and off-axis
  fell 0.593 m away. The blocked control passed with zero wall contact.
  V323 returns to V321b and extends recovery blending from 25 to
  40 ticks to hold the recovery stance longer. Straight lost the
  visible floor estimate 0.365 m from the goal. Off-axis fell
  0.460 m away. The blocked control passed. No run touched a wall.
  V324 returns to V321b and doubles support braking damping from
  1.7 to 3.4. Straight fell at 0.317 m and off-axis fell at
  0.623 m. The blocked control passed again.
  V325 returns to V321b and checks swing-foot selection against the
  current encoder and floor estimate before planning the next step.
  Straight overrode seven swing selections and lost the floor estimate
  0.372 m away. Off-axis overrode 23 and fell 0.659 m away. The blocked
  control passed. No run touched a wall.
  V326 logs the minimum fitted vertical support load per tick as a
  fraction of robot weight. In the V317 control rerun, the first
  straight recovery dipped to 34% on its third tick. The second
  off-axis recovery reached 50% on its fourth tick. These are
  kinematic wrench fits. V326 normalized the recovery load while
  keeping the fitted center of pressure. Straight fell at 0.336 m
  versus 0.330 m. Off-axis entry speed rose from 0.264 to 0.692 m/s
  and minimum distance regressed from 0.024 to 0.114 m before falling.
  Both blocked controls passed without wall contact. Kept the trace
  and removed normalization. V327 tests the instantaneous RGB-D
  range rate alongside the filtered rate on the same control.
  Straight fell at 0.330 m and off-axis at 0.153 m after crossing
  into the arrival region at 0.895 m/s. Neither settled. The blocked
  control passed and no layout touched a wall.
  V328 scaled forward body reference motion to 30% while the final
  swing landed before braking, preserving the cleared foot target.
  Straight fell at 0.330 m and off-axis fell at 0.024 m. The reduction
  reproduced the V317 outcome within 1 mm, so the trial switch was
  removed. V329 tests floor attitude updates at 25 Hz versus 12.5 Hz
  on V317, with the same navigation planning cadence in all layouts.
  Straight fell 0.558 m away and off-axis fell 0.920 m away.
  Neither entered the arrival region. The blocked control passed
  with zero wall contact.
  V330 scaled gait down when the current floor normal indicated body
  tilt. Straight fell at 0.320 m and off-axis at 0.565 m, with zero
  settled time. The blocked control passed. V331 instead blends the
  current kinematic stance-velocity estimate into V317 braking.
  V331 fell 0.328 m away straight and 0.553 m off-axis. The blocked
  control passed and no run touched a wall. V332 returns to V317
  and doubles the visual floor-attitude ankle correction during gait.
  V332 straight entered the arrival region at 1.067 m/s before
  falling at 0.221 m. Off-axis fell at 0.312 m with zero settled time.
  The blocked control passed. No run touched a wall. V333 tests
  adding calibrated support torque during gait while retaining the
  V317 gait tracking command.
  V333 fell at 0.447 m straight and 0.865 m off-axis without entering
  arrival. The blocked control passed without wall contact. V334
  returns to V332 and uses a lower stopping deceleration assumption
  (0.20 versus 0.25 m/s²) to start braking sooner.
  V334 straight still entered at 1.068 m/s and fell at 0.218 m.
  Off-axis fell at 0.386 m without arrival. The blocked control
  passed with zero wall contacts. V335 returns to V332 and measures
  marker range on intervening floor frames using the same head RGB-D
  and encoder calibration. New step clearance still requires full
  planning, and a lost marker invalidates the current step command.
  V335 straight entered at 1.203 m/s and fell at 0.174 m.
  Off-axis fell at 0.692 m without entering arrival. Neither
  settled. The blocked control passed. The trial switch was removed.
  Among the saved paired runs, V315 had the smallest worse-layout
  minimum distance, 0.100 m. V336 uses that shared control and raises
  the gain that centers the mass over observed support from 3 to 4.
  V336 straight fell at 0.074 m after crossing at 1.014 m/s.
  Off-axis fell at 0.309 m with no settled time. The blocked control
  passed with zero wall contacts. V337 tests an intermediate gain
  of 3.4 on the same shared control.
  V337 stayed upright off-axis but timed out 0.403 m away. Straight
  fell at 0.074 m after entering at 1.015 m/s. V338 tests a gait
  ankle gain of 0.12 and recovery ankle feedback at 0.50 on V315.
  Straight entered at 0.849 m/s and fell at 0.069 m. Off-axis fell
  at 0.631 m. Both blocked controls passed with zero wall contacts.
  V339 reduced the final approach scale to 0.85 on V337. Straight
  reproduced V337 and off-axis stayed upright 0.406 m short. The
  blocked control passed and there were zero wall contacts. V340
  restores V337 and checks observed support before starting each swing.
  V340 waited for support for 98 ticks straight and 64 off-axis.
  Straight lost its floor estimate 0.835 m from the goal, and off-axis
  fell 0.665 m away. The blocked control passed with zero wall contacts.
  V341 uses V337 and allows current encoder/floor stance velocity to
  increase the existing bounded pelvis braking offset when it exceeds
  the filtered marker closing rate.
  V341 straight reproduced V337 within 1 mm and fell. Off-axis
  stayed upright and timed out 0.398 m short, 4 mm closer than V337.
  The blocked control again passed. Removed the trial switch. V337
  was still requesting steps off-axis at the end, but observed closing
  speed dropped to 0.03 m/s by tick 242. V342 enables short progress
  steps when both feet are observed near the floor, the goal is visible
  and closing speed is low. The clearance check still applies.
  V342 ran 50 such updates off-axis, stayed upright and reduced
  the remaining distance to 0.345 m. Straight never entered this
  mode and reproduced the V337 fall at 0.074 m. The blocked control
  passed with zero wall contacts. V343 raises the short-step scale
  floor from 0.65 to 0.85 in all layouts.
  V343 kept the off-axis robot upright and reached 0.333 m after 34
  short-step updates, 12 mm closer than V342. Straight reproduced
  V337. The blocked control passed with zero wall contacts. V344 tests
  the full nominal short-step scale after the same observed-support gate.
  V345 instead keeps the V343 scale but shortens the taper to zero
  from the last 60 mm to the last 30 mm outside the arrival radius.
  The planner still limits each step to currently observed clearance
  and the remaining distance beyond the radius.
  V344 reached 0.325 m upright off-axis, 25 mm outside arrival.
  V345 reproduced V343 within 1 mm, so the original taper was
  restored. Straight reproduced V337 in both comparisons and the
  blocked controls passed with zero wall contacts.
  V346 keeps V344's short-step rule and reduces calibrated gait
  stance width from 210 to 200 mm in all layouts.
  V346 straight fell 0.659 m away and off-axis fell at 0.232 m after
  entering at 1.132 m/s. Neither used short progress steps. The
  blocked control passed with zero wall contacts. In V344 off-axis,
  both soles were estimated within 3 mm of the floor on ticks 218
  through 234, but closing speed of 0.114–0.156 m/s suppressed the
  short-step rule. V347 tests a 0.14 m/s speed gate instead of 0.10
  on V344, still requiring positive stopping room and nearby soles.
  V347 off-axis entered at 0.172 m/s, stayed upright and finished
  0.212 m from goal. It had zero settled time. The planner reported
  arrival at tick 232 while the range-rate brake pause was inactive.
  Independent speed then rose from 0.189 m/s at tick 234 to 0.403 m/s
  at tick 246 with both feet scored down. Straight reproduced V337
  and the blocked control passed. V348 lets existing visual
  arrival-only braking apply to that transition even when the prior
  approach did not trigger the brake pause.
  V349 varies only the short-step speed limit to 0.16 m/s on V347
  to test earlier entry with the same support and clearance checks.
  V348 and V349 both entered off-axis at 0.172 m/s and stayed upright,
  with no settled time. Their final speeds were 0.482 and 0.487 m/s.
  Straight fell and both blocked controls passed. Restored the previous
  arrival-only brake behavior and kept 0.14 m/s as the V347 comparison.
  V347 off-axis pitch rose from 0.182 to 0.434 rad during standing
  recovery. V350 adds optical floor-attitude ankle feedback at
  gain 0.35 during supported recovery on V347.
  V350 straight entered at 0.901 m/s and fell at 0.058 m. Off-axis
  entered at 0.570 m/s and fell at 0.127 m. Neither settled. The blocked
  control passed with zero wall contacts. V351 instead tests deriving
  the horizontal recovery wrench from the pressure center the solver
  fitted on currently observed soles, under the same acceleration cap.
  V351 straight entered at 0.906 m/s and fell at 0.092 m. Off-axis
  entered at 0.222 m/s, stayed upright and ended 0.259 m away with
  zero settled time. Its speed and pitch at tick 246 were 0.283 m/s
  and 0.220 rad, versus 0.403 m/s and 0.351 rad on V347.
  The blocked control passed with zero wall contacts. V352 enables
  the fitted wrench only once the planner detects arrival to
  preserve the V347 approach.
  V352 preserved off-axis entry at 0.172 m/s and reduced final pitch
  from 0.434 to 0.305 rad, but final speed rose from 0.487 to 0.504 m/s.
  Straight fell. The blocked control passed with no wall contacts.
  Removed the fitted-wrench switch. V353 applies ankle feedback
  at gain 0.35 only after arrival and with both soles near the floor,
  leaving V347's earlier recoveries alone.
  V353 held off-axis entry at 0.172 m/s. It finished at 0.214 m
  from the marker with zero settled time and 0.484 m/s final speed,
  effectively reproducing V347. Straight fell and the blocked
  control passed. V354 instead tests a 0.16 rad knee flexion at
  supported arrival with opposite half-angle offsets at hip and
  ankle to lower the pelvis.
  V354 reproduced the off-axis entry speed and stood through the
  episode, but final speed rose to 0.509 m/s. Straight fell and the
  blocked control passed with zero wall contacts. The V353 and V354
  trial options were removed. V355 returns to V347 and enables the
  bounded lateral foot adjustment based on observed tilt and its rate.
  V355 straight entered at 1.318 m/s and fell at 0.287 m. Off-axis
  fell at 0.658 m before arrival. The blocked control passed and no
  run touched a wall. V356 instead reduces V347's continuous gait
  ankle gain from 0.08 to 0.06.
  V356 straight entered at 0.850 m/s and fell at 0.059 m. Off-axis
  entered at 0.892 m/s and fell at 0.218 m. Neither settled. The
  blocked control passed with zero wall contacts. V357 returns to
  V347 and tests leveling each ankle relative to the visible floor
  after arrival using calibrated foot orientation and encoder readings.
  V357 off-axis stayed upright and entered at 0.172 m/s, but final
  speed was 0.477 m/s versus 0.487 m/s on V347 with zero settled time.
  At tick 234 the two feet had estimated pitch 0.065 and 0.302 rad.
  Straight fell and the blocked control passed. Kept the foot pitch
  trace and removed the leveling switch. V358 tests a calibrated
  leg IK reference for a small backward pelvis shift when both
  soles are near the observed floor at arrival.
  V358 kept off-axis entry at 0.172 m/s and reduced final speed
  from 0.487 to 0.415 m/s. Off-axis stayed upright but never
  settled. Straight fell and the blocked control passed. V359
  increases the backward-shift gain from 0.10 to 0.16 m/rad
  with the same 35 mm cap.
  V359 reproduced the straight fall and retained the 0.172 m/s
  off-axis entry, but final speed increased from 0.415 to 0.421 m/s.
  Neither settled and the blocked control passed.
  V360 uses the same gain and also applies the shift during a
  supported braking pause within 0.55 m of the currently visible
  marker, so the correction can enter before the stop decision.
  V360 fell 0.339 m away straight and 0.264 m away off-axis. Off-axis
  entered at 0.493 m/s. The blocked control passed with zero wall
  contacts. V361 restores the arrival-only gate and computes the
  shift from observed pitch and positive closing speed with a 45 mm cap.
  V361 again entered off-axis at 0.172 m/s and finished upright,
  with final speed of 0.422 m/s and zero settled time. Straight fell
  at 0.131 m and the blocked control passed. V362 returns to V358's
  pitch-only correction and applies it to the standing recovery
  target instead of replacing that target with an encoder-relative step.
  V362 reproduced 0.172 m/s off-axis entry but ended at 0.481 m/s,
  with zero settled time. Straight fell and the blocked control
  passed. Restored V358's encoder-relative reference. V363 lowers
  the minimum gait contribution during range braking to 0.10
  (from 0.15) so the same observed support correction has more
  influence near the stopping boundary.
  V363 straight entered at 1.027 m/s and fell at 0.148 m.
  Off-axis entered at 0.191 m/s, stood through the episode and
  reached 0.201 m, with zero settled time. The blocked control
  passed and no trial touched a wall.
  In V358 straight, estimated pitch rose from 0.08 to 0.23 rad
  between ticks 49 and 59, as the marker closing rate rose from
  0.31 to 0.53 m/s and the brake pause began. V364 keeps V358's
  recovery and lowers the gait reference speed from 0.30 to
  0.28 m/s in all three layouts to test the earlier acceleration.
  V364 straight fell 0.355 m from the goal and off-axis fell
  0.785 m away. The blocked control passed and no run touched a
  wall. V365 reruns V358 after enforcing calibrated head mounts.
  V365 reproduced the same independent distances and arrival speeds
  in both open layouts. The blocked control passed with zero wall
  contacts.
  V366 lengthens the swing period from 480 to 520 ms on V365,
  retaining the same camera clearance and arrival checks.
  V366 stayed upright straight but stopped 0.458 m short. Off-axis
  entered at 1.308 m/s and fell at 0.239 m. The blocked control
  passed without wall contact. V367 reduces the 520 ms swing period
  by up to 40 ms as the current requested turn increases, using
  the same rule in every layout.
  V367 straight fell at 0.525 m and off-axis fell at 0.253 m with
  a 1.066 m/s entry. The blocked control passed. Removed the
  negative turn adjustment. V368 instead tests a fixed 500 ms
  period with all other V365 parameters shared across layouts.
  V368 fell at 0.625 m straight and 0.562 m off-axis, before
  arrival. V369 returned to V365 and allowed gait only below
  0.17 rad of observed floor-relative tilt. It fell near 0.535 m
  in both open layouts. Both blocked controls passed with zero
  wall contacts. V370 repeats the full camera planning and
  clearance check every six ticks instead of eight on V365.
  V370 fell at 0.313 m straight and 0.735 m off-axis. The blocked
  control passed and no run touched a wall. V371 restores the
  eight-tick planner interval and tests twice the floor update
  rate with an attitude filter gain of 0.60.
  V371 straight fell at 0.360 m. Off-axis entered at 1.132 m/s
  and fell at 0.245 m. The blocked control passed with zero wall
  contacts.
  V372 returns to V365 and extends the gait startup and recovery
  restart ramp from 400 to 560 ms in every layout.
  Both open layouts fell before arrival, at 0.647 m straight and
  0.672 m off-axis. The blocked control passed with zero wall contacts.
  V373 returns to V365 and shifts the walking pelvis reference
  backward in proportion to the current floor-relative pitch above
  0.08 rad, with a 40 mm cap and the same observed landing clearance.
  V373 straight entered at 0.973 m/s and fell at 0.141 m.
  Off-axis entered at 0.715 m/s and fell at 0.221 m, losing
  V365's upright arrival. The blocked control passed. V374
  tapers the sagittal correction as the current requested turn
  grows, reaching zero at 0.18 rad.
  V374 straight fell at 0.141 m after entering at 0.974 m/s.
  Off-axis fell at 0.203 m after entering at 0.667 m/s.
  No run touched a wall and the blocked control passed. Removed
  the experimental walking pelvis correction. V375 instead
  tries a preferred 0.20 rad turn limit on V365, still requiring
  the current depth clearance for the preferred heading.
  V375 reproduced the straight fall and fell off-axis at 0.846 m.
  The blocked control passed. V376 returns to V365 and lengthens
  the stride from 90 to 100 mm. Straight entered at 1.113 m/s
  and fell at 0.254 m, while off-axis fell at 0.735 m. No layout
  touched a wall, and the blocked control passed. V377 restores
  the 90 mm stride and shortens the standing recovery blend
  from 25 to 16 ticks (500 to 320 ms).
  V377 straight entered at 0.923 m/s and fell at 0.165 m.
  Off-axis entered at 0.900 m/s and fell at 0.054 m. Neither settled.
  The blocked control passed with zero wall contacts. V378 returns
  to V365 and applies the existing encoder/floor kinematic braking
  estimate only after observed arrival, preserving the approach.
  V378 reproduced the two entry speeds. Off-axis final speed
  decreased from 0.415 to 0.400 m/s, but forward pitch increased
  from 0.496 to 0.526 rad and settled time remained zero.
  Straight fell and the blocked control passed. Removed the
  trial switch. V379 tests transferring weight toward the
  currently measured stance foot earlier in swing.
  V379 entered straight at 0.585 m/s and fell at 0.214 m.
  Off-axis entered at 1.292 m/s and fell at 0.280 m. The blocked
  control passed. V380 tapers the early weight transfer out
  as the observed turn request approaches 0.18 rad.
  V380 reduced straight entry speed to 0.504 m/s, but straight
  fell at 0.205 m and off-axis fell at 0.278 m after entering at
  1.136 m/s. The blocked control passed and no run touched a wall.
  V381 tapers the early weight transfer out at a smaller observed
  turn request of 0.06 rad.
  V381 entered straight at 1.451 m/s and fell at 0.295 m.
  Off-axis lost the floor estimate at 0.539 m. The blocked
  control passed with zero wall contacts. Removed the
  turn-dependent phase option. V382 instead raises the
  standing brake damping from 1.7 to 2.1 on V365.
  V382 straight entered at 1.011 m/s and fell at 0.134 m.
  Off-axis entered at 0.602 m/s and fell at 0.074 m.
  The blocked control passed with zero wall contacts.
  V383 returns to V365 and reduces the requested standing brake
  acceleration limit from 0.80 to 0.65 m/s², with the same
  camera-based clearance and endpoint criteria.
  V383 straight entered at 1.024 m/s and fell at 0.147 m.
  Off-axis entered at 0.690 m/s and fell at 0.239 m.
  The blocked control passed with zero wall contacts. V384 returns
  to V365 with a modest early weight transfer, using phase exponent
  0.90 rather than the more aggressive 0.70 from V379.
  V384 fell at 0.451 m straight and 0.624 m off-axis without
  entering arrival. Its blocked control passed without wall contact.
  V385 instead starts from V365 and uses the calibrated waist joint
  to counter forward torso pitch after arrival while both soles are
  near the observed floor. The correction is bounded by the joint range.
  V385 reproduced the 0.172 m/s off-axis entry and stayed upright,
  reaching 0.168 m with zero settled time and 0.453 m/s final speed.
  Straight fell. The blocked control passed and no run hit a wall.
  Removed the waist correction. V386 instead adds small opposing
  fore-aft wrist references from the live swing phase to V365.
  V386 fell at 0.627 m straight and 0.436 m off-axis before
  arrival. The blocked control passed with zero wall contacts.
  Removed the trial wrist references.
  V387 returns to V365 and shortens the gait start and restart ramp
  from 400 to 320 ms across layouts.
  V387 fell at 0.370 m straight and 0.716 m off-axis, before
  arrival. The blocked control passed with zero wall contacts.
  V388 tests V365 without the marker-bearing derivative as a
  yaw-rate proxy, since lateral translation can change marker
  bearing even when the pelvis is not rotating. The current
  marker bearing still guides clearance-checked steering.
  V388 straight entered at 0.883 m/s and fell at 0.177 m.
  Off-axis fell before arrival at 0.748 m. The blocked control
  passed with zero wall contacts. V389 restores the V365 yaw
  proxy and allows up to 20 ms of extra swing time during a
  currently observed turn.
  V389 straight fell at 0.325 m and off-axis entered at 0.504 m/s
  before falling at 0.146 m. The blocked control passed. V390
  returns to V365 and scales planned swing clearance down with the
  current slowdown. Straight fell, while off-axis entered upright
  at 0.186 m/s. Its final speed was 0.236 m/s versus 0.415 m/s on
  V358, but it entered ten ticks later and did not settle.
  V391 raises V390's short-step speed gate from 0.14 to 0.17 m/s,
  retaining observed support and positive stopping room.
  V391 entered off-axis six ticks earlier at 0.153 m/s and
  stayed upright. It finished at 0.264 m from the marker, with
  final speed of 0.297 m/s and zero settled time. Straight
  reproduced V390 and the blocked control passed. V392 returns
  to V390 and shortens the ramp only when gait resumes after
  recovery, from 20 to 12 ticks. Initial gait startup is unchanged.
  V392 reproduced the straight fall and entered off-axis at
  1.018 m/s before falling at 0.165 m. The blocked control passed
  without wall contact. Removed the restart ramp override. V393
  returns to V390 and tests a 0.19 m/s short-step speed gate.
  V393 reproduced V391's 0.153 m/s upright off-axis entry and
  zero settled time, and straight still fell. V394 returns
  to V391 and raises the standing acceleration cap from 0.80
  to 0.95 m/s² to test whether recovery can arrest forward drift.
  V394 fell at 0.132 m straight and 0.247 m off-axis, after
  entering at 1.014 and 0.537 m/s respectively. The blocked case
  passed with zero wall contacts. V395 restores V391 braking and
  extends the short-step range gate from 0.55 to 0.62 m, while
  retaining both observed soles, positive stopping room and the
  current clearance check.
  V395 exactly reproduced V391's arrival distances and speeds.
  Removed the short-step range override. V396 increases support
  damping from 1.7 to 2.5 only after observed arrival with both
  soles near the floor, keeping V391's approach and earlier
  recovery behavior.
  V396 reproduced the upright 0.153 m/s off-axis entry but
  slightly increased final speed from 0.297 to 0.311 m/s, with
  zero settled time. Straight fell and the blocked control
  passed. Removed the extra damping override. V397 instead
  lowers the assumed braking deceleration from 0.25 to 0.23 m/s²
  on V391 to reserve more stopping room.
  V397 straight entered at 1.052 m/s and fell at 0.168 m.
  Off-axis entered at 0.606 m/s and fell at 0.186 m.
  The blocked control passed with zero wall contacts. V398
  returns to V391 and holds the encoder pose captured when
  supported arrival first passes, with the same pelvis correction.
  It discards that joint command when arrival support is lost.
  V398 kept off-axis upright and entered at 0.153 m/s, but final
  speed rose to 0.332 m/s compared with 0.297 m/s on V391. Straight
  fell and the blocked control passed. Removed the arrival joint
  hold trial. V399 tests a 0.26 m controller approach radius
  instead of 0.30 m, leaving the evaluator radius of 0.30 m
  and all speed, contact and duration criteria fixed. Each step
  still needs clearance in the current RGB-D frame.
  V399 straight entered at 0.873 m/s and fell at 0.100 m.
  Off-axis entered at 0.424 m/s and fell at 0.130 m. The blocked
  control passed, and a regression verifies that the closer
  approach declines a step if current depth shows a wall.
  V400 tests the intermediate controller radius of 0.28 m.
  V400 straight entered at 0.980 m/s and fell at 0.195 m.
  Off-axis entered at 0.949 m/s and lost the floor estimate at
  0.298 m. The blocked control passed. V401 restores the
  0.30 m controller radius and allows the encoder/floor stance
  velocity projected toward the current marker to raise the
  braking speed estimate by at most 0.15 m/s while both soles
  are near the observed floor.
  V401 reduced straight arrival entry to 0.513 m/s but lost the
  floor estimate at 0.160 m. Off-axis entered at 0.744 m/s and
  fell at 0.178 m. Both open runs used the full 0.15 m/s
  correction. The blocked control passed with zero wall
  contacts. V402 capped the correction at 0.07 m/s. Straight
  entered at 1.046 m/s and fell at 0.239 m. Off-axis entered
  at 0.814 m/s and fell at 0.179 m. The blocked control
  passed with zero wall contacts. Removed the correction.
  V403 lowered the V391 approach gait floor from 0.15 to 0.12.
  Straight entered at 1.026 m/s and fell at 0.145 m. Off-axis
  stayed upright and reached 0.236 m, but ended at 0.319 m/s
  without settling. The blocked control passed with zero wall contacts.
  V404 reduced V391's walk-speed command from 0.30 to 0.27 m/s.
  Both open runs fell before entering the arrival radius. Their
  closest distances were 0.419 m straight and 0.826 m off-axis.
  The blocked control again passed with zero wall contacts.
  V405 added predicted lateral-lean compensation to the V391
  swing landing. Straight entered at 1.362 m/s and fell at
  0.290 m. Off-axis stayed upright but stopped 0.454 m away.
  V406 reran V391 without that compensation. Off-axis entered
  at 0.153 m/s and finished 0.264 m away with zero settled time.
  Both blocked controls passed with zero wall contacts.
  V313 applied a lateral offset on six straight ticks and none
  off-axis. Straight still fell at 0.126 m, and off-axis reproduced
  the fall at 0.078 m. Both blocked controls passed without wall
  contact, and neither walking layout settled or touched a wall.

- Shared camera kinematics now rejects a composed scene model before
  allocating inference state. Reach, floor estimation, and navigation
  use the same check. The rendered reach integration test uses a
  separate robot-only model with the same calibrated camera mount.
  The stationary reach entry point now detects its target directly
  from the current RGB-D observation. The integration test blanks
  the image to check that the reach sends no new command when the
  object is absent.

- V425 tests a lower wrist orientation weight during descent, from
  0.040 to 0.025 on V420. Both layout trials share the same settings.
  Shifted held 5.600 s and first lost grip with no confirmations.
  Its closest qualifying clearance was 28.3 mm observed versus
  29.0 mm measured.
  Nominal held 7.690 s and lost grip with zero confirmations. Its
  closest qualifying clearance was 18.4 mm observed versus 27.1 mm
  measured.

- V426 tests partial index closure on V420 during placement. It uses
  the same-frame RGB-D cube fit and encoder-derived mesh separation
  to reduce index relief when one fingertip is still near the cube
  and the other starts to separate. The correction fades to zero at
  larger separation. Both layouts share the controller settings.
  Shifted used the correction on two frames. It reproduced the
  5.790 s hold and first lost grip without issuing release. Its
  closest qualified gap was 28.6 mm observed versus 29.2 mm measured.
  Nominal used the correction on three frames, held 7.245 s and
  reached one confirmation. During the next 25 ms the independently
  measured clearance decreased from 24.7 mm to 20.3 mm despite the
  confirmation hold. V427 holds the measured arm encoder position
  at confirmation entry and resets the smoothed wrist command to the
  same measured pose. Both layouts use the V426 options.
  V427 reproduced the 7.245 and 5.790 s holds and first failed on
  grip loss in both layouts. Nominal still confirmed only one frame.
  The evaluator measured a 4.6 mm clearance loss by the following
  frame versus 4.4 mm with V426. Neither layout issued release.
  V428 starts limiting downward wrist corrections at an observed
  gap of 55 mm instead of 35 mm to reduce descent speed before the
  release window. The lateral guard, retreat, and release criteria
  use the same settings as V427 in both layouts.
  Holds increased from 7.245 to 8.475 s nominal and 5.790 to 6.360 s
  shifted. Closest qualified gaps were 23.2 mm observed versus
  27.4 mm measured, and 30.7 mm versus 31.7 mm. Nominal again
  recorded one confirmation. Both lost grip without release. V429
  adds RGB-D cube leveling during descent to the same V428 controller.
  V429 shortened the holds to 5.185 s nominal and 5.695 s shifted.
  The closest qualified gaps were 29.2 mm observed versus 36.6 mm
  measured, and 66.2 mm versus 67.2 mm. Both first lost grip without
  release confirmation. V430 returns to V428 and raises the weight
  of the current center seed in RGB-D registration from 0.05 to 0.30.
  Raw visible-surface seeds retain their original weight.
  V430 shifted held 6.350 s and first lost grip. Its closest
  qualified gap was 27.4 mm observed versus 28.3 mm measured.
  It recorded no release confirmations or commands.
  Nominal held 8.150 s, confirmed one frame and then lost grip.
  Its closest qualified gap was 24.4 mm observed versus 28.3 mm
  measured. Bilateral contact ended 70 ms before first table contact
  nominal and 85 ms before table contact shifted. V431 and V432
  return to V428 and test a −4 and +4 mm reach shift in the robot's
  lateral axis, respectively, to change the initial pinch placement.
  Within each variant the two layouts use the same reach offset.
  Neither variant entered closure. V431 lost object visibility in
  shifted and failed to settle in reach in nominal. Both V432
  layouts first failed to settle in reach. All recorded zero lift
  and release steps.
  V433 returns to the centered reach and uses the existing RGB-D
  mesh screen, detour, and closure ranking on V428. Nominal and
  shifted marker both stopped in reach because the current camera
  frame could not support the cube geometry screen. The shifted-object
  run is a third check using the same controller settings.
  Shifted object lifted 120 mm, held 7.695 s and lost grip during
  placement without releasing.
  V434 allows the mesh screen to use same-frame cuboid registration
  when the current top-face fit fails. The fallback still checks that
  the fitted center is above the currently observed support surface.
  No earlier cube pose is carried across frames. All three fixtures
  use the same V433 settings plus that fallback.
  Nominal and shifted marker still stopped at the geometry screen
  and never accepted a registration fallback. V435 adds bounded
  retreat through recent screened joint commands to recover the
  camera view. It requires a new frame for any subsequent grasp
  geometry and uses the same settings in all three fixtures.
  V435 nominal issued five reversal updates and then stopped when
  the screened joint sweep intersected the observed cube proxy. It
  issued no closure or release.
  Shifted marker accepted two registered sweeps and six reversal
  updates before the same joint-sweep rejection. V434 shifted object
  reproduced the 120 mm lift and 7.695 s hold, then lost grip without
  releasing.
  V436 tests a retreat when no ordinary sweep candidate passes. It
  checks the current inferred cube proxy along each candidate and
  accepts only an upward wrist motion that improves the limiting
  hand clearance without reducing close clearance at each sample.
  All three layouts run the V435 settings. The evaluator records
  how often the retreat is selected.
  V436 selected the retreat five times nominal and once shifted
  marker. Both exhausted reach recovery without a current cube fit
  sufficient for the screen. Neither entered closure.
  The shifted-object run reproduced the 120 mm lift and 7.695 s
  hold, then lost grip. V437 tests the existing visibility score
  as part of the reach ranking. It favors candidates whose calibrated
  hand meshes occlude fewer rays to the cube fitted from current RGB-D.
  The three fixtures run identical settings.
  V437 stopped at joint-sweep intersection in nominal and at
  insufficient current geometry in both shifted fixtures. None
  grasped or lifted the cube. V438 tests the V417 free-standing
  grasp and placement controller on the fixed base, removing only
  the free-standing mode and its stance feedback. The three fixtures
  share the complete controller, including measured closure and
  encoder-based pinch latching, with no scene-specific changes.
  V438 first stopped at insufficient cube geometry in all three
  layouts. In nominal and shifted marker the registration count
  exceeded the top-fit count by one, matching the frame where the
  top-fit could not supply a screen. V439 enables the existing
  same-frame registered sweep fallback on V438 across all layouts.
  V439 accepted 12 registered sweeps nominal and four shifted
  marker, but all three layouts eventually stopped on insufficient
  geometry, without lifting. V440 returns to V428 and triggers
  partial index closure from an imbalance between the two current
  mesh gaps while the cube remains near the pinch. Both layouts use
  the same controller and release criteria.
  The rule activated on 82 nominal and eight shifted updates. Holds
  were 7.645 and 6.365 s, versus 8.475 and 6.360 s on V428. Both
  first failed on grip loss and issued no release.
  Across 188 local fixed-base pairs, V407, V408 and V410 had the
  longest worse-layout hold, 7.155 s. None released. V441 revisits
  the V407 configuration with the current robot-only calibration and
  center-seed correction, and starts slowing descent at 55 mm. Both
  primary layouts share the same controller settings.
  The hidden-object control stopped at pregrasp without lifting or
  issuing release.
  The visible V441 layouts held 9.265 s nominal and 7.170 s shifted.
  Their closest qualified gaps were 24.4 mm observed versus 32.4 mm
  measured and 42.0 mm versus 43.2 mm. Both first lost grip without
  release confirmation.
  V442 tests that same 55 mm slowdown threshold on the previously
  upright V417 free-standing controller, with no release or grasp
  criteria changes between layouts.
  V442 reproduced the V417 holds of 10.815 and 9.315 s with no
  falls. Nominal again registered three footprint-ready frames,
  shifted none, and both timed out on alignment without release.
  V443 also fits the marker and computes placement corrections in
  the current RGB-D floor frame on that free-standing baseline.
  Both stayed upright but timed out with zero confirmations. Nominal
  held 9.315 s with one footprint-ready frame. Shifted held 10.815 s
  with four footprint-ready frames and reached a qualified gap of
  61.3 mm observed versus 62.5 mm measured. V444 increases placement
  observation frequency from 20 Hz to 40 Hz with V443's settings in
  both layouts.
  Nominal held 10.485 s and recorded nine footprint-ready frames,
  then lost grip. Its closest qualified gap was 44.5 mm observed
  versus 48.2 mm measured. Shifted held 9.315 s and timed out on
  alignment without a footprint-ready frame. Both stayed upright
  and issued no release.
  V445 lowers the free-standing transfer hover gap from 65 to 50 mm
  on V444 so the cube starts closer to the marker when a valid
  footprint is first observed. The guard and release criteria are
  unchanged and both layouts use the same settings.
  V445 stayed upright and held 9.250 s nominal and 9.315 s shifted.
  Nominal recorded no footprint-ready frame, shifted one, and both
  timed out on alignment without release. V446 returns to V443 and
  ranks observed yaw candidates by their centered footprint, leaving
  the translation controller to correct the observed center offset.
  V446 held 9.225 s nominal and 10.815 s shifted without falling.
  Nominal had one footprint-ready frame and shifted had five. The
  shifted gap was 56.5 mm observed versus 57.6 mm measured at the
  closest qualifying frame. Both timed out without confirming release.
  V447 returns to V443 and prioritizes translation on the axis with
  the smallest current footprint margin in both layouts.
  V447 nominal lost grip after 8.535 s without a footprint-ready frame.
  Shifted held 9.315 s, had two footprint-ready frames and timed out
  without confirming release. Both stayed upright. V448 returns to
  V446 and applies its centered-footprint yaw adjustment only within
  30 mm of the currently observed marker center.
  V448 held 9.315 s in both layouts and timed out on alignment,
  with zero footprint-ready frames and no releases. V449 returns
  to V446 and raises the placement correction gain from 1 to 1.25
  in both layouts. Both stayed upright and reached one footprint-ready
  frame each. Nominal held 8.765 s and shifted held 8.145 s before
  encoder-confirmed grip loss. Neither started descent or release.
  V450 instead lowers the correction gain to 0.85 on V446. Nominal
  held 9.315 s with one footprint-ready frame. Shifted held 10.815 s
  with two footprint-ready frames and entered guarded descent. The
  lowest independently scored cube bottom in those two qualifying
  frames was 91.7 mm above the marker. Both stayed upright and
  timed out without release. V451 increases placement observations
  from 20 Hz to 40 Hz on V450 in both layouts.
  Both held 10.815 s and started descent. The lowest independently
  measured gaps with valid footprint and grip were 73.0 mm nominal
  and 89.4 mm shifted. Both timed out with zero releases.
  V452 instead doubles guarded descent gain and applies that gain to
  far-field descent speed when the current footprint qualifies.
  Nominal reproduced V450. Shifted recorded 10 descent observations
  versus 153 on V450, with no improvement in the qualified gap.
  V453 tests yaw recovery on V450. If a fresh fit loses containment
  during descent while the observed cube bottom is above the 55 mm
  slow-descent threshold, the wrist can correct yaw with lowering
  blocked. Near the surface the wrist still holds the existing yaw.
  Recovery activated on 15 shifted observations. Nominal never
  started descent. Neither improved its closest qualified gap or
  released. The trial switch was removed after scoring.
  V454 returns to V451 and lowers the hold-height target gap from
  65 to 55 mm while keeping all release criteria fixed.
  V454 nominal lost grip after 8.830 s before achieving containment.
  Shifted held 9.315 s and timed out with one footprint-ready frame
  and no descent. Both stayed upright and issued no release.
  V455 revisits fixed-base visual placement with 30% index relief
  during transfer, compared with 40% on V441. Nominal and shifted
  lost grip after 8.240 and 7.240 s. Their lowest qualified evaluator
  gaps were 49.7 and 43.1 mm, versus 32.4 and 43.2 mm on V441.
  Neither issued release. V457 tests 45% relief on that same fixed-base
  control. Grip loss followed 7.175 and 7.285 s of hold, with qualified
  gaps of 55.0 and 43.3 mm. Neither issued release. V459 returns to 40%
  relief and raises the near-surface descent step cap from 1 to 2 mm.
  Both lost grip without a release confirmation. Nominal held 9.250 s
  and came within 32.7 mm at a qualified frame. Shifted held 6.580 s
  and came within 42.3 mm. V441 held longer in both layouts.
  V451 had current
  footprint estimates in 365 of 380 nominal and all 380 shifted
  evaluations, with median margins of −5.3 and −5.8 mm. V456 tests
  a 0.035 rad footprint-driven wrist tilt on V451 before descent.
  Nominal and shifted lost grip after 6.765 and 6.105 s, respectively,
  despite both staying upright. Neither released. V458 returns to
  V451 and increases encoder-latched pinch preload from 0.16 to 0.18 rad
  to test retention with the same visual alignment and release guards.
  V458 reproduced V451's hold times, footprint counts, and minimum
  qualified gaps in both layouts. Both timed out without release.
  V460 instead tests a 0.12 rad preload cap and logs the actual
  joint increments after clipping to the remaining closure target.
  The cap applied to both monitored joints in both layouts. Every
  sampled placement tick saturated both grip actuators on V460 and
  V451. Hold duration, descent counts, and qualified gaps matched,
  with no releases. This explains why preload changes in this range
  did not improve transfer under the calibrated actuator limits.
  V461 keeps horizontal correction active above the near-surface
  zone while preserving the descent and release guards. V462 tests
  fixed-base wrist IK orientation weight 0.025 versus 0.04 on V441.
  At the lowest qualified descent frame on V441 shifted, translation
  residual was 12.2 mm with 43.2 mm measured clearance. V463 tests
  prioritizing the limiting footprint axis on the 40 Hz free-standing
  V451 controller.
  V461 reproduced V451 nominal. Shifted lost grip after 9.955 s
  with the same lowest qualified gap, 89.4 mm. V462 lost grip in both
  layouts without release. Its lowest qualified gap worsened to
  39.6 mm nominal but improved to 31.6 mm shifted. V464 tests an
  intermediate orientation weight of 0.0325 in both fixed-base layouts.
  V464 held 9.050 s nominal and 6.500 s shifted before grip loss.
  It reached 43.6 and 39.4 mm respectively at qualified frames.
  Neither had a release confirmation.
  V463 lost grip while upright after 8.325 s nominal and 8.720 s
  shifted. The lowest grip-qualified footprint was 77.6 mm nominal
  and 53.5 mm shifted, compared with 73.0 and 89.4 mm on V451.
  Neither issued release. V465 uses a 6 mm rather than 12 mm target
  clearance during V441's guarded fixed-base descent. Confirmation
  and final placement acceptance use the existing criteria. Both
  lost grip without confirmation, at qualified gaps of 37.9 mm
  nominal and 42.9 mm shifted. The trial switch was removed. V466
  lowers V463's overall correction gain from 0.85 to 0.75 in both
  free-standing layouts while keeping the preferential axis correction.
  V466 stayed upright but lost grip after 8.540 s nominal and 9.750 s
  shifted. Qualified gaps were 72.4 and 91.6 mm, and both recorded
  zero releases. V467 instead keeps V463's overall gain and reduces
  only the limiting-axis multiplier from 1.6 to 1.3.
  Nominal lost grip after 8.835 s, at a minimum qualified gap of
  77.8 mm. Shifted held 10.815 s with a gap of 89.7 mm and timed
  out on alignment. Both stayed upright and issued no release, so
  the configurable multiplier was removed. V468 returns to V463 and
  tests 1.5× descent speed while the current footprint qualifies
  above the slow-descent region.
  V468 reproduced V463 nominal. Shifted lost grip after 7.860 s and
  regressed to a qualified gap of 89.7 mm.
  V469 instead preserves the encoder wrist orientation at descent entry
  on V463 in both layouts. Shifted held 10.365 s before losing grip
  but did not improve the 89.7 mm gap. Nominal again lost grip at
  8.325 s before starting descent. All four runs stayed upright and
  issued no release. V470 tests V462's lower fixed-base orientation
  weight with a 1.5 mm near-surface descent cap in both layouts.
  V470 held 9.140 s nominal and 6.525 s shifted before losing grip.
  Qualified gaps were 43.4 and 36.5 mm, both worse than V462.
  Neither layout released.
  V471 returns to the V469 free-standing controller and adds the
  existing screened lower grasp candidates to seek a more stable
  pinch before transfer.
  V471 reproduced V469's hold times and qualified gaps in both
  layouts, ending on grip loss with zero releases.
  V472 returns to V462 and removes the vertical smoothing delay
  only while the current footprint qualifies and the cube is above
  the 55 mm slow-descent zone. The near-surface guard still applies.
  V472 nominal held 9.575 s and reached a qualified gap of 36.3 mm,
  versus 39.6 mm on V462. Shifted held 6.295 s and reached 36.2 mm,
  versus 31.6 mm on V462. Neither confirmed release before losing grip.
  V473 adds visual cube leveling with center compensation on V462
  to limit translation of the observed cube while rotating the wrist
  during guarded descent.
  V473 lost grip after 4.250 s nominal and 5.445 s shifted.
  Qualified gaps regressed to 53.1 and 68.1 mm. Neither released.
  V474 tests center compensation alone on the V463 free-standing
  comparison, with no additional visual leveling.
  V474 matched the nominal hold of 8.325 s and shortened the
  shifted hold to 7.645 s, with qualified gaps of 77.6 and 89.7 mm.
  Both stayed upright and lost grip before release.
  V475 starts from V463 and adds a small 0.006 ranking penalty for
  predicted opposing contacts at different heights on the current
  RGB-D cube proxy. It keeps the closure and release guards.
  V475 lost enough visible cube geometry to screen the arm sweep
  in both layouts. It stopped in reach before closure or lift.
  V476 revisits V472 fixed-base placement with descent orientation
  weight 0.015 versus 0.025 to test whether wrist translation can
  track the marker more closely without changing release criteria.
  V476 nominal held 8.745 s and reached a qualified gap of 38.3 mm.
  Shifted held 6.170 s and reached 33.8 mm. Both lost grip before
  release. V477 returns to V472 and tests a placement filter
  smoothing gain of 0.45 rather than 0.35 to reduce command lag.
  V477 lost grip after 8.170 and 6.490 s. The qualified gaps
  regressed to 47.8 and 49.6 mm, with no releases. V478 tests
  a gentler gain of 0.28 on V472 with the same clearance guards.
  V478 lost grip after 8.790 s and 6.610 s, with qualified gaps
  of 41.5 and 36.5 mm. Neither released.
  V479 enables the bounded encoder-relative inspection move on
  free-standing V463. Placement still requires a fresh RGB-D cube
  and marker estimate after the move.
  V479 lost grip after 6.255 s nominal and 5.765 s shifted, with
  no release. V480 instead shortens V463's commanded lift from
  120 to 90 mm so the transfer starts closer to its operating
  height, with the same independent lift and placement criteria.
  V480 actual lift was 107.7 mm nominal and 133.2 mm shifted.
  Both lost grip after 8.645 and 9.225 s, with qualified gaps
  of 75.7 and 94.3 mm. Neither released.
  V481 tests a fixed wrist orientation from descent entry on V472
  to reduce orientation-induced changes in grasp load during lowering.
  V481 nominal held 8.425 s and reached a qualified gap of 41.0 mm.
  Shifted held 6.460 s and recorded one release-ready frame at a
  19.1 mm evaluator gap versus 19.7 mm from RGB-D. At the next frame
  the cube was below the marker surface estimate and the footprint
  and grip checks both failed. The controller withheld release and
  both runs ended on encoder grip loss. V483 enables the existing
  index-finger support response to current mesh-gap imbalance.
  V483 applied that response on eight nominal and nine shifted
  observations. Both lost grip without release, at qualified
  gaps of 43.1 mm nominal and 41.1 mm shifted. V484 returns to
  V481 and tests 0.04 rad hinge preload when the present cube fit
  shows the cube slipping off the pinch axis.
  V484 requested preload on 306 nominal and 204 shifted updates,
  but both hold times and qualified gaps matched V481 exactly.
  Neither released. V486 reruns V481 with the head mount checks.
  V486 reproduced the nominal 8.425 s hold and shifted 6.460 s hold,
  including one shifted release-ready frame at 19.1 mm. It withheld
  release when the next frame failed the footprint and grip checks.
  V485 instead returns to V481 with a 0.7 mm rather than 1.0 mm
  cap per near-surface descent update to reduce the applied
  downward correction before release confirmation.
  V485 lost grip after 8.835 s nominal and 6.465 s shifted.
  Qualified gaps were 40.3 and 41.4 mm, with no release confirmation.
  V487 gates the existing visual index recovery to the current
  near-surface descent zone on V481, with the same release guard.
  V487 reproduced V481 nominal. Shifted used the response on two
  frames, reached a qualified gap of 37.7 mm and recorded no
  confirmation. Both lost grip. Removed the near-surface switch.
  V489 instead tests 0.05 rad of wrist yaw during transfer on
  V481, preserving the reached wrist orientation during descent.
  V489 held 8.965 and 6.785 s before grip loss, with qualified
  gaps of 40.0 mm nominal and 39.7 mm shifted and no confirmation.
  V490 repeats V481 with a bounded −0.035 rad transfer yaw.
  V490 held 9.150 s nominal and 7.055 s shifted before grip loss,
  with qualified gaps of 35.6 and 41.8 mm. Neither confirmed release.
  V491 returns to V481 and also cancels pending downward travel
  during the near-surface descent when the current mesh fit no
  longer confirms both fingertips are near the cube. Release
  still requires the same consecutive qualifying frames.
  V491 intervened on five shifted observations, beginning at a
  36.7 mm evaluator gap before the observed loss of the grasp.
  It matched V481's hold durations and had no confirmation frames.
  Removed the trial guard. V492 observes the descent every 15 ms
  instead of 25 ms, preserving the 150 ms confirmation window.
  V493 uses the same frame rate with a 0.6 mm rather than 1 mm
  near-surface update cap, to match V481's nominal cap per second.
  V492 lost grip after 9.180 s nominal and 7.040 s shifted.
  Qualified gaps were 38.1 and 40.9 mm. Neither confirmed release.
  V493 held 9.205 and 7.020 s before grip loss. Qualified gaps
  were 33.0 and 41.6 mm with no release confirmation.
  Removed the experimental 15 ms cadence option.
  V494 returns to V481's 25 ms cadence and reduces the initial
  middle-finger curl multiplier from 1.25 to 1.20 in both layouts.
  V494 nominal held 9.160 s and shifted 6.155 s before grip loss.
  Qualified gaps were 39.7 and 41.3 mm. Neither confirmed release.
  V495 returns to V481 and tests a 27° rather than 25° palm approach
  yaw before the wrist orientation is held at descent entry.
  V495 did not settle the reach in either layout and stopped
  before closure. V496 instead restores the 25° approach and
  starts thumb closure at 0.240 s versus 0.275 s on V481.
  Nominal held 8.870 s and reached three consecutive release-ready
  frames, with a qualified evaluator gap of 29.3 mm. Shifted held
  5.995 s and reached 39.6 mm without confirmation. Both lost
  grip before release. V497 tests the intermediate delay 0.255 s.
  V497 held 8.730 and 6.140 s before grip loss and reached
  qualified gaps of 37.1 and 42.3 mm, with no confirmation.
  V498 returns to V496 and changes the thumb-base closure target
  from zero to 0.045 rad to test stability of the pinch.
  V498 nominal lost the current cube detection in reach and shifted
  lost encoder grip in lift. Neither completed a hold.
  In V496 nominal, the footprint margin fell from 4.1 to 3.3 mm
  between confirmation frames while both current fingertip mesh
  distances still passed. V499 tests holding height through
  successive qualifying observations with the original low-corner
  horizontal lock. V500 also permits a bounded lateral correction
  during that hold while projecting out vertical motion. Both
  retain the seven-frame release-confirmation gate.
  V499 nominal held 8.905 s and reached two confirmation frames.
  V500 nominal held 8.900 s and returned to three confirmation
  frames, with a measured gap of 28.4 mm. Shifted reproduced V496
  in both runs. All lost grip without release. V501 raises the
  lateral correction cap from 2 to 3 mm per 25 ms observation
  only while the current release conditions pass.
  V501 reproduced V500's holds, qualified gaps, and three nominal
  confirmation frames. Neither released. Removed the lateral
  confirmation switch.
  V502 returns to V496 and waits for an 8 mm observed footprint
  margin before freezing lateral descent correction. The existing
  near-surface lock and 4 mm release margin both still apply.
  V502 lost grip after 8.880 s nominal and 6.070 s shifted.
  Qualified gaps were 38.1 and 40.1 mm and neither confirmed
  release. V503 tests an intermediate 6 mm margin before
  freezing lateral descent correction.
  V503 lost grip after 8.660 s nominal and 6.060 s shifted,
  with qualified gaps of 39.0 and 40.4 mm. Neither confirmed release.
  Removed the experimental descent centering margin.
  V504 returns to V496 and anchors lateral wrist commands to the
  encoder position when the current footprint qualifies in descent.
  This tests whether residual horizontal reference motion contributes
  to losing containment during confirmation.
  V504 lost grip earlier in both layouts, after 6.010 s nominal
  and 4.955 s shifted. Qualified gaps were 34.4 and 60.7 mm,
  without confirmation or release.
  The V482 shifted trace had 34 independently scored thumb–table
  contact steps in reach despite final wrist error of 3.8 mm.
  V505 repeats that free-standing comparison and checks each
  predicted hand mesh sweep against the tabletop height inferred
  from the current frame, in addition to the existing cube screen.
  V505 reproduced V482. Nominal held 9.320 s without release and
  shifted did not settle the reach, still recording 34 thumb–table
  contact steps. V506 requires 6 mm clearance above the observed
  support and counts the sweep samples rejected by that filter.
  V506 nominal reproduced the 9.320 s hold and alignment timeout.
  Shifted recorded 32 support rejections and zero thumb–table
  contacts in reach, but stopped without a clear sweep before lift.
  V507 adds a bounded retreat from below the support margin
  only if sampled hand clearance improves monotonically toward
  the 6 mm margin and the existing cube distance remains clear.
  Normal approach sweeps still require the full margin.
  V507 shifted accepted two such retreats and continued without
  thumb–table contact in reach. Its final wrist error was 24.2 mm
  and the encoder-derived arm rate remained above the settling
  limit at timeout. Nominal reproduced V506. V508 adds up to 1.5 s
  of reach time only after a clearance retreat. Shifted again
  did not settle, but its final target error fell to 10.5 mm.
  V509 holds the current encoder wrist command when the same-frame
  geometry supports closure and both the position and open-hand
  sweep are valid. The existing four-frame settling requirement
  and release criteria still apply.
  V509 shifted used seven wrist holds and recorded nine settled
  frames. It lifted 121.1 mm and held 5.955 s without thumb–table
  contact in reach, then lost grip during placement. V510 adds
  preservation of wrist orientation at descent entry to the
  same controller in both free-standing layouts.
  V510 held 8.930 s nominal and 6.550 s shifted, improving the
  shifted hold by 0.595 s. It reproduced V509's qualified plane
  gaps and neither layout completed release.
  V509 nominal used 12 wrist holds, lifted 126.9 mm and held
  8.930 s. The qualified plane gaps were 53.8 mm nominal and
  97.4 mm shifted. Both lost grip before release. V511 tests the
  existing current-frame held-cube fit on V509 to improve the
  transfer estimate, with the same sweep and release guards.
  V511 held 8.785 s nominal and 6.595 s shifted. Nominal never
  had a grip-qualified footprint. Shifted reached a qualified
  gap of 97.5 mm, close to V509. Median evaluator error in the
  relative cube-to-marker translation was 2.3–2.5 mm despite
  roughly 20 mm errors in the individual camera estimates.
  Both lost grip without release. V512 adds a visible-face
  initializer to the current-frame fit. V513 is a fixed-base
  comparison at thumb onset 0.245 s, one physics step later than
  V496's 0.240 s, with the same release-confirmation requirement.
  V512 lost grip after 8.885 and 5.965 s with qualified gaps of
  55.7 and 97.3 mm. V513 lost grip after 7.935 and 6.035 s with
  qualified gaps of 43.4 and 39.6 mm. Neither run pair confirmed
  release. V514 tests thumb onset at 0.230 s on V496.
  V515 tests fitting the dominant plane within the current
  marker depth mask on V510. It keeps the same floor calibration,
  wrist hold, and placement criteria across both free-standing layouts.
  V514 held 8.605 and 6.095 s with qualified gaps of 39.3 and
  42.5 mm. V515 nominal held 9.120 s but recorded no
  grip-qualified footprint, and shifted lost grip after 5.955 s
  with a qualified gap of 86.7 mm. Neither trial confirmed release.
  V516 applies the existing centered-footprint yaw criterion to
  V496 fixed-base transfer before holding the wrist in descent.
  V516 lost grip after 8.945 and 6.020 s, with qualified gaps
  of 36.6 and 38.9 mm and no confirmed release. V517 returns to
  V496 with the thumb onset one physics tick earlier, at 0.235 s.
  V517 lost grip after 8.180 and 6.055 s with qualified gaps
  of 42.8 and 40.0 mm, without confirmation or release.
  V518 returns to V496 and doubles wrist damping only while
  release confirmation is active. It keeps the same hold pose,
  torque clipping and confirmation window. Nominal and shifted
  lost grip after 8.870 and 5.995 s. Nominal had two consecutive
  confirmation frames instead of V496's three, at a 30.6 mm gap.
  Shifted had zero confirmation frames and a 39.6 mm gap.
  Neither released. Removed the extra damping.
  V519 applied V510's free-standing tabletop sweep and wrist settle
  to the fixed base. Nominal lost enough visible cube geometry
  to prevent endpoint screening before closure. Shifted could
  not find a clear grasp endpoint. Neither released.
  V520 used calibrated wrist kinematics and current arm encoder rates
  to damp lateral placement corrections. Nominal held for 9.325 s
  and shifted for 6.130 s. Both lost grip during placement, recorded
  zero aligned release frames, and never commanded release.
  Removed the damping option. All 140 skill-lab tests passed under EGL.
  Independent contact traces show that bilateral fingertip contact
  ended 170 and 90 ms before first cube–table contact in V496,
  and 90 and 95 ms before it in V520, nominal and shifted respectively.
  The cube slipped before the table could support it.
  V521 tests a 4 mm observed bottom-gap target in place of V496's
  12 mm target. It keeps the 1 mm near-surface step and all
  observed release checks. Nominal reproduced the entire V496
  placement trace, including the three qualifying frames at
  observed bottom gaps of 24.8, 22.8 and 21.9 mm. Shifted
  reproduced V496's 5.995 s hold and recorded zero qualifying
  frames. Both lost grip without release at the same contact times
  as V496. Removed the target-gap override.
  V522 disabled the wrist hold during release confirmation while
  retaining the confirmation checks. Nominal and shifted lost
  grip after 8.900 and 5.995 s with zero releases. V523 repeated
  the shifted result. V524 used V496 with a shifted cube and a
  hidden-cube control. The shifted cube failed to settle the
  reach before closure. The hidden cube was rejected before
  grasp with `pregrasp:missing_object`. Neither trial lifted the cube.
  V488 repeats the V463 free-standing comparison under the
  tightened head-camera checks. It reproduced the upright
  holds of 8.325 and 8.720 s before grip loss, with zero releases.

- The RGB-D adapter now rejects world cameras and cameras attached
  outside the calibrated G1 head mount before it creates a renderer.
  Produced frames identify their camera. Robot-relative kinematics
  rejects an identified frame from a different camera calibration.
  Regression cases cover a world camera using the head-camera name,
  a detached head, a wrist-mounted camera, and a frame/calibration
  mismatch. All 137 skill-lab tests passed.
  Perception also rejects unlabeled frames and unknown camera names.
  The synthetic RGB-D fixtures now identify their configured camera.
  All 137 skill-lab tests passed with the identity requirement.

- The direct stage runtime and the protocol adapter now share
  preflight for archived world motion and spatial snapshots, and
  both validate onboard beliefs before motion. Direct-runtime
  regressions verify that rejected recipes do not sample or
  command the reference provider. All 139 skill-lab tests passed.
  V482 revisits V475's grasp ranking with the existing same-frame
  cube registration fallback for open-hand sweep screening.
  V482 used two registered sweeps nominal and six shifted. Nominal
  held 9.320 s and timed out on placement alignment. Shifted stopped
  in reach without settling. Neither issued release.
  The full skill-lab suite passed 134 tests.
  The full humanoid skill test suite passed 134 tests.

- The low-level stage runtime could still capture and replay spatial
  snapshots when called outside the guarded protocol. Snapshot and
  snapshot-reference execution now reject with
  `spatial_memory_unavailable`. Live pose references must match their
  belief timestamp and be at most 250 ms old. Archived snapshot
  programs remain loadable for inspection. The full suite passed
  after removing snapshot execution, and the 37 focused program,
  curriculum, and scene tests passed after bounding live pose age.
  Protocol preflight now rejects world-coordinate motion and
  root-dependent adaptive stage programs before requesting a host
  belief or evaluating preconditions. Tests fail if an archived
  world-motion package calls either host callback. All 133 tests passed.

## Reproduce the physical trials

The V317 navigation comparison uses the same controller in all three
layouts. Run the command as written for straight, add `--lateral-goal`
for off-axis, or add `--blocked` for the obstacle control. Use a separate
output directory for each.

```bash
MUJOCO_GL=egl PYTHONPATH=. .venv-skill-lab/bin/python \
  scripts/test_onboard_navigation.py --output /tmp/onboard-nav-v317-repro \
  --support-hold --calibrated-start --walk-speed .29 --planning-ticks 8 \
  --ramp-ticks 20 --recover-support --land-swing --brake-support \
  --brake-damping 1.7 --brake-center-gain 3 --brake-acceleration-limit .8 \
  --foot-reference --slow-radius .7 --range-brake --approach-support \
  --approach-gait-floor .15 --visual-yaw-rate --gait-ankle-gain .08 \
  --anchor-feet --stride-m .09 --floor-landing --braking-deceleration .25 \
  --brake-resume-rate .16 --final-approach-scale 1 --anchored-swing-clearance .035 \
  --stance-guided-pelvis --pelvis-range-brake --stop-before-arrival \
  --finish-swing-before-brake --capture-brake-foot --capture-lateral \
  --smooth-recovery-blend
```

The navigation command below uses the shared V275 settings with the
current continuous approach ramp. Use
`--lateral-goal` or `--blocked` with a fresh output directory for the
other two layouts. The historical V272 and V275 measurements used the
hard final-approach threshold.

```bash
MUJOCO_GL=egl PYTHONPATH=. .venv-skill-lab/bin/python \
  scripts/test_onboard_navigation.py --output /tmp/onboard-nav-v275-repro \
  --support-hold --calibrated-start --walk-speed .27 --planning-ticks 8 \
  --ramp-ticks 20 --recover-support --land-swing --brake-support \
  --brake-damping 3.4 --brake-center-gain 5 --brake-acceleration-limit 1.1 \
  --foot-reference --slow-radius .7 --range-brake --approach-support \
  --approach-gait-floor .55 --visual-yaw-rate --gait-ankle-gain .08 \
  --anchor-feet --stride-m .09 --floor-landing --braking-deceleration .25 \
  --brake-resume-rate .16 --final-approach-scale .60 --anchored-swing-clearance .035 \
  --stance-guided-pelvis --pelvis-range-brake --stop-before-arrival \
  --finish-swing-before-brake --recovery-ankle-balance --recovery-ankle-gain .5 \
  --visual-support-brake --visual-support-brake-gain .5
```

Run from the repository root with the skill-lab environment and the local
ScaleBFM assets. Each invocation writes its own independent evaluator output.
A failed episode exits nonzero and still writes `metrics.json`.

```bash
MUJOCO_GL=egl PYTHONPATH=. .venv-skill-lab/bin/python scripts/test_onboard_stationary_pick.py \
  --output /tmp/onboard-pick-nominal --case nominal --palm-yaw-deg 25 \
  --fingertip-target --high-resolution --tabletop-clearance --fit-top --partial-face \
  --encoder-lift --thumb-delay .25 --middle-curl 1.25 --lift-ramp .75 \
  --register-approach --choose-wrist --reveal-marker --visual-place --fit-marker \
  --register-held --register-tilt --staged-place --grip-gate --hold-transfer-height \
  --corner-descent --retry-alignment --smooth-place --footprint-release \
  --align-placement-yaw --descent-grace 1.5 --guard-descent --steady-footprint \
  --retreat-descent --place-seconds 6 --isolate-support

MUJOCO_GL=egl PYTHONPATH=. .venv-skill-lab/bin/python scripts/test_onboard_navigation.py \
  --output /tmp/onboard-walk-off-axis --lateral-goal --support-hold --calibrated-start \
  --planning-ticks 8 --ramp-ticks 20 --recover-support --brake-support \
  --foot-reference --slow-radius .7 --range-brake
```

For pick-and-place, change only the output and `--case` to run the
`shifted_marker` or `hidden_object` fixture. For navigation, omit
`--lateral-goal` to run straight or replace it with `--blocked` for
the obstacle control. Use a fresh output path for each run.

The fixed-base V322 comparison uses the same flags in both visible layouts.
Set `--case shifted_marker` and use a fresh output path for the shifted run.

```bash
MUJOCO_GL=egl PYTHONPATH=. .venv-skill-lab/bin/python \
  scripts/test_onboard_stationary_pick.py --output /tmp/onboard-v322-repro --case \
  nominal --palm-yaw-deg 25 --fingertip-target --high-resolution \
  --tabletop-clearance --fit-top --partial-face --encoder-lift --thumb-delay .25 \
  --middle-curl 1.25 --lift-ramp 1.0 --register-approach --choose-wrist \
  --reveal-marker --visual-place --fit-marker --register-held --register-tilt \
  --staged-place --grip-gate --hold-transfer-height --corner-descent \
  --retry-alignment --smooth-place --footprint-release --align-placement-yaw \
  --descent-grace 1.5 --guard-descent --steady-footprint --retreat-descent \
  --place-seconds 6 --isolate-support --fast-place-observation --descent-gain 2 \
  --footprint-window --descent-votes 2 --index-curl 1.15 \
  --prioritize-footprint-axis --transfer-index-relief .25
```

The V198 free-standing control sustains the lift and starts guarded
descent in both visible layouts. It times out before release.

```bash
MUJOCO_GL=egl PYTHONPATH=. .venv-skill-lab/bin/python scripts/test_onboard_stationary_pick.py \
  --output /tmp/onboard-free-nominal --case nominal --palm-yaw-deg 25 \
  --fingertip-target --high-resolution --tabletop-clearance --fit-top --partial-face \
  --encoder-lift --thumb-delay .25 --middle-curl 1.25 --lift-ramp .75 \
  --register-approach --choose-wrist --reveal-marker --visual-place --fit-marker \
  --register-held --register-tilt --staged-place --grip-gate --hold-transfer-height \
  --corner-descent --retry-alignment --smooth-place --footprint-release \
  --align-placement-yaw --descent-grace 1.5 --guard-descent --steady-footprint \
  --place-seconds 8 --isolate-support --free-standing --stance-feedback --grasp-pitch 0 \
  --screen-descent --detour-descent --approach-lift .08 --mesh-descent \
  --screen-grasp-endpoint --route-grasp --rank-closure --stabilize-grasp-choice \
  --opposed-closure --two-finger-target --measured-closure --settle-filter-seconds .15 \
  --latch-pinch --pinch-preload .16 --footprint-yaw --place-gain 1 \
  --footprint-window --descent-votes 2 --placement-hover-gap .065 --preserve-lift-wrist \
  --fast-place-observation --descent-gain 2
```
