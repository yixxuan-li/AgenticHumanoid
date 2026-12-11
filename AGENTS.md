# Repository instructions for coding agents

## Scene-independent robot skills

- Use the same executable behavior and parameters for a given skill version
  across scenes. Do not add or use scene-specific skill configuration or
  scene-name branches for grasp, gait, timing, recovery, or success criteria.
- Do not use preset corridors or start and goal coordinates keyed by scene.
  Resolve poses and routes using only onboard observations, sensor calibration,
  and explicit task inputs that carry no privileged scene state.
- For mobile tasks with omitted endpoints, select them deterministically
  from currently observed clearance. Check clearance for the robot and
  payload along the route and at the manipulation endpoints. Return
  `no_feasible_corridor` before motion if no candidate satisfies the task.
- Keep automatic corridor selection independent of scene IDs. Verify the
  same frozen versions of ground
  pickup, bimanual carry, and handoff in Coastal, Urban, and an additional
  reconstructed scene without adding scene-specific configuration.

## Strict onboard-only inference

- During inference, the humanoid and every component acting on its behalf
  must use only head-camera RGB-D, calibrated camera and robot kinematics,
  onboard joint encoder positions, timing, explicit task intent, and state
  derived from these inputs. This applies to perception, localization,
  planning, control, and recovery. In simulation, expose the corresponding
  encoder readings through the observation interface.
- Build clearance from the current observation. Discard scene geometry,
  maps, and object locations before the next observation, subject to the
  grasp exception below. Control state such as encoder rates and recent
  joint commands is allowed.
- During the final approach of an active grasp, a skill may briefly retain
  the latest target estimate derived from head-camera RGB-D for that grasp.
  Use it only when current RGB-D and calibrated robot kinematics explain
  the loss of visibility as self-occlusion, the hand is already near the
  target, and current observations support clearance for the remaining
  motion. Bound the estimate's age and continuation distance with fixed,
  scene-independent limits. Refresh it on a valid current detection.
  Invalidate it when current evidence contradicts the estimate, the
  bounds are exceeded, or the grasp ends or aborts. After invalidation,
  stop advancing and reacquire the target before continuing.
- Never provide inference with external camera views, prebuilt scene maps,
  reconstructed scene geometry, global collision grids, simulator ground truth,
  or oracle poses. This prohibition also covers features, routes, and other
  inputs derived from those sources. A task instruction may communicate intent
  without leaking privileged scene state.
- The simulator may use full scene assets to run physics, render onboard
  sensor readings, and independently evaluate outcomes. Keep that privileged
  state outside the inference path.
