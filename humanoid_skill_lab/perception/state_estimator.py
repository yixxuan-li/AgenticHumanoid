"""Known color/geometry RGB-D detector. No simulator access in this module."""
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from humanoid_skill_lab.types import HEAD_CAMERA_MOUNTS, BeliefState, Pose, Truth


def observed_region_membership(obj, target, geometry):
    """Observed full footprint in the marker frame, distinct from task truth."""
    object_rotation=Rotation.from_quat(obj.quaternion_wxyz,scalar_first=True).as_matrix()
    target_rotation=Rotation.from_quat(target.quaternion_wxyz,scalar_first=True).as_matrix()
    relative=target_rotation.T@object_rotation
    size=np.asarray(geometry['halfsize'])
    def extent(rotation):
        if geometry['shape']=='cylinder':
            return size[0]*np.sqrt(np.maximum(0,1-rotation[:,2]**2))+size[2]*np.abs(rotation[:,2])
        return np.abs(rotation)@size
    delta=target_rotation.T@(np.asarray(obj.position)-target.position)
    return bool(np.all(np.abs(delta[:2])+extent(relative)[:2] <= .065)
                and abs(obj.position[2]-target.position[2]-extent(object_rotation)[2]) < .03)


def validate_onboard_observation(obs):
    if obs.oracle_poses:
        raise ValueError("Oracle poses must never enter onboard perception")
    if (obs.source != "camera" or obs.world_from_camera is not None
            or not obs.proprioception.keys() <= {"joint_position"}):
        raise ValueError("Perception accepts only onboard RGB-D and joint encoders")
    if obs.camera_name not in HEAD_CAMERA_MOUNTS:
        raise ValueError("Perception requires an identified onboard head camera")


class StateEstimator:
    def __init__(self, mode, enabled_objects=True, workspace=None, object_geometry=None, waypoints=0,
                 *, connected_regions=False):
        if mode != "onboard_vision":
            raise ValueError("Skill inference requires onboard_vision")
        self.enabled_objects = enabled_objects
        self.waypoints = waypoints
        self.connected_regions = connected_regions

    def update(self, obs, *, object_mask=None):
        validate_onboard_observation(obs)
        if not self.enabled_objects:
            return BeliefState(obs.timestamp, {}, {})
        masks = {}
        hsv = cv2.cvtColor(obs.rgb, cv2.COLOR_RGB2HSV)
        masks["object"] = (((hsv[:,:,0] < 12) | (hsv[:,:,0] > 170)) & (hsv[:,:,1] > 150) & (hsv[:,:,2] > 60))
        if object_mask is not None:
            masks["object"] = object_mask
        masks["target"] = ((hsv[:,:,0] > 35) & (hsv[:,:,0] < 85) & (hsv[:,:,1] > 120) & (hsv[:,:,2] > 40))
        for index, (low, high) in enumerate([(85,100),(140,165)][:self.waypoints]):
            masks[f"waypoint_{index+1}"] = ((hsv[:,:,0] >= low) & (hsv[:,:,0] < high)
                                                   & (hsv[:,:,1] > 120) & (hsv[:,:,2] > 40))
        poses = {}
        confidence = {}
        depth = obs.depth if obs.has_calibrated_depth() else None
        for name, mask in masks.items():
            count = int(mask.sum())
            confidence[name] = min(1., count/100.)
            if count >= 15 and depth is not None:
                valid = mask & np.isfinite(depth) & (depth > .05) & (depth < 3)
                if self.connected_regions:
                    _, labels, stats, _ = cv2.connectedComponentsWithStats(valid.astype(np.uint8))
                    regions = stats[1:, cv2.CC_STAT_AREA]
                    if not len(regions) or regions.max() < 15:
                        continue
                    valid = labels == int(np.argmax(regions) + 1)
                    confidence[name] = min(1., float(regions.max()) / 100.)
                y, x = np.nonzero(valid)
                if len(x) < 15:
                    continue
                z = depth[y, x]
                points = np.stack([(x-obs.intrinsics[0,2])*z/obs.intrinsics[0,0],
                                   (y-obs.intrinsics[1,2])*z/obs.intrinsics[1,1], z], axis=1)
                position = np.median(points, axis=0)
                poses[name] = Pose(tuple(position), (1., 0., 0., 0.), "camera_optical",
                                   obs.timestamp, "camera")
        predicates = {"visible(object)": Truth.TRUE if masks["object"].sum() >= 15 else Truth.UNKNOWN,
                      "hand_free(right)": Truth.UNKNOWN, "object_in_region(object,target)": Truth.UNKNOWN}
        for name in ["target", *[f"waypoint_{i+1}" for i in range(self.waypoints)]]:
            predicates[f"visible({name})"]=Truth.TRUE if masks[name].sum()>=15 else Truth.UNKNOWN
            predicates[f"poses_available(object,{name})"]=Truth.TRUE if {"object",name}<=poses.keys() else Truth.UNKNOWN
            atom=f"object_in_region(object,{name})"
            predicates[atom]=Truth.UNKNOWN
        return BeliefState(obs.timestamp, poses, predicates, confidence)
