"""Humanoid reference-motion tracking presets."""

from dataclasses import replace

from newrl.assets.robots import assetx_g1, legged_foot_contact
from newrl.collision import MujocoCollisionConfig
from newrl.configs import EnvironmentConfig
from newrl.mdp.base import ObservationGroup, RewardGroup
from newrl.mdp.episode_ends import ClipEnd, Timeout, TrackingDeviation
from newrl.mdp.motion_tracking import MotionTrackingMDP
from newrl.mdp.observations import BodyAngularVelocity, BodyHeight, BodyLinearVelocity, ProjectedGravity, ReferenceMotion, previous_action
from newrl.mdp.rewards import ActionRate, JointLimit, TrackBodyMotion
from newrl.solver_adapters import MujocoSimConfig
from newrl.utils.config import cs
from .common import g1_actions, joint_observation


def G1LAFAN1Tracking(*, history: int = 1) -> EnvironmentConfig:
    """50 Hz G1 tracking of the official retargeted LAFAN1 library."""
    bodies = (
        "pelvis", "torso_link",
        "(left|right)_hip_roll_link",
        "(left|right)_knee_link",
        "(left|right)_ankle_roll_link",
        "(left|right)_shoulder_roll_link",
        "(left|right)_elbow_link",
        "(left|right)_wrist_yaw_link",
    )
    mdp = MotionTrackingMDP(
        actions=g1_actions(),
        observations={
            "proprio": ObservationGroup(
                {
                    "joint_pos": joint_observation("joint_pos", history),
                    "joint_vel": joint_observation("joint_vel", history),
                    "projected_gravity": ProjectedGravity("robot", "pelvis"),
                    "previous_action": previous_action,
                    "root_ang_vel_b": BodyAngularVelocity("robot", "pelvis", frame="body"),
                }
            ),
            "privileged": ObservationGroup(
                {
                    "root_lin_vel_b": BodyLinearVelocity("robot", "pelvis", frame="body"),
                    "root_height": BodyHeight("robot", "pelvis"),
                }
            ),
            "command": ObservationGroup({"reference": ReferenceMotion()}),
        },
        rewards={
            "tracking": RewardGroup({
                "body_pos": TrackBodyMotion(1.0, 0.3, "position", body_names=bodies, anchor_body="pelvis"),
                "body_ori": TrackBodyMotion(1.0, 0.4, "orientation", body_names=bodies, anchor_body="pelvis"),
                "body_lin_vel": TrackBodyMotion(1.0, 1.0, "linear_velocity", body_names=bodies),
                "body_ang_vel": TrackBodyMotion(1.0, 3.14, "angular_velocity", body_names=bodies),
                "root_pos": TrackBodyMotion(0.5, 0.3, body_names="pelvis"),
                "root_ori": TrackBodyMotion(0.5, 0.4, "orientation", body_names="pelvis"),
                "action_rate": ActionRate(0.05),
                "joint_limit": JointLimit(2.0),
            }),
        },
        terminations={
            "height": TrackingDeviation(BodyHeight("robot", "pelvis")),
            "tilt": TrackingDeviation(BodyHeight("robot", "pelvis"), "tilt", 0.8),
        },
        truncations={"timeout": Timeout(1000), "clip_end": ClipEnd()},
    )
    return EnvironmentConfig(
        name="G1LAFAN1Tracking", num_envs=4096, robots={"robot": _g1_lafan1},
        mdp=mdp, compile_mdp=True, solver=MujocoSimConfig(), collision=MujocoCollisionConfig(),
    )


def _g1_lafan1():
    """Get-up motions need sliding friction on non-foot bodies (condim 3), not frictionless 1."""
    return replace(assetx_g1(), **legged_foot_contact(r".*_ankle_roll_link", body_condim=3))


cs.store("G1LAFAN1Tracking", G1LAFAN1Tracking, group="task", factory=True)
