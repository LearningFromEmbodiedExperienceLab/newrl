"""Shared proprioceptive terms and G1 action scales."""

from newrl.assets.robots.g1 import g1_actuators
from newrl.mdp.actions import ActionConfig, JointPosition
from newrl.mdp.base import ObservationGroup
from newrl.mdp.observations import (
    BodyAngularVelocity, BodyHeight, BodyLinearVelocity, History,
    JointPosition as JointPositionObservation,
    JointVelocity as JointVelocityObservation,
    ProjectedGravity, previous_action,
)


def g1_actions() -> dict[str, ActionConfig]:
    scales = {
        pattern: 0.25 * group.effort_limit / group.stiffness
        for group in g1_actuators()
        for pattern in group.joint_names
    }
    return {"position": JointPosition(scale=scales)}


def joint_observation(field: str, history: int, noise_std: float = 0.0):
    if isinstance(history, bool) or not isinstance(history, int) or history < 1:
        raise ValueError("Task history must be a positive integer")
    reader = {"joint_pos": JointPositionObservation, "joint_vel": JointVelocityObservation}[field]
    term = reader("robot", noise_std=noise_std)
    return term if history == 1 else History(term, steps=history)


def proprioception(base: str, history: int, *, position_noise: float = 0.0, velocity_noise: float = 0.0) -> ObservationGroup:
    return ObservationGroup({
        "joint_pos": joint_observation("joint_pos", history, position_noise),
        "joint_vel": joint_observation("joint_vel", history, velocity_noise),
        "projected_gravity": ProjectedGravity("robot", base),
        "previous_action": previous_action,
        "root_ang_vel_b": BodyAngularVelocity("robot", base, frame="body"),
    })


def base_privileged(base: str) -> dict:
    return {
        "root_lin_vel_b": BodyLinearVelocity("robot", base, frame="body"),
        "root_height": BodyHeight("robot", base),
    }
