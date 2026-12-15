"""Built-in NewRL commands."""

from typing import TYPE_CHECKING
"""Shared environment configuration for the training and playback commands."""

from dataclasses import replace

if TYPE_CHECKING:
    from newrl.core.learners import LearnerConfig
    from newrl.core.configs import EnvironmentConfig


def with_used_observations(
    task: "EnvironmentConfig",
    algo: "LearnerConfig | None",
) -> "EnvironmentConfig":
    """Select learner inputs on a copy of the task so checkpoints keep all groups."""
    default_keys = () if algo is None else None
    policy_keys = getattr(algo, "policy_obs_keys", default_keys)
    critic_keys = getattr(algo, "critic_obs_keys", default_keys)
    if policy_keys is None or critic_keys is None:
        return task
    # Spatial groups are declared by encoder mappings or explicit learner inputs.
    extero_keys = (*getattr(algo, "policy_extero_keys", ()), *getattr(algo, "critic_extero_keys", ()))
    # Groups a learner reads outside its actor and critic, such as the inputs and
    # supervision targets of an auxiliary module.
    extra_keys = getattr(algo, "extra_obs_keys", ())
    encoders = (*getattr(algo, "policy_encoders", ()), *getattr(algo, "critic_encoders", ()))
    used = set(encoders) | set(policy_keys) | set(critic_keys) | set(extero_keys) | set(extra_keys)
    observations = {
        name: group for name, group in task.mdp.observations.items() if name in used
    }
    return replace(task, mdp=replace(task.mdp, observations=observations))
