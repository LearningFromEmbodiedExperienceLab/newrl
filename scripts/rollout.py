"""Collect policy transitions into a NewRL prior archive."""

from dataclasses import dataclass, field

import torch

from newrl.algos.common.prior import record_reward_fields
from newrl.algos.common.replay import ReplayBuffer, compact_observations, rollout_row
from newrl.algos.rollout import learner_reset
from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.projects import load_projects
from newrl.utils.config import main as config_main


@dataclass
class RolloutConfig(PlaybackConfig):
    output: str = "prior.pt"
    steps: int = 1000
    num_envs: int = 4
    # Extra successor fields, as "entity/field", for relabeling the archive into another task.
    physical_fields: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.steps < 1 or self.num_envs < 1:
            raise ValueError("steps and num_envs must be positive")


@config_main(RolloutConfig)
def rollout(cfg: RolloutConfig) -> None:
    extra = tuple(tuple(name.split("/")) for name in cfg.physical_fields)
    env, policy = build_playback(cfg, default_worlds=cfg.num_envs, num_envs=cfg.num_envs, physical_fields=extra)
    if policy is None or cfg.checkpoint is None:
        raise ValueError("Prior collection requires a trained policy checkpoint")

    record_reward_fields(env)
    carry = learner_reset(policy, env.reset())
    replay = None
    with torch.no_grad():
        for _ in range(cfg.steps):
            decision = policy.act(carry.clone(), deterministic=cfg.deterministic)
            memory = env.mdp_state
            if "command" in decision:
                memory = env._write_command(decision["command"], memory)
            # A prior reset restores the state the row's action was chosen in.
            sim, checkpoint_memory = env.snapshot()
            successor = env.step_(decision)["next"]
            row = rollout_row(carry, decision, successor, mdp_state=memory)
            if replay is None:
                replay = ReplayBuffer(
                    cfg.steps, env.num_envs, "cpu", compact=compact_observations(env)
                )
                replay.build(row)
            replay.add_checkpoint(sim, checkpoint_memory)
            replay.add(row)
            # Carry the learner's successor fields too, and zero those it does not reset.
            carry = successor.select(*carry.keys())
            finished = successor["done"].squeeze(-1).nonzero(as_tuple=True)[0]
            if finished.numel():
                reset = learner_reset(policy, env.reset(finished))
                initial = reset.select(*carry.keys(), strict=False)
                for key, value in carry.items():
                    if key not in initial:
                        initial[key] = torch.zeros_like(value)
                carry[finished] = initial[finished]

    if not bool(replay.storage["next", "done"].any()):
        raise ValueError(
            "Prior collection recorded no episode endings. Collect through the task horizon "
            "so returns are complete and online advantages can be computed."
        )
    metadata = replay.save(cfg.output)
    print(f"Saved {metadata['worlds']} worlds and {metadata['steps']} steps to {cfg.output}")


if __name__ == "__main__":
    load_projects()
    rollout()
