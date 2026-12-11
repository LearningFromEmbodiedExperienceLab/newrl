"""Collect policy transitions into a NewRL prior archive."""

from dataclasses import dataclass

import torch

from newrl.algos.common.replay import ReplayBuffer, compact_observations, rollout_row
from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.projects import load_projects
from newrl.utils.config import main as config_main


@dataclass
class RolloutConfig(PlaybackConfig):
    output: str = "prior.pt"
    steps: int = 1000
    num_envs: int = 4

    def __post_init__(self) -> None:
        if self.steps < 1 or self.num_envs < 1:
            raise ValueError("steps and num_envs must be positive")


@config_main(RolloutConfig)
def rollout(cfg: RolloutConfig) -> None:
    env, policy = build_playback(cfg, default_worlds=cfg.num_envs, num_envs=cfg.num_envs)
    if policy is None or cfg.checkpoint is None:
        raise ValueError("Prior collection requires a trained policy checkpoint")

    carry = env.reset()
    replay = None
    with torch.no_grad():
        for _ in range(cfg.steps):
            decision = policy.act(carry.clone(), deterministic=cfg.deterministic)
            successor = env.step_(decision)["next"]
            row = rollout_row(carry, decision, successor)
            if replay is None:
                replay = ReplayBuffer(
                    cfg.steps, env.num_envs, "cpu", compact=compact_observations(env)
                )
                replay.build(row)
            replay.add(row)
            carry = successor.select("observation", "mdp_state")
            finished = successor["done"].squeeze(-1).nonzero(as_tuple=True)[0]
            if finished.numel():
                reset = env.reset(finished)
                carry[finished] = reset.select(*carry.keys())[finished]

    metadata = replay.save(cfg.output)
    print(f"Saved {metadata['worlds']} worlds and {metadata['steps']} steps to {cfg.output}")


if __name__ == "__main__":
    load_projects()
    rollout()
