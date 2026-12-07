"""Collect policy transitions into a NewRL prior archive."""

from dataclasses import dataclass
from pathlib import Path

import torch
from tensordict import TensorDict

from newrl.commands.playback import PlaybackConfig, build_playback
from newrl.projects import load_projects
from newrl.utils.config import main as config_main


@dataclass
class RolloutConfig(PlaybackConfig):
    output: str = "prior.pt"
    steps: int = 1000
    num_envs: int = 4

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.steps < 1 or self.num_envs < 1:
            raise ValueError("steps and num_envs must be positive")


@config_main(RolloutConfig)
def rollout(cfg: RolloutConfig) -> None:
    env, policy = build_playback(cfg, default_worlds=cfg.num_envs, num_envs=cfg.num_envs)
    if policy is None or cfg.checkpoint is None:
        raise ValueError("Prior collection requires a trained policy checkpoint")

    carry = env.reset()
    rows = []
    with torch.no_grad():
        for _ in range(cfg.steps):
            decision = policy.act(carry.clone(), deterministic=cfg.deterministic)
            successor = env.step_(decision)["next"]
            rows.append(TensorDict({
                "observation": carry["observation"],
                "mdp_state": carry["mdp_state"].select("episode_step"),
                "action": decision["action"],
                "next": successor.select("observation", "reward", "terminated", "truncated", "done"),
            }, batch_size=[env.num_envs]).to("cpu"))
            carry = successor.select("observation", "mdp_state")
            finished = successor["done"].squeeze(-1).nonzero(as_tuple=True)[0]
            if finished.numel():
                reset = env.reset(finished)
                carry[finished] = reset.select(*carry.keys())[finished]

    destination = Path(cfg.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"version": 1, "transitions": torch.stack(rows, dim=1).to_dict()}, destination)
    print(f"Saved {env.num_envs} worlds and {cfg.steps} steps to {destination}")


if __name__ == "__main__":
    load_projects()
    rollout()
