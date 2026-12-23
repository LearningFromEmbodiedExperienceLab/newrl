"""Run a short static-terrain and body-mounted camera check."""

import sys
from pathlib import Path

import torch
from tensordict import TensorDict

from newrl.collision import NewrlCollisionConfig
from newrl.core.env import StatefulEnvironment
from newrl.sensors import OptixCameraConfig
from newrl.tasks.locomotion.configs import SpotLocoFlat
from newrl.terrains import MeshTerrainConfig

root = Path(sys.argv[1])
cfg = SpotLocoFlat()
cfg.num_envs = 4
cfg.terrain = MeshTerrainConfig(
    source=root.parent / "collision.ply",
    spawn_locations=((23.0, 0.0, 0.0), (28.0, 0.0, 0.0))
    if root.parent.name == "chapel"
    else ((38.0, 0.0, 0.0), (96.0, -2.0, 0.0)),
)
cfg.collision = NewrlCollisionConfig()
cfg.sensors["campus"] = OptixCameraConfig(
    body="base_link", surface=str(root / "optix/surface.npz"), outputs=("rgb", "depth"), width=160, height=120
)
cfg.output_physical_fields += (("campus", "rgb"), ("campus", "depth"), ("campus", "frame_index"))
env = StatefulEnvironment(cfg)
env.reset()
for i in range(10):
    step = TensorDict({"action": torch.zeros((4, env.action_dim), device=env.device)}, batch_size=[4])
    env.step_(step)
    frame = step["next", "physical_state", "campus"]
    assert frame["rgb"].any() and torch.isfinite(frame["depth"]).all() and frame["depth"].any()
    assert (frame["frame_index"] == i + 2).all() and not step["next", "done"].any()
print("Passed ten camera steps in four worlds")
