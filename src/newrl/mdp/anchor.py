"""Gravity-aligned anchor frame carried in MDP state.

An anchoring MDP periodically fixes a frame at the root's current position and
heading and keeps it until the next re-anchor. It stores that frame in
``mdp_state["anchor_pose"]`` as ``[*batch, 4]``: world position ``x, y, z`` and
yaw. Roll and pitch are left out because gravity already makes them
observable.

Terms built with ``frame="anchor"`` express world quantities in this frame. A
frame attached to the robot's own past pose keeps them invariant to global yaw
and planar translation, like the body and yaw frames. Unlike those frames, it
does not move with the robot between re-anchors, so world-fixed quantities
stay constant in it.
"""

import torch
from tensordict import TensorDict

from newrl.utils.math import yaw_rotate

ANCHOR_POSE = "anchor_pose"


def anchor_pose(mdp_state: TensorDict) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the anchor position ``[*batch, 3]`` and yaw ``[*batch]``."""
    if ANCHOR_POSE not in mdp_state.keys():
        raise KeyError(
            f"frame='anchor' needs an MDP that provides mdp_state[{ANCHOR_POSE!r}]"
        )
    pose = mdp_state[ANCHOR_POSE]
    return pose[..., :3], pose[..., 3]


def vectors_to_anchor(vectors: torch.Tensor, mdp_state: TensorDict) -> torch.Tensor:
    """Rotate world vectors ``[*batch, n, 3]`` into the anchor frame."""
    _, yaw = anchor_pose(mdp_state)
    return yaw_rotate(-yaw.unsqueeze(-1).expand(vectors.shape[:-1]), vectors)


def points_to_anchor(points: torch.Tensor, mdp_state: TensorDict) -> torch.Tensor:
    """Express world points ``[*batch, n, 3]`` relative to the anchor frame."""
    position, _ = anchor_pose(mdp_state)
    return vectors_to_anchor(points - position.unsqueeze(-2), mdp_state)
