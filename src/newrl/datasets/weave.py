"""Robot-only Weave references; object/contact arrays are never read."""

from pathlib import Path
from collections.abc import Sequence
from typing import TYPE_CHECKING
import newton
import numpy as np
import torch
import warp as wp
import yaml
from tensordict import TensorDict

from .lafan1 import FIELDS

if TYPE_CHECKING:
    from newrl.scene import Scene


class WeaveDataset:
    def __init__(self, path: str | Path, *, fps: float = 50.0, device: str | torch.device = "cpu"):
        self.path = Path(path).expanduser()
        with self.path.with_name("meta.yaml").open() as stream:
            meta = yaml.safe_load(stream)
        self.joint_names = tuple(meta["joint_names"])
        self.body_names = tuple(meta["body_names"])
        for names in (self.joint_names, self.body_names):
            if not names or len(set(names)) != len(names):
                raise ValueError("Motion names must be nonempty and unique")
        root = self.body_names.index("pelvis")
        with np.load(self.path, allow_pickle=False) as source:
            self.fps = float(source["fps"].reshape(-1)[0])
            if not np.isfinite(self.fps) or self.fps <= 0 or not np.isclose(self.fps, fps):
                raise ValueError(f"Weave fps {self.fps} does not match control rate {fps}")
            lengths = source["motion_lengths"]
            if lengths.ndim != 1 or lengths.dtype.kind not in "iu" or not len(lengths) or np.any(lengths < 2):
                raise ValueError("Invalid motion_lengths")
            count = int(lengths.sum())
            arrays = {}
            for key, shape in (("joint_pos", (len(self.joint_names),)), ("joint_vel", (len(self.joint_names),)),
                               ("body_pos_w", (len(self.body_names), 3)), ("body_quat_w", (len(self.body_names), 4)),
                               ("body_lin_vel_w", (len(self.body_names), 3)), ("body_ang_vel_w", (len(self.body_names), 3))):
                value = source[key]
                if value.shape != (count, *shape) or not np.isfinite(value).all():
                    raise ValueError(f"Invalid Weave field {key}")
                arrays[key] = torch.tensor(value, dtype=torch.float32, device=device)
            # Source uses IsaacLab wxyz; NewRL uses xyzw.
            quat = arrays["body_quat_w"][..., [1, 2, 3, 0]]
            if not torch.allclose(quat.norm(dim=-1), torch.ones_like(quat[..., 0]), atol=1e-4):
                raise ValueError("Weave requires unit body quaternions")
            pose = torch.cat((arrays["body_pos_w"], quat), -1)
            twist = torch.cat((arrays["body_lin_vel_w"], arrays["body_ang_vel_w"]), -1)
            self.data = TensorDict(dict(root_pose=pose[:, root], root_twist=twist[:, root],
                                       joint_pos=arrays["joint_pos"], joint_vel=arrays["joint_vel"],
                                       body_pose_w=pose, body_twist_w=twist), [count], device=device)
            ends = np.cumsum(lengths)
            self.clip_start = torch.tensor(np.r_[0, ends[:-1]], device=device, dtype=torch.long)
            self.clip_end = torch.tensor(ends, device=device, dtype=torch.long)
            self.num_clips = len(lengths)
            self.clip_names = tuple(source["motion_names"].tolist())
            if len(self.clip_names) != self.num_clips or len(set(self.clip_names)) != self.num_clips:
                raise ValueError("Motion names must be unique and match motion_lengths")

    def get_slice(self, motion_id: torch.Tensor, motion_t: torch.Tensor,
                  offsets: torch.Tensor, fields: Sequence[str] = FIELDS) -> TensorDict:
        start = self.clip_start[motion_id]
        index = start[..., None] + motion_t[..., None] + offsets
        index = torch.maximum(start[..., None], torch.minimum(index, self.clip_end[motion_id][..., None] - 1))
        return self.data.select(*fields)[index]

    def complete_bodies(self, scene: "Scene", entity: str) -> None:
        """Reconstruct asset-only fixed links (head, hand bases, decorative links)."""
        from newrl.utils.math import quat_rotate, quat_mul, quat_conjugate
        robot = scene.entities[entity]
        names = [n.rsplit("/", 1)[-1] for n in robot.body_names]
        missing = [i for i, n in enumerate(names) if n not in self.body_names]
        ids = robot.body_indices[0].tolist()
        children = wp.to_torch(scene.model.joint_child).tolist()
        kinds = wp.to_torch(scene.model.joint_type).tolist()
        for i in missing:
            if kinds[children.index(ids[i])] != newton.JointType.FIXED:
                raise ValueError(f"Motion lacks articulated body {names[i]}")
        parents = wp.to_torch(scene.model.joint_parent).tolist()
        xp = wp.to_torch(scene.model.joint_X_p)
        xc = wp.to_torch(scene.model.joint_X_c)
        poses = dict(zip(self.body_names, self.data["body_pose_w"].unbind(1)))
        twists = dict(zip(self.body_names, self.data["body_twist_w"].unbind(1)))
        pending = list(missing)
        while pending:
            ready = []
            for i in pending:
                joint = children.index(ids[i])
                parent = parents[joint]
                if parent not in ids or names[ids.index(parent)] not in poses:
                    continue
                parent_name = names[ids.index(parent)]
                pose, twist = poses[parent_name], twists[parent_name]
                rotation = quat_mul(xp[joint, 3:], quat_conjugate(xc[joint, 3:]))
                translation = xp[joint, :3] - quat_rotate(rotation, xc[joint, :3])
                offset = quat_rotate(pose[..., 3:], translation.expand_as(pose[..., :3]))
                poses[names[i]] = torch.cat((pose[..., :3] + offset,
                                            quat_mul(pose[..., 3:], rotation.expand_as(pose[..., 3:]))), -1)
                twists[names[i]] = torch.cat((twist[..., :3] + torch.linalg.cross(twist[..., 3:], offset),
                                             twist[..., 3:]), -1)
                ready.append(i)
            if not ready:
                raise ValueError("Missing fixed bodies have no reference parent")
            pending = [i for i in pending if i not in ready]
        self.body_names += tuple(names[i] for i in missing)
        self.data["body_pose_w"] = torch.stack([poses[n] for n in self.body_names], 1)
        self.data["body_twist_w"] = torch.stack([twists[n] for n in self.body_names], 1)
