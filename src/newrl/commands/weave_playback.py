"""Smalltable scene and reference used by Weave playback."""

from dataclasses import fields
from pathlib import Path

import newton
import numpy as np
import torch
import trimesh
from tensordict import TensorDict

from newrl.mdp.motion_tracking import MotionTrackingMDP
from newrl.visualizations.markers import RobotGhost


class Smalltable:
    def build(self):
        path = Path(__file__).resolve().parents[3] / "data/weave/smalltable.obj"
        mesh = trimesh.load_mesh(path, process=False)
        b = newton.ModelBuilder()
        body = b.add_link(label="smalltable", is_kinematic=True)
        root = b.add_joint_free(body, label="root")
        b.add_shape_mesh(body, mesh=newton.Mesh(mesh.vertices, mesh.faces.flatten()),
                         cfg=b.ShapeConfig(has_shape_collision=False, has_particle_collision=False))
        b.add_articulation([root])
        return b


class SmalltableGhost:
    physical_fields = frozenset()
    mdp_fields = ("object_reference",)
    markers = (RobotGhost("Reference smalltable", "smalltable"),)

    def _initialize(self, scene):
        return self

    def sample(self, physical_state, mdp_state):
        return {"Reference smalltable": mdp_state["object_reference"].unsqueeze(-2)}


class WeavePlaybackMDP(MotionTrackingMDP):
    playback_objects = frozenset({"smalltable"})

    @classmethod
    def from_tracking(cls, mdp):
        return cls(**{f.name: getattr(mdp, f.name) for f in fields(mdp) if f.init})

    def _initialize(self, scene):
        bound = super()._initialize(scene)
        with np.load(self.dataset, allow_pickle=False) as archive:
            pos, quat = archive["object_pos_w"], archive["object_quat_w"]
            count = len(bound._motion.data)
            if pos.shape != (count, 3) or quat.shape != (count, 4):
                raise ValueError("Expected one smalltable pose per motion frame")
            poses = np.concatenate((pos, quat[:, [1, 2, 3, 0]]), axis=-1)
            bound.table_poses = torch.as_tensor(poses, device=bound._motion.clip_start.device)
        return bound

    def _refresh_reference(self, state):
        super()._refresh_reference(state)
        frame = self._motion.clip_start[state["motion_id"]] + state["motion_t"]
        state["object_reference"] = self.table_poses[frame.squeeze(-1)]

    def reset(self, mdp_state, ids):
        state, poses = super().reset(mdp_state, ids)
        pose = state["object_reference"][ids]
        poses["smalltable"] = TensorDict({"root_pose": pose}, batch_size=pose.shape[:-1])
        return state, poses

    def visualizations(self):
        return (*super().visualizations(), SmalltableGhost())
