"""Weave human-object interaction task terms and reference memory."""

from dataclasses import dataclass, replace
from pathlib import Path

import newton
import numpy as np
import torch
import trimesh
import warp as wp
import yaml

from newrl.commands.weave_playback import WeavePlaybackMDP
from newrl.utils.config import runtime_field
from newrl.utils.math import quat_mul, quat_conjugate, quat_rotate_inverse, quat_to_6d

FINGERS = "[LR]_(thumb_(intermediate|distal)|(index|middle|ring|pinky)_intermediate)"
UPPER = "(left|right)_(shoulder_roll|elbow|wrist_yaw)_link"
POSE = frozenset({("robot", "body_pose_w"), ("smalltable", "body_pose_w")})
CONTACT = frozenset({("hands", "force_w"), ("hands", "contact_seen")})


@dataclass(frozen=True)
class DynamicTable:
    def build(self):
        b = newton.ModelBuilder()
        body = b.add_link(label="smalltable")
        root = b.add_joint_free(body, label="root")
        mesh = trimesh.load_mesh(Path(__file__).resolve().parents[3] / "data/weave/smalltable.obj", process=False)
        b.add_shape_mesh(body, mesh=newton.Mesh(mesh.vertices, mesh.faces.flatten()),
                         cfg=b.ShapeConfig(density=0, has_shape_collision=False, has_particle_collision=False))
        # Decompose the tabletop and four legs. A single convex hull blocks the grasp space.
        vertices = mesh.vertices
        bottom, joint, top = vertices[:, 2].min(), vertices[vertices[:, 2]<-0.02,2].max(), vertices[:, 2].max()
        def box(lo, hi):
            half = (hi-lo)/2
            b.add_shape_box(body, xform=wp.transform((hi+lo)/2, wp.quat_identity()),
                            hx=half[0], hy=half[1], hz=half[2], cfg=b.ShapeConfig(is_visible=False, density=5.0, mu=1.0))
        box(np.r_[vertices[:, :2].min(0), joint], np.r_[vertices[:, :2].max(0), top])
        for x in (-1,1):
            for y in (-1,1):
                foot = vertices[(vertices[:,2]==bottom) & (x*vertices[:,0]>0) & (y*vertices[:,1]>0)]
                box(foot.min(0), np.r_[foot[:,:2].max(0), joint])
        b.add_articulation([root])
        return b


def relative(obj, points):
    return quat_rotate_inverse(obj[..., None, 3:].expand(*points.shape[:-1],4), points-obj[...,None,:3])


def angle(a,b):
    q = quat_mul(quat_conjugate(a), b)
    return 2*torch.atan2(q[...,:3].norm(dim=-1, keepdim=True), q[...,3:].abs())


@dataclass(frozen=True)
class ObjectCommand:
    root: int = 0
    physical_fields = POSE
    shape = torch.Size([45])

    def _initialize(self, scene):
        return replace(self, root=scene.entities["robot"].find_bodies("pelvis")[0][0])

    def __call__(self,p,s):
        base = p["robot","body_pose_w"][...,self.root,:]
        poses = torch.cat((p["smalltable","body_pose_w"],s["future_object"]),-2)
        return torch.cat((relative(base,poses[...,:3]),
                          quat_to_6d(quat_mul(quat_conjugate(base[...,None,3:]),poses[...,3:]))),-1).flatten(-2)


@dataclass(frozen=True)
class ObjectReward:
    kind: str
    weight: float
    indices: torch.Tensor | None = runtime_field()

    @property
    def range(self):
        return 0., self.weight

    @property
    def physical_fields(self):
        return CONTACT if self.kind=="contact" else POSE

    def _initialize(self,scene):
        if self.kind != "hand":
            return self
        robot = scene.entities["robot"]
        ids, _ = robot.find_bodies(FINGERS)
        return replace(self, indices=torch.tensor(ids, dtype=torch.long, device=robot.body_indices.device))

    def __call__(self,p,s):
        if self.kind=="contact":
            strength = (p["hands","force_w"].norm(dim=-1)/5).clamp(0,1)
            label = s["contact_label"]
            mask = label!=0
            score = (1-((label>0).float()-strength).abs())*mask
            return self.weight*score.sum(-1,True)/mask.sum(-1,True).clamp_min(1)
        obj = p["smalltable","body_pose_w"][...,0,:]
        ref = s["object_reference"]
        if self.kind=="position":
            err = (obj[...,:3]-ref[...,:3]).square().sum(-1,True)/0.3**2
        elif self.kind=="orientation":
            err = angle(obj[...,3:],ref[...,3:]).square()/0.4**2
        elif self.kind=="goal":
            goal = s["object_goal"]
            return self.weight*((obj[...,:3]-goal[...,:3]).norm(dim=-1,keepdim=True)<=0.15)*(angle(obj[...,3:],goal[...,3:])<=0.4)
        else:
            real = relative(obj,p["robot","body_pose_w"].index_select(-2, self.indices)[..., :3])
            target = relative(ref,s["reference","body_pose_w"].index_select(-2, self.indices)[..., :3])
            err = (real-target).square().sum(-1).mean(-1,True)/0.1**2
        return self.weight*torch.exp(-err)


@dataclass(frozen=True)
class HOIEnd:
    kind: str
    indices: torch.Tensor | None = runtime_field()
    physical_fields = POSE

    def _initialize(self,scene):
        pattern = UPPER if self.kind=="upper" else "pelvis"
        if self.kind == "contact":
            return self
        robot = scene.entities["robot"]
        ids, _ = robot.find_bodies(pattern)
        return replace(self, indices=torch.tensor(ids, dtype=torch.long, device=robot.body_indices.device))

    def __call__(self,p,s):
        if self.kind=="contact":
            return s["lost_contact"]>=10
        a = p["robot","body_pose_w"].index_select(-2, self.indices)
        b = s["reference","body_pose_w"].index_select(-2, self.indices)
        if self.kind=="tilt":
            dz = 2*((a[...,0,3:5].square()-b[...,0,3:5].square()).sum(-1,True)).abs()
            bad = dz>0.8
        else:
            bad = ((a[...,:3]-b[...,:3]).norm(dim=-1)>(0.4 if self.kind=="upper" else 0.25)).any(-1,True)
        return bad & (s["episode_step"]>50)


class HOIMDP(WeavePlaybackMDP):
    random_start_frame = False
    playback_objects = frozenset()

    def _initialize(self,scene):
        bound = super()._initialize(scene)
        device = bound.table_poses.device
        with Path(self.dataset).with_name("meta.yaml").open() as stream:
            names = yaml.safe_load(stream)["body_names"]
        _, fingers = scene.entities["robot"].find_bodies(FINGERS)
        ids = [names.index(name.rsplit("/",1)[-1]) for name in fingers]
        with np.load(self.dataset, allow_pickle=False) as data:
            bound.labels = torch.as_tensor(data["contact_label"][:,ids], device=device)
            bound.twists = torch.as_tensor(np.concatenate((data["object_lin_vel_w"],data["object_ang_vel_w"]),-1),device=device)
        bound.offsets = torch.tensor([1,2,4,8],device=device)
        return bound

    @property
    def replay_fields(self):
        return (*super().replay_fields,"lost_contact")

    def initial_state(self,*args):
        s = super().initial_state(*args)
        s["lost_contact"] = torch.zeros_like(s["motion_t"])
        return s

    def _refresh_reference(self,s):
        super()._refresh_reference(s)
        ids = s["motion_id"].squeeze(-1)
        frame = self._motion.clip_start[ids]+s["motion_t"].squeeze(-1)
        end = self._motion.clip_end[ids]-1
        s["future_object"] = self.table_poses[torch.minimum(frame[...,None]+self.offsets,end[...,None])]
        s["object_goal"] = self.table_poses[end]
        s["contact_label"] = self.labels[frame]

    def reset(self,state,ids):
        s,poses = super().reset(state,ids)
        frame = self._motion.clip_start[s["motion_id"][ids]]+s["motion_t"][ids]
        poses["smalltable"]["root_twist"] = self.twists[frame.squeeze(-1)]
        s["lost_contact"][ids] = 0
        return s,poses

    def _advance_task_state(self,p,s):
        extra = super()._advance_task_state(p,s)
        seen = (p["hands","force_w"].norm(dim=-1)>1) | p["hands","contact_seen"].bool()
        lost = (s["contact_label"]>0).any(-1,True) & ~seen.any(-1,True)
        s["lost_contact"] = (s["lost_contact"]+1)*lost
        return extra
