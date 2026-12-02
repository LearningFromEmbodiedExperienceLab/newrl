"""Additional terms from the G1HoiObjNew reference preset."""
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch

from newrl.utils.config import runtime_field
from newrl.utils.math import quat_conjugate, quat_mul, quat_rotate, quat_rotate_inverse, quat_to_6d
from .weave_hoi import HOIMDP, POSE, relative

TRACKED = ("(left|right)_(hip_pitch|knee|ankle_roll|shoulder_roll|elbow|wrist_yaw)_link", "torso_link")
JOINTS = "^(?!.*_(intermediate|distal)_joint$).*"
FOOT = "(left|right)_ankle_roll_link"
AUX = (("robot","joint_torque"), ("feet","first_contact"), ("feet","loaded"), ("feet","last_air_time"))


@dataclass(frozen=True)
class BodyGoals:
    count: int = 13
    ids: torch.Tensor | None = runtime_field()
    root: int = runtime_field()
    physical_fields = POSE

    @property
    def shape(self):
        return torch.Size((5*self.count*9,))

    def _initialize(self, scene):
        robot = scene.entities["robot"]
        ids = robot.find_bodies(TRACKED)[0]
        return replace(self, count=len(ids), ids=robot.body_indices.new_tensor(ids), root=robot.find_bodies("pelvis")[0][0])

    def __call__(self,p,s):
        body = p["robot","body_pose_w"]
        anchor = body[...,self.root,:]
        poses = torch.cat((body.index_select(-2,self.ids),s["future_tracked"].flatten(-3,-2)), -2)
        pos = relative(anchor,poses[...,:3])
        rot = quat_to_6d(quat_mul(quat_conjugate(anchor[...,None,3:]),poses[...,3:]))
        return torch.cat((pos,rot),-1).flatten(-2)


@dataclass(frozen=True)
class SurfaceVectors:
    count: int = runtime_field()
    root: int = runtime_field()
    points: torch.Tensor | None = runtime_field()
    physical_fields = POSE

    @property
    def shape(self):
        return torch.Size((3*self.count,))

    def _initialize(self,scene):
        robot = scene.entities["robot"]
        path = Path(__file__).resolve().parents[3]/"data/weave/surface.npy"
        points = torch.as_tensor(np.load(path), dtype=torch.float32, device=robot.body_indices.device)
        return replace(self,count=len(robot.body_names),root=robot.find_bodies("pelvis")[0][0],points=points)

    def __call__(self,p,s):
        body = p["robot","body_pose_w"]
        obj = p["smalltable","body_pose_w"][...,0,:]
        local = relative(obj,body[...,:3])
        # Search in object coordinates; only the selected vector needs gradients.
        with torch.no_grad():
            ids = torch.cat([torch.cdist(chunk,self.points).argmin(-1) for chunk in local.split(8,-2)],-1)
        v = self.points[ids]-local
        rot = quat_mul(quat_conjugate(body[...,self.root,3:]),obj[...,3:])
        return quat_rotate(rot.unsqueeze(-2).expand(*v.shape[:-1],4),v).flatten(-2)


@dataclass(frozen=True)
class ProprioHistory:
    width: int = runtime_field()
    physical_fields = frozenset()
    @property
    def shape(self):
        return torch.Size((self.width,))

    def _initialize(self,scene):
        robot=scene.entities["robot"]
        return replace(self,width=4*(3+2*len(robot.find_joints(JOINTS)[0]))+2*len(robot.joint_names))

    def __call__(self,p,s):
        return torch.cat((s["sensor_history"].flatten(-2),s["actions2"].flatten(-2)),-1)


class ReferenceHOIMDP(HOIMDP):
    def _initialize(self,scene):
        bound = super()._initialize(scene)
        robot=scene.entities["robot"]
        bound.joints = robot.body_indices.new_tensor(robot.find_joints(JOINTS)[0])
        bound.tracked = robot.body_indices.new_tensor(robot.find_bodies(TRACKED)[0])
        bound.root = robot.find_bodies("pelvis")[0][0]
        bound.down = bound.table_poses.new_tensor([0,0,-1])
        n = bound.joints.numel()
        bound.noise_std = bound.table_poses.new_tensor([0.02]*3+[0.05]*n+[0.2]*n)
        bound.channels = torch.arange(3+2*n,device=bound.joints.device)
        return bound

    def _refresh_reference(self,s):
        super()._refresh_reference(s)
        clip=s["motion_id"]
        frames=torch.minimum(self._motion.clip_start[clip]+s["motion_t"]+self.offsets,self._motion.clip_end[clip]-1)
        s["future_tracked"]=self._motion.data["body_pose_w"][frames[...,None],self.tracked]

    @property
    def replay_fields(self):
        return (*super().replay_fields,"sensor_history","actions2")

    def _sample(self,body,q,vel,rng,t):
        gravity=quat_rotate_inverse(body[...,self.root,3:],self.down.expand_as(body[...,self.root,:3]))
        values=torch.cat((gravity,q.index_select(-1,self.joints),vel.index_select(-1,self.joints)),-1)
        # Indexed Gaussian noise reproduces the sample for branched/replayed states.
        h=(rng+104729*t+7919*self.channels)&0x7fffffff
        h=((h^(h>>16))*73244475)&0x7fffffff
        h=((h^(h>>16))*73244475)&0x7fffffff
        uniform=((h^(h>>16)).float()/2147483648).clamp(1e-6,1-1e-6)
        return values+1.41421356237*torch.erfinv(2*uniform-1)*self.noise_std

    def initial_state(self,num_envs,action_dim,device):
        s=super().initial_state(num_envs,action_dim,device)
        s["sensor_history"]=self.table_poses.new_zeros(num_envs,4,self.channels.numel())
        s["actions2"]=self.table_poses.new_zeros(num_envs,2,action_dim)
        return s

    def reset(self,state,ids):
        s,poses=super().reset(state,ids)
        ref=s["reference"][ids]
        sample=self._sample(ref["body_pose_w"],ref["joint_pos"],ref["joint_vel"],s["reset_rng"][ids],s["episode_step"][ids])
        s["sensor_history"][ids]=sample.unsqueeze(-2).expand(*sample.shape[:-1],4,sample.shape[-1])
        s["actions2"][ids]=0
        return s,poses

    def _advance_task_state(self,p,s):
        extra=super()._advance_task_state(p,s)
        sample=self._sample(p["robot","body_pose_w"],p["robot","joint_pos"],p["robot","joint_vel"],s["reset_rng"],s["episode_step"])
        s["sensor_history"]=torch.cat((s["sensor_history"][...,1:,:],sample.unsqueeze(-2)),-2)
        s["actions2"]=torch.stack((s["actions2"][...,-1,:],s["previous_action"]),-2)
        return extra


@dataclass(frozen=True)
class Regularizer:
    kind: str
    weight: float
    ids: torch.Tensor | None = runtime_field()

    @property
    def range(self):
        return -float("inf"),0.

    @property
    def physical_fields(self):
        return {"step":{("feet","first_contact"),("robot","body_pose_w")},
                "air":{("feet","first_contact"),("feet","last_air_time")},
                "slide":{("feet","loaded"),("robot","body_twist_w")},
                "action2":set()}[self.kind]

    def _initialize(self,scene):
        robot=scene.entities["robot"]
        return replace(self,ids=robot.body_indices.new_tensor(robot.find_bodies(FOOT)[0]))

    def __call__(self,p,s):
        if self.kind=="action2":
            x=s["action"]-2*s["actions2"][...,-1,:]+s["actions2"][...,-2,:]
            return -self.weight*x.square().sum(-1,True)
        if self.kind=="step":
            a=p["robot","body_pose_w"].index_select(-2,self.ids)[...,:2]
            b=s["reference","body_pose_w"].index_select(-2,self.ids)[...,:2]
            cost=(a-b).square().sum(-1)*p["feet","first_contact"]
        elif self.kind=="air":
            cost=(0.8-p["feet","last_air_time"]).clamp_min(0)*p["feet","first_contact"]
        else:
            speed=p["robot","body_twist_w"].index_select(-2,self.ids)[...,:3].norm(dim=-1)
            cost=speed*p["feet","loaded"]
        return -self.weight*cost.sum(-1,True)
