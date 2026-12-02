"""Joint robot, rigid object and finger contact dynamics for Weave HOI."""
import torch
from torch import nn
from newrl.utils.math import quat_conjugate, quat_mul, quat_rotate_inverse, quat_to_6d

HOI_FIELDS = (("smalltable","body_pose_w"), ("smalltable","body_twist_w"),
              ("hands","force_w"), ("hands","contact_seen"))


class HOICoordinates(nn.Module):
    def __init__(self, robot, scene):
        super().__init__()
        self.robot = robot
        self.hand_count = scene.sensors["hands"].body_ids.shape[-1]
        self.physical_fields = robot.physical_fields.union(HOI_FIELDS)
        self.feature_dim = robot.feature_dim + 15 + 4*self.hand_count
        self.prediction_dim = robot.prediction_dim + 12 + 4*self.hand_count

    def encode(self,p):
        s = self.robot.encode(p)
        s["object_pose"] = p["smalltable","body_pose_w"][...,0,:].clone()
        s["object_twist"] = p["smalltable","body_twist_w"][...,0,:].clone()
        s["hand_force"] = torch.asinh(p["hands","force_w"]/5).flatten(-2)
        s["contact_seen"] = p["hands","contact_seen"].float()
        return s

    def decode(self,s):
        p = self.robot.decode(s)
        p["smalltable","body_pose_w"] = s["object_pose"].unsqueeze(-2)
        p["smalltable","body_twist_w"] = s["object_twist"].unsqueeze(-2)
        p["hands","force_w"] = 5*s["hand_force"].unflatten(-1,(self.hand_count,3)).clamp(-12,12).sinh()
        p["hands","contact_seen"] = s["contact_seen"]>0.5
        return p

    def features(self,s):
        root,q = s["root_pose"],s["root_pose"][...,3:]
        pose,twist = s["object_pose"],s["object_twist"]
        return torch.cat((self.robot.features(s),quat_rotate_inverse(q,pose[...,:3]-root[...,:3]),
                          quat_to_6d(quat_mul(quat_conjugate(q),pose[...,3:])),
                          quat_rotate_inverse(q,twist[...,:3]),quat_rotate_inverse(q,twist[...,3:]),
                          s["hand_force"],s["contact_seen"]),-1)

    def apply_prediction(self,s,pred):
        robot,delta,force,event = pred.split((self.robot.prediction_dim,12,3*self.hand_count,self.hand_count),-1)
        result = self.robot.apply_prediction(s,robot)
        pose,twist = self.robot._pose_step(s["object_pose"],s["object_twist"],delta,s["root_pose"][...,3:])
        result["object_pose"],result["object_twist"] = pose,twist
        result["hand_force"],result["contact_seen"] = force,event
        return result

    def compute_loss(self,s,target,valid):
        target = target.detach()
        parts = self.robot._pose_errors(s["object_pose"],s["object_twist"],target["object_pose"],target["object_twist"])
        loss = sum((v/scale).square().mean(-1,True) for v,scale in zip(parts,(0.25,0.5,1.,3.14)))
        loss = loss + (s["hand_force"]-target["hand_force"]).square().mean(-1,True)
        loss = loss + (s["contact_seen"]-target["contact_seen"]).square().mean(-1,True)
        return self.robot.compute_loss(s,target,valid)+(loss*valid).sum()/valid.sum().clamp_min(1)


class TrackingHOICoordinates(HOICoordinates):
    """Learn solver outputs needed to score foot contacts and actuator power in imagination."""
    def __init__(self,robot,scene):
        super().__init__(robot,scene)
        from newrl.mdp.hoi_tracking_terms import AUX
        self.physical_fields=self.physical_fields.union(AUX)
        self.aux_width=len(robot.joint_names)+6
        self.prediction_dim+=self.aux_width

    def encode(self,p):
        s=super().encode(p)
        s["foot_actuation"]=torch.cat((torch.asinh(p["robot","joint_torque"]/10),
                                       p["feet","first_contact"].float(),p["feet","loaded"].float(),
                                       p["feet","last_air_time"]),-1)
        return s

    def decode(self,s):
        p=super().decode(s)
        torque,first,loaded,air=s["foot_actuation"].split((self.aux_width-6,2,2,2),-1)
        p["robot","joint_torque"]=10*torque.clamp(-10,10).sinh()
        p["feet","first_contact"]=first>0.5
        p["feet","loaded"]=loaded>0.5
        p["feet","last_air_time"]=air.clamp_min(0)
        return p

    def apply_prediction(self,s,pred):
        y,aux=pred.split((pred.shape[-1]-self.aux_width,self.aux_width),-1)
        result=super().apply_prediction(s,y)
        result["foot_actuation"]=aux
        return result

    def compute_loss(self,s,target,valid):
        err=(s["foot_actuation"]-target["foot_actuation"].detach()).square().mean(-1,True)
        return super().compute_loss(s,target,valid)+(valid*err).sum()/valid.sum().clamp_min(1)
