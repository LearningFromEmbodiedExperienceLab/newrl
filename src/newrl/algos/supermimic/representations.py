"""Generalized and maximal coordinates for differentiable dynamics."""

from typing import override, TYPE_CHECKING

from dataclasses import dataclass

import newton
import torch
from torch import nn
import warp as wp
from tensordict import TensorDict

from newrl.utils.config import cs
from newrl.utils.math import normalize, quat_conjugate, quat_mul, quat_rotate, quat_rotate_inverse, quat_to_6d

if TYPE_CHECKING:
    from newrl.core.scene import Scene


# Per-body width of each predictable contact sensor field.
SENSOR_FIELD_WIDTHS = {
    "force_w": 3, "loaded": 1, "first_contact": 1, "impact_force_w": 3, "current_air_time": 1, "last_air_time": 1,
    "current_contact_time": 1, "last_contact_time": 1,
}


@dataclass(frozen=True)
class GeneralizedCoordinatesConfig:
    # Robot entity to encode and reconstruct.
    entity: str = "robot"
    # Body used as the free root and the local dynamics frame.
    root_body: str = "pelvis"
    # Loss scales for root position, orientation, linear and angular velocity, then joint
    # position and velocity.
    state_scales: tuple[float, ...] = (0.25, 0.5, 1.0, 3.14, 0.5, 5.0)
    # Interpret pose predictions as direct increments or corrections to velocity drift.
    integration: str = "direct"
    # Passive single-body free objects whose pose and twist the dynamics also predict.
    objects: tuple[str, ...] = ()
    # Contact sensor readings the dynamics also predict, as (sensor, field) pairs:
    # force_w, impact_force_w, the flags loaded/first_contact, and the times current/last_air_time.
    sensor_fields: tuple[tuple[str, str], ...] = ()
    # Also predict the robot's actuator torque (its joint_torque field).
    joint_torque: bool = False
    # Newtons (force) and newton-metres (torque) at which features turn logarithmic (asinh).
    contact_force_scale: float = 5.0
    torque_scale: float = 10.0

    def __post_init__(self) -> None:
        import math

        if self.integration not in ("direct", "velocity"):
            raise ValueError("integration must be direct or velocity")
        if len(self.state_scales) != 6 or any(not math.isfinite(v) or v <= 0 for v in self.state_scales):
            raise ValueError('Need six positive finite physical state scales')
        for scale in (self.contact_force_scale, self.torque_scale):
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError('contact_force_scale and torque_scale must be positive and finite')
        unsupported = {field for _, field in self.sensor_fields} - set(SENSOR_FIELD_WIDTHS)
        if unsupported:
            raise ValueError(f'Unsupported sensor fields: {sorted(unsupported)}')
        if self.entity in self.objects or len(set(self.objects)) != len(self.objects):
            raise ValueError('Objects must be distinct and differ from the robot entity')

    @property
    def physical_fields(self) -> tuple[tuple[str, str], ...]:
        fields = [(self.entity, name) for name in ("joint_pos", "joint_vel", "body_pose_w", "body_twist_w")]
        fields += [(name, field) for name in self.objects for field in ("body_pose_w", "body_twist_w")]
        fields += list(self.sensor_fields)
        if self.joint_torque:
            fields.append((self.entity, "joint_torque"))
        return tuple(fields)

    def build(self, scene: "Scene") -> "GeneralizedCoordinates":
        return GeneralizedCoordinates(self, scene)


class _Coordinates(nn.Module):
    """Shared root and scalar joint state with link-origin world twists.

    Configured objects, sensor fields and joint torque extend the state after the
    robot's root and joints. Object poses and twists are featurized and predicted
    in the robot root frame like links. Sensor readings and torques are predicted
    as next values: forces in the root frame and torques on an asinh scale, flags
    as values in [0, 1] decoded above 0.5, and air times in seconds.
    """

    def __init__(self, config: GeneralizedCoordinatesConfig, scene: "Scene") -> None:
        super().__init__()
        self.config = config
        robot = scene.entities[config.entity]
        (self.root,), _ = robot.find_bodies(config.root_body)
        self.joint_names, self.body_names = robot.joint_names, robot.body_names
        self.register_buffer('com', wp.to_torch(scene.model.body_com)[robot.body_indices[0]].clone())
        self.feature_dim = 10 + 2 * len(self.joint_names)
        self.prediction_dim = 12 + 2 * len(self.joint_names)
        self._robot_prediction_dim = self.prediction_dim
        self.physical_fields = frozenset(config.physical_fields) | {(config.entity, 'projected_gravity')}
        coms = []
        for name in config.objects:
            entity = scene.entities[name]
            if entity.root_q_indices is None or len(entity.body_names) != 1:
                raise ValueError(f"Object {name!r} must be a single free body")
            coms.append(wp.to_torch(scene.model.body_com)[entity.body_indices[0, 0]])
        if coms:
            self.register_buffer('object_com', torch.stack(coms).clone())
        self.sensor_bodies = tuple(scene.sensors[name].body_ids.shape[-1] for name, _ in config.sensor_fields)
        readings = sum(count * SENSOR_FIELD_WIDTHS[field]
                       for (_, field), count in zip(config.sensor_fields, self.sensor_bodies, strict=True))
        torques = len(self.joint_names) if config.joint_torque else 0
        self.feature_dim += 15 * len(config.objects) + readings + torques
        self.prediction_dim += 12 * len(config.objects) + readings + torques
        self.control_dt = 0.0
        self.velocity_weight = 0.0
        if config.integration == "velocity":
            self.control_dt = scene.control_dt
            substeps = scene.config.substeps
            self.velocity_weight = (substeps + 1) / (2 * substeps)

    def _pose_step(
        self, pose: torch.Tensor, twist: torch.Tensor, prediction: torch.Tensor, frame: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        dp, dr, dv, dw = prediction.split(3, dim=-1)
        velocity_delta = quat_rotate(frame, dv)
        angular_delta = quat_rotate(frame, dw)
        position_delta = quat_rotate(frame, dp)
        rotation_vector = quat_rotate(frame, dr)
        if self.config.integration == "velocity":
            position_delta = position_delta + self.control_dt * (twist[..., :3] + self.velocity_weight * velocity_delta)
            rotation_vector = rotation_vector + self.control_dt * (twist[..., 3:] + self.velocity_weight * angular_delta)
        angle = rotation_vector.norm(dim=-1, keepdim=True)
        delta_q = torch.cat((rotation_vector * (0.5 * torch.sinc(angle / (2 * torch.pi))), (angle / 2).cos()), -1)
        next_pose = torch.cat((pose[..., :3] + position_delta, normalize(quat_mul(delta_q, pose[..., 3:]))), -1)
        next_twist = twist + torch.cat((velocity_delta, angular_delta), -1)
        return next_pose, next_twist

    def _origin_twist(self, pose: torch.Tensor, twist: torch.Tensor, com: torch.Tensor) -> torch.Tensor:
        offset = quat_rotate(pose[..., 3:], com.expand_as(pose[..., :3]))
        linear = twist[..., :3] - torch.linalg.cross(twist[..., 3:], offset)
        return torch.cat((linear, twist[..., 3:]), -1)

    def _physical(self, state: TensorDict, pose: torch.Tensor, origin_twist: torch.Tensor) -> TensorDict:
        offset = quat_rotate(pose[..., 3:], self.com.expand_as(pose[..., :3]))
        omega = origin_twist[..., 3:]
        com_velocity = origin_twist[..., :3] + torch.linalg.cross(omega, offset)
        down = torch.zeros_like(pose[..., :3])
        down[..., 2] = -1
        physical = TensorDict({self.config.entity: TensorDict({
            'joint_pos': state['joint_pos'], 'joint_vel': state['joint_vel'],
            'body_pose_w': pose,
            'body_twist_w': torch.cat((com_velocity, omega), -1),
            'projected_gravity': quat_rotate_inverse(pose[..., 3:], down),
        }, batch_size=state.batch_size)}, batch_size=state.batch_size)
        for index, name in enumerate(self.config.objects):
            object_pose, twist = state['object_pose'][..., index, :], state['object_twist'][..., index, :]
            offset = quat_rotate(object_pose[..., 3:], self.object_com[index].expand_as(object_pose[..., :3]))
            com_twist = torch.cat((twist[..., :3] + torch.linalg.cross(twist[..., 3:], offset), twist[..., 3:]), -1)
            physical[name] = TensorDict({
                'body_pose_w': object_pose.unsqueeze(-2), 'body_twist_w': com_twist.unsqueeze(-2),
            }, batch_size=state.batch_size)
        for (name, field), value in zip(self.config.sensor_fields, self._sensor_values(state), strict=True):
            if name not in physical.keys():
                physical[name] = TensorDict({}, batch_size=state.batch_size)
            if field in ('force_w', 'impact_force_w'):
                physical[name, field] = value
            elif field.endswith('air_time'):
                physical[name, field] = value.clamp_min(0)
            else:
                physical[name, field] = value > 0.5
        if self.config.joint_torque:
            physical[self.config.entity, 'joint_torque'] = state['joint_torque']
        return physical

    def _sensor_values(self, state: TensorDict) -> list[torch.Tensor]:
        """Split the stacked sensor state into one tensor per configured field."""
        values, scalar_start, force_start = [], 0, 0
        for (_, field), count in zip(self.config.sensor_fields, self.sensor_bodies, strict=True):
            if field in ('force_w', 'impact_force_w'):
                values.append(state['sensor_force'][..., force_start:force_start + count, :])
                force_start += count
            else:
                values.append(state['sensor_scalar'][..., scalar_start:scalar_start + count])
                scalar_start += count
        return values

    def encode(self, physical_state: TensorDict) -> TensorDict:
        body = physical_state[self.config.entity]
        root = body['body_pose_w'][..., self.root, :]
        twist = body['body_twist_w'][..., self.root, :]
        state = TensorDict({
            'root_pose': root.clone(),
            'root_twist': self._origin_twist(root, twist, self.com[self.root]),
            'joint_pos': body['joint_pos'].clone(), 'joint_vel': body['joint_vel'].clone(),
        }, batch_size=physical_state.batch_size)
        if self.config.objects:
            pose = torch.cat([physical_state[name, 'body_pose_w'] for name in self.config.objects], -2)
            twist = torch.cat([physical_state[name, 'body_twist_w'] for name in self.config.objects], -2)
            state['object_pose'] = pose.clone()
            state['object_twist'] = self._origin_twist(pose, twist, self.object_com)
        fields = self.config.sensor_fields
        forces = [physical_state[key] for key in fields if key[1] in ('force_w', 'impact_force_w')]
        scalars = [physical_state[key].float() for key in fields if key[1] not in ('force_w', 'impact_force_w')]
        if forces:
            state['sensor_force'] = torch.cat(forces, -2).clone()
        if scalars:
            state['sensor_scalar'] = torch.cat(scalars, -1).clone()
        if self.config.joint_torque:
            state['joint_torque'] = body['joint_torque'].clone()
        return state

    def _local_force(self, force: torch.Tensor, root: torch.Tensor) -> torch.Tensor:
        """Root-frame sensor forces on the asinh feature scale."""
        frame = root[..., None, 3:].expand(*force.shape[:-1], 4)
        return torch.asinh(quat_rotate_inverse(frame, force) / self.config.contact_force_scale)

    def features(self, state: TensorDict) -> torch.Tensor:
        root, twist = state['root_pose'], state['root_twist']
        down = torch.zeros_like(root[..., :3])
        down[..., 2] = -1
        features = [
            root[..., 2:3], quat_rotate_inverse(root[..., 3:], down),
            quat_rotate_inverse(root[..., 3:], twist[..., :3]),
            quat_rotate_inverse(root[..., 3:], twist[..., 3:]),
            state['joint_pos'], state['joint_vel'],
        ]
        if self.config.objects:
            pose, object_twist = state['object_pose'], state['object_twist']
            frame = root[..., None, 3:].expand_as(pose[..., 3:])
            features.append(torch.cat((
                quat_rotate_inverse(frame, pose[..., :3] - root[..., None, :3]),
                quat_to_6d(quat_mul(quat_conjugate(frame), pose[..., 3:])),
                quat_rotate_inverse(frame, object_twist[..., :3]),
                quat_rotate_inverse(frame, object_twist[..., 3:]),
            ), -1).flatten(-2))
        if 'sensor_force' in state.keys():
            features.append(self._local_force(state['sensor_force'], root).flatten(-2))
        if 'sensor_scalar' in state.keys():
            features.append(state['sensor_scalar'])
        if self.config.joint_torque:
            features.append(torch.asinh(state['joint_torque'] / self.config.torque_scale))
        return torch.cat(features, -1)

    def apply_prediction(self, state: TensorDict, prediction: torch.Tensor) -> TensorDict:
        if prediction.shape != (*state.batch_size, self.prediction_dim):
            raise ValueError("Prediction shape does not match representation state")
        pose, twist = state['root_pose'], state['root_twist']
        pose, twist = self._pose_step(pose, twist, prediction[..., :12], pose[..., 3:])
        joints = len(self.joint_names)
        dq = prediction[..., 12:12 + joints]
        dqd = prediction[..., 12 + joints:12 + 2 * joints]
        if self.config.integration == "velocity":
            dq = dq + self.control_dt * (state['joint_vel'] + self.velocity_weight * dqd)
        result = TensorDict({
            'root_pose': pose, 'root_twist': twist,
            'joint_pos': state['joint_pos'] + dq, 'joint_vel': state['joint_vel'] + dqd,
        }, batch_size=state.batch_size)
        start = self._robot_prediction_dim
        if self.config.objects:
            count = len(self.config.objects)
            delta = prediction[..., start:start + 12 * count].reshape(*state.batch_size, count, 12)
            frame = state['root_pose'][..., None, 3:].expand_as(state['object_pose'][..., 3:])
            result['object_pose'], result['object_twist'] = self._pose_step(
                state['object_pose'], state['object_twist'], delta, frame)
            start += 12 * count
        if 'sensor_force' in state.keys():
            count = state['sensor_force'].shape[-2]
            local = prediction[..., start:start + 3 * count].reshape(*state.batch_size, count, 3)
            frame = pose[..., None, 3:].expand(*state.batch_size, count, 4)
            result['sensor_force'] = quat_rotate(frame, self.config.contact_force_scale * torch.sinh(local.clamp(-12, 12)))
            start += 3 * count
        if 'sensor_scalar' in state.keys():
            count = state['sensor_scalar'].shape[-1]
            result['sensor_scalar'] = prediction[..., start:start + count]
            start += count
        if self.config.joint_torque:
            count = len(self.joint_names)
            result['joint_torque'] = self.config.torque_scale * torch.sinh(prediction[..., start:start + count].clamp(-12, 12))
        return result

    def _pose_errors(self, pose: torch.Tensor, twist: torch.Tensor, target: torch.Tensor, target_twist: torch.Tensor) -> tuple[torch.Tensor, ...]:
        q = target[..., 3:]
        relative = quat_mul(quat_conjugate(q), pose[..., 3:])
        angle = 2 * torch.atan2(relative[..., :3].norm(dim=-1, keepdim=True), relative[..., 3:].abs())
        return (
            quat_rotate_inverse(q, pose[..., :3] - target[..., :3]),
            angle,
            quat_rotate_inverse(q, twist[..., :3] - target_twist[..., :3]),
            quat_rotate_inverse(q, twist[..., 3:] - target_twist[..., 3:]),
        )

    def _scaled_errors(self, predicted: TensorDict, target: TensorDict) -> torch.Tensor:
        errors = (*self._pose_errors(predicted['root_pose'], predicted['root_twist'], target['root_pose'], target['root_twist']),
                  predicted['joint_pos'] - target['joint_pos'], predicted['joint_vel'] - target['joint_vel'])
        scaled = [value / scale for value, scale in zip(errors, self.config.state_scales, strict=True)]
        if self.config.objects:
            objects = self._pose_errors(predicted['object_pose'], predicted['object_twist'],
                                        target['object_pose'], target['object_twist'])
            scaled.append(torch.cat([
                error / scale for error, scale in zip(objects, self.config.state_scales[:4], strict=True)
            ], -1).flatten(-2))
        if 'sensor_force' in target.keys():
            root = target['root_pose']
            force = self._local_force(predicted['sensor_force'], root) - self._local_force(target['sensor_force'], root)
            scaled.append(force.flatten(-2))
        if 'sensor_scalar' in target.keys():
            scaled.append(predicted['sensor_scalar'] - target['sensor_scalar'])
        if self.config.joint_torque:
            scale = self.config.torque_scale
            scaled.append(torch.asinh(predicted['joint_torque'] / scale) - torch.asinh(target['joint_torque'] / scale))
        return torch.cat(scaled, -1)

    def compute_loss(self, predicted: TensorDict, target: TensorDict, valid: torch.Tensor) -> torch.Tensor:
        squared = self._scaled_errors(predicted, target.detach()).square().mean(-1, keepdim=True)
        return (squared * valid).sum() / valid.sum().clamp_min(1)


class GeneralizedCoordinates(_Coordinates):
    """One free-root tree with fixed, revolute and prismatic descendants.

    Compact root twists use world-frame link-origin linear/angular velocity.
    Decoded Newton body twists use world-frame COM linear/angular velocity.
    Runtime tensors preserve arbitrary leading batch dimensions and gradients.
    """

    def __init__(self, config: GeneralizedCoordinatesConfig, scene: "Scene") -> None:
        super().__init__(config, scene)
        robot, model = scene.entities[config.entity], scene.model
        if robot.root_q_indices is None:
            raise ValueError("Generalized coordinates require one free root")
        ids = robot.body_indices[0].cpu().tolist()
        local = {body: i for i, body in enumerate(ids)}
        children = wp.to_torch(model.joint_child).cpu().tolist()
        parents = wp.to_torch(model.joint_parent).cpu().tolist()
        kinds = wp.to_torch(model.joint_type).cpu().tolist()
        starts = wp.to_torch(model.joint_q_start).cpu().tolist()
        dofs = wp.to_torch(model.joint_qd_start).cpu().tolist()
        coordinates = {q: i for i, q in enumerate(robot.joint_q_indices[0].cpu().tolist())}
        incoming = {}
        for joint, child in enumerate(children):
            if child in local:
                if child in incoming:
                    raise ValueError("FK requires exactly one incoming joint per body")
                incoming[child] = joint
        if set(incoming) != set(ids):
            raise ValueError("FK requires a connected joint tree covering every robot body")
        root_joint = incoming[ids[self.root]]
        if kinds[root_joint] != newton.JointType.FREE or parents[root_joint] != -1:
            raise ValueError("The selected root must have a world-parent free joint")
        self.parents, self.kinds, self.coordinates = [], [], []
        axis = torch.zeros((len(ids), 3), device=robot.joint_q_indices.device)
        joint_ids = []
        for index, body in enumerate(ids):
            joint = incoming[body]
            kind = kinds[joint]
            if index != self.root and kind not in (
                newton.JointType.FIXED, newton.JointType.REVOLUTE, newton.JointType.PRISMATIC,
            ):
                raise ValueError("FK supports only fixed, revolute and prismatic descendants")
            if index != self.root and parents[joint] not in local:
                raise ValueError("Every descendant must belong to the selected free-root tree")
            self.parents.append(local.get(parents[joint], -1))
            self.kinds.append(kind)
            coordinate = coordinates.get(starts[joint], -1) if index != self.root else -1
            if kind in (newton.JointType.REVOLUTE, newton.JointType.PRISMATIC):
                if coordinate < 0:
                    raise ValueError("Representation joint order does not cover all scalar joints")
                axis[index] = wp.to_torch(model.joint_axis)[dofs[joint]]
            self.coordinates.append(coordinate)
            joint_ids.append(joint)
        order = [self.root]
        levels = []
        while len(order) != len(ids):
            ready = [i for i in range(len(ids)) if i not in order and self.parents[i] in order]
            if not ready:
                raise ValueError("Robot joint tree contains a cycle or disconnected bodies")
            levels.append(tuple(ready))
            order.extend(ready)
        self.order = tuple(order)
        self.levels = tuple(levels)
        for depth, level in enumerate(self.levels):
            self.register_buffer(f'level_{depth}', torch.tensor(level, device=robot.joint_q_indices.device))
        self.register_buffer('coordinate_index', torch.tensor(self.coordinates, device=robot.joint_q_indices.device).clamp_min(0))
        self.register_buffer('revolute_mask', torch.tensor([kind == newton.JointType.REVOLUTE for kind in self.kinds], device=robot.joint_q_indices.device).float().unsqueeze(-1))
        self.register_buffer('prismatic_mask', torch.tensor([kind == newton.JointType.PRISMATIC for kind in self.kinds], device=robot.joint_q_indices.device).float().unsqueeze(-1))
        joint_ids = torch.tensor(joint_ids, device=robot.joint_q_indices.device)
        self.register_buffer('parent_frame', wp.to_torch(model.joint_X_p)[joint_ids].clone())
        self.register_buffer('child_frame', wp.to_torch(model.joint_X_c)[joint_ids].clone())
        self.register_buffer('axis', axis)

    def decode(self, state: TensorDict) -> TensorDict:
        """Reconstruct canonical body poses/twists and projected gravity in Torch."""
        poses, twists = {}, {}
        poses[self.root], twists[self.root] = state['root_pose'], state['root_twist']
        for depth, level in enumerate(self.levels):
            indices = getattr(self, f'level_{depth}')
            pp = torch.stack([poses[self.parents[index]] for index in level], -2)
            pt = torch.stack([twists[self.parents[index]] for index in level], -2)
            xp, xc = self.parent_frame[indices], self.child_frame[indices]
            anchor = pp[..., :3] + quat_rotate(pp[..., 3:], xp[..., :3].expand_as(pp[..., :3]))
            joint_q = quat_mul(pp[..., 3:], xp[..., 3:])
            axis = self.axis[indices].expand_as(pp[..., :3])
            axis_world = quat_rotate(joint_q, axis)
            position_value = state['joint_pos'].index_select(-1, self.coordinate_index[indices]).unsqueeze(-1)
            velocity_value = state['joint_vel'].index_select(-1, self.coordinate_index[indices]).unsqueeze(-1)
            half = position_value * self.revolute_mask[indices] / 2
            rotation = torch.cat((axis * half.sin(), half.cos()), -1)
            translation = axis * position_value * self.prismatic_mask[indices]
            angular = axis_world * velocity_value * self.revolute_mask[indices]
            linear = axis_world * velocity_value * self.prismatic_mask[indices]
            moving_q = quat_mul(joint_q, rotation)
            child_q = quat_mul(moving_q, quat_conjugate(xc[..., 3:]))
            position = anchor + quat_rotate(joint_q, translation) - quat_rotate(child_q, xc[..., :3].expand_as(translation))
            velocity = pt[..., :3] + torch.linalg.cross(pt[..., 3:], position - pp[..., :3]) + linear + torch.linalg.cross(angular, position - anchor)
            child_poses = torch.cat((position, child_q), -1).unbind(-2)
            child_twists = torch.cat((velocity, pt[..., 3:] + angular), -1).unbind(-2)
            for index, pose, twist in zip(level, child_poses, child_twists, strict=True):
                poses[index], twists[index] = pose, twist
        pose = torch.stack([poses[i] for i in range(len(self.body_names))], -2)
        origin_twist = torch.stack([twists[i] for i in range(len(self.body_names))], -2)
        return self._physical(state, pose, origin_twist)


@dataclass(frozen=True)
class MaximalCoordinatesConfig(GeneralizedCoordinatesConfig):
    """Predict body states alongside scalar joint coordinates."""

    @override
    def build(self, scene: "Scene") -> "MaximalCoordinates":
        return MaximalCoordinates(self, scene)


class MaximalCoordinates(_Coordinates):
    """Predict nonroot bodies directly, without FK or IK."""

    def __init__(self, config: MaximalCoordinatesConfig, scene: "Scene") -> None:
        super().__init__(config, scene)
        self._root_prediction_dim = self.prediction_dim
        self._other_bodies = len(self.body_names) - 1
        self.feature_dim += 15 * self._other_bodies
        self.prediction_dim += 12 * self._other_bodies

    @override
    def encode(self, physical_state: TensorDict) -> TensorDict:
        state = super().encode(physical_state)
        body = physical_state[self.config.entity]
        pose, twist = body['body_pose_w'], body['body_twist_w']
        origin_twist = self._origin_twist(pose, twist, self.com)
        state['link_pose'] = torch.cat((pose[..., :self.root, :], pose[..., self.root + 1:, :]), dim=-2)
        state['link_twist'] = torch.cat(
            (origin_twist[..., :self.root, :], origin_twist[..., self.root + 1:, :]), dim=-2
        )
        return state

    @override
    def features(self, state: TensorDict) -> torch.Tensor:
        root, pose, twist = state['root_pose'], state['link_pose'], state['link_twist']
        frame = root[..., None, 3:].expand_as(pose[..., 3:])
        local = torch.cat((
            quat_rotate_inverse(frame, pose[..., :3] - root[..., None, :3]),
            quat_to_6d(quat_mul(quat_conjugate(frame), pose[..., 3:])),
            quat_rotate_inverse(frame, twist[..., :3]),
            quat_rotate_inverse(frame, twist[..., 3:]),
        ), dim=-1)
        return torch.cat((super().features(state), local.flatten(-2)), dim=-1)

    @override
    def apply_prediction(self, state: TensorDict, prediction: torch.Tensor) -> TensorDict:
        result = super().apply_prediction(state, prediction)
        pose = state['link_pose']
        frame = state['root_pose'][..., None, 3:].expand_as(pose[..., 3:])
        link_prediction = prediction[..., self._root_prediction_dim:].reshape(
            *state.batch_size, self._other_bodies, 12
        )
        result['link_pose'], result['link_twist'] = self._pose_step(
            pose, state['link_twist'], link_prediction, frame,
        )
        return result

    def decode(self, state: TensorDict) -> TensorDict:
        pose, twist = state['link_pose'], state['link_twist']
        return self._physical(
            state,
            torch.cat((pose[..., :self.root, :], state['root_pose'].unsqueeze(-2), pose[..., self.root:, :]), dim=-2),
            torch.cat((twist[..., :self.root, :], state['root_twist'].unsqueeze(-2), twist[..., self.root:, :]), dim=-2),
        )

    @override
    def _scaled_errors(self, predicted: TensorDict, target: TensorDict) -> torch.Tensor:
        links = self._pose_errors(
            predicted['link_pose'], predicted['link_twist'], target['link_pose'], target['link_twist'],
        )
        scaled = torch.cat([
            error / scale for error, scale in zip(links, self.config.state_scales[:4], strict=True)
        ], dim=-1)
        return torch.cat((super()._scaled_errors(predicted, target), scaled.flatten(-2)), dim=-1)


cs.store("generalized", GeneralizedCoordinatesConfig(), group="representation")
cs.store("maximal", MaximalCoordinatesConfig(), group="representation")
