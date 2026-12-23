"""Body-only mechanisms and batched site kinematics on passive objects."""

import unittest
from dataclasses import dataclass
from typing import override

import newton
import torch
import warp as wp

from newrl.assets.objects.primitives import BoxConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.mechanisms import Mechanism, MechanismConfig
from newrl.core.objects import ObjectVariants
from newrl.core.scene import Scene


@dataclass(frozen=True)
class Payload(BoxConfig):
    extra: bool = False

    @override
    def build(self):
        builder = super().build()
        if self.extra:
            builder.add_shape_sphere(0, radius=0.03)
        builder.add_site(0, label="tip", xform=wp.transform(wp.vec3(0.25, 0., 0.), wp.quat_identity()))
        return builder


@dataclass(frozen=True)
class Lift(MechanismConfig):
    name: str

    @override
    def bind(self, scene, entity):
        return BoundLift(scene.entities[entity].body_indices[:, 0])


class BoundLift(Mechanism):
    fields = ()

    def __init__(self, bodies):
        self.bodies = bodies

    @override
    def read(self, field):
        raise KeyError(field)

    @override
    def reset(self, mask):
        pass

    @override
    def checkpoint_views(self):
        return {}

    @override
    def apply_substep(self, state, control):
        wp.to_torch(state.body_f)[self.bodies, 2] += 3.


class BodyMechanismTests(unittest.TestCase):
    def test_payload(self):
        scene = Scene(EnvironmentConfig(
            device="cpu", num_envs=4,
            objects={"box": ObjectVariants((Payload(), Payload(extra=True)))},
            object_mechanisms={"box": (Lift("left"), Lift("right"))},
        ))
        self.assertEqual(set(scene.object_variant_ids["box"]), {0, 1})
        model = scene.model
        state = model.state()
        box = scene.entities["box"]
        sites = box.bind_sites(model, "tip")
        qd = wp.to_torch(state.joint_qd).view(4, 6)
        qd[:, 5] = 2.
        newton.eval_fk(model, state.joint_q, state.joint_qd, state)
        torch.testing.assert_close(sites.pose(state)[:, 0, 0], torch.full((4,), .25))
        twist = sites.twist(state)
        torch.testing.assert_close(twist[:, 0, 1], torch.full((4,), .5))
        predicted = sites.jacobian(model, state)[:, 0] @ qd.unsqueeze(-1)
        torch.testing.assert_close(predicted.squeeze(-1), twist[:, 0])
        wp.to_torch(state.body_f)[:, 2] = 1.
        scene.apply_mechanisms(state, model.control())
        torch.testing.assert_close(wp.to_torch(state.body_f)[:, 2], torch.full((4,), 7.))
