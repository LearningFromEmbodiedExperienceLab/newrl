"""Articulated fixtures (door, drawer cabinet) and the latch mechanism."""

import unittest
from dataclasses import replace

import newton
import torch
import warp as wp
from tensordict import TensorDict

from newrl.assets.robots import DoorAsset, DrawerAsset, door, drawer
from newrl.core.robots import RobotConfig
from newrl.collision import NewtonCollisionConfig
from newrl.core.configs import EnvironmentConfig
from newrl.core.env import StatelessEnvironment
from newrl.mdp.actions import JointPosition, JointVelocity
from newrl.mechanisms import Latch, Snap
from newrl.core.scene import Scene
from newrl.solver_adapters import SteelSimConfig
from newrl.tasks.locomotion.configs import AS2LocoFlat
from newrl.utils.config import dump, load

LOCKED = ("door", "latch_locked")


def _placed_door() -> RobotConfig:
    return door(position=(3.0, 0.0, 0.0))


class DoorAssetTests(unittest.TestCase):
    def test_scene_binding(self):
        scene = Scene(EnvironmentConfig(num_envs=2, device="cpu", robots={"door": door}))
        entity = scene.robots["door"]
        self.assertEqual(entity.joint_names, ("door/hinge", "door/handle"))
        self.assertEqual(entity.body_names, ("door/frame", "door/panel", "door/handle"))
        self.assertIsNone(entity.root_q_indices)
        self.assertEqual(list(scene.mechanisms), ["door.latch"])
        self.assertEqual(set(scene.mechanisms["door.latch"].checkpoint_views()), {"locked"})
        plan = scene.resolve_physical_fields({LOCKED, ("door", "joint_pos")})
        self.assertEqual(set(plan["door"]), {"latch_locked", "joint_pos"})
        # Procedural fixtures disable self-collision like USD imports.
        self.assertTrue(len(scene.model.shape_collision_filter_pairs))

    def test_config_round_trip(self):
        config = door(DoorAsset(width=1.0), latch=Latch(held=("hinge",), trigger="handle", release=0.4))
        self.assertEqual(load(dump(config)), config)

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "fit within"):
            DoorAsset(handle_position=(0.4, 1.0))
        with self.assertRaisesRegex(ValueError, "contain the shut"):
            DoorAsset(hinge_range=(0.2, 1.0))
        with self.assertRaisesRegex(ValueError, "unique"):
            replace(door(), mechanisms=(door().mechanisms[0],) * 2)
        with self.assertRaisesRegex(ValueError, "release"):
            Latch(held=("hinge",), trigger="handle", release=0.0)

    def test_latch_cannot_hold_its_trigger(self):
        def bad() -> RobotConfig:
            return door(latch=Latch(held=("hinge", "handle"), trigger="handle", release=0.5))

        with self.assertRaisesRegex(ValueError, "trigger"):
            Scene(EnvironmentConfig(device="cpu", robots={"door": bad}))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class LatchEnvironmentTests(unittest.TestCase):
    """The latch drives joint_f, which MuJoCo Warp and Steel both apply."""

    def build(self, steel: bool) -> None:
        task = AS2LocoFlat()
        if steel:
            task = replace(task, solver=SteelSimConfig(), collision=NewtonCollisionConfig())
        mdp = replace(task.mdp, actions={
            **task.mdp.actions,
            "door_handle": JointPosition(entity="door", joint_names="handle"),
            "door_hinge": JointVelocity(entity="door", joint_names="hinge"),
        })
        config = replace(
            task, num_envs=3, mdp=mdp, deterministic=True,
            robots={**task.robots, "door": _placed_door},
            output_physical_fields=(("door", "joint_pos"), LOCKED),
        )
        self.env = StatelessEnvironment(config)
        names = [channel.name for channel in self.env.scene.actions.channels]
        self.handle = names.index("door/handle:position")
        self.hinge = names.index("door/hinge:velocity")

    def inputs(self, handle: float, hinge: float) -> TensorDict:
        action = torch.zeros(3, self.env.action_dim, device=self.env.device)
        action[:, self.handle] = handle
        action[:, self.hinge] = hinge
        return TensorDict({"action": action}, [3])

    def advance(self, sim, mdp, inputs, steps):
        for _ in range(steps):
            sim, mdp, step = self.env.step(sim, mdp, inputs)
        return sim, mdp, step

    def test_mujoco(self):
        self.build(steel=False)
        self.check_lock_release_relock_and_replay()

    def test_steel(self):
        self.build(steel=True)
        self.check_lock_release_relock_and_replay()

    def check_lock_release_relock_and_replay(self):
        sim, mdp, initial = self.env.reset()
        self.assertTrue(initial["physical_state", *LOCKED].all())

        # Locked: the hinge holds against the velocity drive.
        sim, mdp, step = self.advance(sim, mdp, self.inputs(0.0, 1.0), 20)
        self.assertTrue(step["physical_state", *LOCKED].all())
        self.assertLess(step["physical_state", "door", "joint_pos"][:, 0].abs().max().item(), 0.01)

        # Pressing the lever down releases the latch and the door swings open.
        sim, mdp, step = self.advance(sim, mdp, self.inputs(-0.8, 1.0), 50)
        joints = step["physical_state", "door", "joint_pos"]
        self.assertTrue((joints[:, 1] < -0.5).all())
        self.assertFalse(step["physical_state", *LOCKED].any())
        self.assertTrue((joints[:, 0] > 0.05).all())

        # Branching from a checkpoint replays exactly, latch state included.
        branch = self.inputs(0.0, 1.0)
        first = self.env.step(sim, mdp, branch)
        second = self.env.step(sim, mdp, branch)
        torch.testing.assert_close(first[0].to_dict(), second[0].to_dict())

        # A partial reset relocks only the selected world.
        ids = torch.tensor([1], device=self.env.device)
        reset_sim, _, output = self.env.reset(sim, mdp, env_ids=ids)
        locked = output["physical_state", *LOCKED].squeeze(-1).tolist()
        self.assertEqual(locked, [False, True, False])
        torch.testing.assert_close(
            reset_sim["mechanism:door.latch:locked"][[0, 2]], sim["mechanism:door.latch:locked"][[0, 2]]
        )

        # Releasing the lever and closing the door engages the latch again.
        sim, mdp, step = self.advance(sim, mdp, self.inputs(0.0, -1.0), 150)
        self.assertTrue(step["physical_state", *LOCKED].all())
        sim, mdp, step = self.advance(sim, mdp, self.inputs(0.0, 1.0), 20)
        self.assertLess(step["physical_state", "door", "joint_pos"][:, 0].abs().max().item(), 0.06)



def _placed_drawer() -> RobotConfig:
    return drawer(position=(3.0, 0.0, 0.0))


def _free_drawer() -> RobotConfig:
    return drawer(position=(3.0, 0.0, 0.0), snap=None)


def _stacked_snaps() -> RobotConfig:
    """slide_0 sums two 12 N snaps; slide_1 has one."""
    return replace(drawer(position=(3.0, 0.0, 0.0), snap=None), mechanisms=(
        Snap(name="snap_a", joints=("slide_.*",), engage=0.01, force=12.0, damping=20.0),
        Snap(name="snap_b", joints=("slide_0",), engage=0.01, force=12.0, damping=20.0),
    ))


class DrawerAssetTests(unittest.TestCase):
    def test_scene_binding(self):
        scene = Scene(EnvironmentConfig(num_envs=2, device="cpu", robots={"drawer": drawer}))
        entity = scene.robots["drawer"]
        self.assertEqual(entity.joint_names, ("drawer/slide_0", "drawer/slide_1"))
        self.assertEqual(entity.body_names, ("drawer/carcass", "drawer/drawer_0", "drawer/drawer_1"))
        self.assertIsNone(entity.root_q_indices)
        self.assertEqual(list(scene.mechanisms), ["drawer.snap"])
        # A snap has no memory, so it adds nothing to the checkpoint.
        self.assertEqual(scene.mechanisms["drawer.snap"].checkpoint_views(), {})
        upper = wp.to_torch(scene.model.joint_limit_upper)[entity.joint_qd_indices]
        torch.testing.assert_close(upper, torch.full_like(upper, DrawerAsset().travel))
        # Drawers stack bottom to top, inside the cabinet height.
        state = scene.model.state()
        newton.eval_fk(scene.model, scene.model.joint_q, scene.model.joint_qd, state)
        heights = wp.to_torch(state.body_q)[entity.body_indices[0, 1:], 2]
        self.assertTrue(0 < heights[0] < heights[1] < DrawerAsset().height)

    def test_drawer_count_and_validation(self):
        def three() -> RobotConfig:
            return drawer(DrawerAsset(num_drawers=3, height=0.9))

        scene = Scene(EnvironmentConfig(device="cpu", robots={"drawer": three}))
        self.assertEqual(len(scene.robots["drawer"].joint_names), 3)
        with self.assertRaisesRegex(ValueError, "height"):
            DrawerAsset(num_drawers=20)
        with self.assertRaisesRegex(ValueError, "width"):
            DrawerAsset(handle_length=0.6)
        with self.assertRaisesRegex(ValueError, "engage"):
            Snap(joints=("slide_0",), engage=0.0, force=1.0)
        self.assertEqual(load(dump(drawer(DrawerAsset(width=0.6)))), drawer(DrawerAsset(width=0.6)))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class DrawerEnvironmentTests(unittest.TestCase):
    """Slides move independently along +X; snaps hold, release, and sum."""

    def build(self, steel: bool, factory=_free_drawer) -> None:
        task = AS2LocoFlat()
        if steel:
            task = replace(task, solver=SteelSimConfig(), collision=NewtonCollisionConfig())
        mdp = replace(task.mdp, actions={
            **task.mdp.actions, "slides": JointVelocity(entity="drawer", joint_names="slide_.*"),
        })
        config = replace(
            task, num_envs=3, mdp=mdp, deterministic=True,
            robots={**task.robots, "drawer": factory},
            output_physical_fields=(("drawer", "joint_pos"), ("drawer", "body_pose_w")),
        )
        self.env = StatelessEnvironment(config)
        names = [channel.name for channel in self.env.scene.actions.channels]
        self.columns = [names.index(f"drawer/slide_{i}:velocity") for i in range(2)]

    def inputs(self, bottom: float, top: float) -> TensorDict:
        action = torch.zeros(3, self.env.action_dim, device=self.env.device)
        action[:, self.columns[0]] = bottom
        action[:, self.columns[1]] = top
        return TensorDict({"action": action}, [3])

    def advance(self, sim, mdp, inputs, steps):
        for _ in range(steps):
            sim, mdp, step = self.env.step(sim, mdp, inputs)
        return sim, mdp, step

    def place(self, sim: TensorDict, positions: tuple[float, float]) -> TensorDict:
        """Set both slides in every world of a checkpoint, at rest."""
        sim = sim.clone()
        entity = self.env.scene.robots["drawer"]
        for slide, position in enumerate(positions):
            sim["joint_q"][:, entity.joint_q_indices[0, slide]] = position
            sim["joint_qd"][:, entity.joint_qd_indices[0, slide]] = 0.0
        return sim

    def test_mujoco(self):
        for name, factory, check in self.cases():
            with self.subTest(name):
                self.build(steel=False, factory=factory)
                check()

    def test_steel(self):
        for name, factory, check in self.cases():
            with self.subTest(name):
                self.build(steel=True, factory=factory)
                check()

    def cases(self):
        return (
            ("slides", _free_drawer, self.check_slides),
            ("snap", _placed_drawer, self.check_snap),
            ("summed snaps", _stacked_snaps, self.check_summed_snaps),
        )

    def slides(self, step: TensorDict) -> torch.Tensor:
        return step["physical_state", "drawer", "joint_pos"]

    def check_snap(self):
        # The velocity drive pulls with 5 N·s/m times the commanded speed.
        sim, mdp, _ = self.env.reset()
        _, _, step = self.advance(sim, mdp, self.inputs(2.0, 0.0), 40)  # 10 N < 20 N
        self.assertLess(self.slides(step).max().item(), 0.01)
        _, _, step = self.advance(sim, mdp, self.inputs(6.0, 0.0), 40)  # 30 N breaks away
        self.assertTrue((self.slides(step)[:, 0] > 0.05).all())
        self.assertLess(self.slides(step)[:, 1].abs().max().item(), 1e-3)

        # Released inside engage, a drawer snaps shut; outside, it stays put.
        sim = self.place(sim, (0.008, 0.02))
        _, _, step = self.advance(sim, mdp, self.inputs(0.0, 0.0), 25)
        self.assertLess(self.slides(step)[:, 0].abs().max().item(), 1e-3)
        torch.testing.assert_close(self.slides(step)[:, 1], torch.full_like(self.slides(step)[:, 1], 0.02),
                                   atol=1e-3, rtol=0)

    def check_summed_snaps(self):
        sim, mdp, _ = self.env.reset()
        _, _, step = self.advance(sim, mdp, self.inputs(3.0, 3.0), 40)  # 15 N on both
        slides = self.slides(step)
        self.assertLess(slides[:, 0].max().item(), 0.01)
        self.assertTrue((slides[:, 1] > 0.05).all())

    def check_slides(self):
        travel = DrawerAsset().travel
        sim, mdp, initial = self.env.reset()
        start = initial["physical_state", "drawer", "body_pose_w"][:, 1:, :3]

        # Opening the bottom drawer leaves the top one shut.
        sim, mdp, step = self.advance(sim, mdp, self.inputs(0.3, 0.0), 60)
        slides = self.slides(step)
        self.assertTrue((slides[:, 0] > 0.1).all())
        self.assertLess(slides[:, 1].abs().max().item(), 1e-3)
        # The drawer moves straight out of the front, without sagging.
        moved = step["physical_state", "drawer", "body_pose_w"][:, 1:, :3] - start
        torch.testing.assert_close(moved[:, 0, 0], slides[:, 0], atol=1e-3, rtol=0)
        self.assertLess(moved[:, :, 1:].abs().max().item(), 1e-3)

        # The slide stops at its travel limit.
        sim, mdp, step = self.advance(sim, mdp, self.inputs(0.3, 0.3), 150)
        slides = step["physical_state", "drawer", "joint_pos"]
        self.assertTrue((slides[:, 0] > travel - 0.02).all())
        self.assertTrue((slides < travel + 0.01).all())

        # Branching from a checkpoint replays exactly.
        branch = self.inputs(-0.3, 0.0)
        first = self.env.step(sim, mdp, branch)
        second = self.env.step(sim, mdp, branch)
        torch.testing.assert_close(first[0].to_dict(), second[0].to_dict())

        # A partial reset shuts only the selected world's drawers.
        ids = torch.tensor([1], device=self.env.device)
        _, _, output = self.env.reset(sim, mdp, env_ids=ids)
        reset = output["physical_state", "drawer", "joint_pos"]
        torch.testing.assert_close(reset[1], torch.zeros_like(reset[1]))
        torch.testing.assert_close(reset[[0, 2]], slides[[0, 2]])


if __name__ == "__main__":
    unittest.main()
