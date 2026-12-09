"""Velocity MDP whose command is written by an outer loop."""

from dataclasses import dataclass, field, replace
from typing import Self, TYPE_CHECKING, override

import torch
from tensordict import TensorDict

from .velocity import VelocityMDP

if TYPE_CHECKING:
    from newrl.scene import Scene


@dataclass
class ExternalCommandMDP(VelocityMDP):
    """Hold a frozen controller's command fields as externally written state.

    ``VelocityMDP`` samples velocity commands, and ``ArmLocomotionMDP`` samples
    base posture and arm targets, as a training curriculum. A downstream user of
    the trained controller has its own goal, so it owns the command: nothing
    here resamples one. ``velocity_command`` starts at rest and the posture and
    arm commands at ``height``, ``pitch`` and ``arm_pose``; an outer loop such
    as a planner writes whichever of them it drives through the step input's
    ``command`` entry (see :attr:`command_fields`), and a reset returns them to
    those defaults.

    Subclass this to add a downstream task's own goals, observations and
    rewards. The controller's own observation groups must be declared exactly as
    the task it trained on declared them, so that it receives the vector it
    expects; see :func:`newrl.control.load_controller`.
    """

    arm_joints: str | tuple[str, ...] | None = None
    arm_pose: tuple[float, ...] | None = None
    """Arm command a reset returns to, one value per arm joint in scene order.

    ``None`` holds the arm at the robot's default joint position.
    """
    height: float = 0.52
    pitch: float = 0.0
    _arm_indices: torch.Tensor | None = field(default=None, init=False, repr=False)
    _arm_nominal: torch.Tensor | None = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        super().__post_init__()
        if self.arm_pose is not None and self.arm_joints is None:
            raise ValueError("arm_pose requires arm_joints")
        if self.heading_probability:
            # Heading mode derives the yaw command from a heading error, which
            # would overwrite whatever the outer loop wrote.
            raise ValueError("ExternalCommandMDP cannot sample headings")

    @override
    def _initialize(self, scene: "Scene") -> Self:
        bound = super()._initialize(scene)
        if self.arm_joints is None:
            return bound
        robot = scene.entities[self.entity]
        indices, _ = robot.find_joints(self.arm_joints)
        if not indices:
            raise ValueError(f"No arm joints match {self.arm_joints!r}")
        device = robot.joint_q_indices.device
        bound._arm_indices = torch.tensor(indices, device=device)
        if self.arm_pose is None:
            bound._arm_nominal = robot.default_position[0, bound._arm_indices].clone()
        elif len(self.arm_pose) != len(indices):
            raise ValueError(
                f"arm_pose has {len(self.arm_pose)} values for {len(indices)} arm joints"
            )
        else:
            bound._arm_nominal = torch.tensor(
                self.arm_pose, device=device, dtype=robot.default_position.dtype
            )
        return bound

    @property
    def arm_width(self) -> int:
        return 0 if self._arm_indices is None else len(self._arm_indices)

    def _defaults(self, state: TensorDict) -> dict[str, torch.Tensor]:
        """The command values a reset returns to, for every world."""
        posture = state["velocity_command"].new_tensor((self.height, self.pitch))
        commands = {"body_command": posture.expand(state.batch_size[0], 2)}
        if self._arm_nominal is not None:
            commands["arm_command"] = self._arm_nominal.expand(
                state.batch_size[0], self.arm_width
            )
        return commands

    @override
    def initial_state(
        self, num_envs: int, action_dim: int, device: torch.device
    ) -> TensorDict:
        state = super().initial_state(num_envs, action_dim, device)
        state["velocity_command"] = torch.zeros_like(state["velocity_command"])
        for name, value in self._defaults(state).items():
            state[name] = value.clone()
        return state

    @property
    @override
    def command_fields(self) -> tuple[str, ...]:
        arm = ("arm_command",) if self.arm_joints else ()
        return ("velocity_command", "body_command", *arm)

    @property
    @override
    def replay_fields(self) -> tuple[str, ...]:
        extra = ("body_command",) + (("arm_command",) if self.arm_joints else ())
        return (*super().replay_fields, *extra)

    @override
    def prepare_reset(
        self, mdp_state: TensorDict, ids: torch.Tensor | slice
    ) -> tuple[TensorDict, dict[str, TensorDict]]:
        # The base class samples a command for the selected worlds and advances
        # its command stream; discard the sample and keep the stream, so pose
        # sampling stays identical to the controller's training distribution.
        state, poses = super().prepare_reset(mdp_state, ids)
        state["velocity_command"][ids] = 0.0
        for name, value in self._defaults(state).items():
            state[name][ids] = value[ids]
        return state, poses

    @override
    def _advance_task_state(
        self, physical_state: TensorDict, state: TensorDict
    ) -> dict[str, torch.Tensor]:
        # The outer loop owns every command, so none of them advance here.
        return {"velocity_command": state["velocity_command"]}


def external_command_task(
    task,
    *,
    mdp_type: type[ExternalCommandMDP] = ExternalCommandMDP,
    arm_joints: str | tuple[str, ...] | None = None,
    **fields,
):
    """Rebuild a trained velocity task with its command driven from outside.

    Keeps the observation groups, sensors, action layout and physics of the task
    the controller trained on, which is what the controller's weights are bound
    to. Keeps its terminations, which say the robot fell and so outlive the
    curriculum. Drops the rewards, metrics and truncations that scored the
    curriculum; a downstream task adds its own. Drops the perturbations and
    domain randomization too: they hardened the controller, and a planner's
    worlds must share one model and one disturbance-free future for their
    costs to compare draws rather than worlds.
    """
    mdp = task.mdp
    inherited = {
        name: getattr(mdp, name)
        for name in (
            "root_body", "entity", "actions", "observations", "terminations", "noise_seed",
        )
    }
    external = mdp_type(
        **inherited,
        **fields,
        arm_joints=arm_joints,
        heading_probability=0.0,
        vx=(0.0, 0.0),
        vy=(0.0, 0.0),
        yaw_rate=(0.0, 0.0),
        root_xy_noise=mdp.root_xy_noise,
        root_yaw_noise=mdp.root_yaw_noise,
        joint_position_noise=mdp.joint_position_noise,
        seed=mdp.seed,
    )
    return replace(task, mdp=external, perturbations={}, randomization=None)
