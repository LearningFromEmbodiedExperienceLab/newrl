"""Assertions shared by more than one test module."""

import torch
from tensordict import TensorDict


def zero_action(env) -> TensorDict:
    """A batch of zero actions shaped for ``env``."""
    return TensorDict(
        {"action": torch.zeros((env.num_envs, env.action_dim), device=env.device)},
        batch_size=[env.num_envs],
    )


def assert_capture_matches_eager(
    case,
    captured,
    eager,
    batches,
    *,
    metric_tol=1e-5,
    parameter_tol=2e-5,
    iterations=6,
):
    """A captured learner must match its eager twin and recapture after a restore.

    ``batches`` maps the name of each captured update method on the learner to its
    input batch, or to a callable returning a fresh batch for every iteration.
    Restoring training state drops the graphs, which are rebuilt once the warmup
    counter runs out. The batch stream is seeded so that the comparison does not
    depend on how much randomness the rest of the suite consumed first.
    """
    torch.manual_seed(0)

    def inputs():
        return {name: batch() if callable(batch) else batch for name, batch in batches.items()}

    for _ in range(iterations):
        for name, batch in inputs().items():
            torch.testing.assert_close(
                getattr(captured, name)(batch),
                getattr(eager, name)(batch),
                atol=metric_tol,
                rtol=metric_tol,
            )
        for expected, actual in zip(eager.parameters(), captured.parameters(), strict=True):
            torch.testing.assert_close(expected, actual, atol=parameter_tol, rtol=parameter_tol)
    updates = [getattr(captured, name) for name in batches]
    for update in updates:
        case.assertIsNotNone(update.graph)
    captured.load_training_state_dict(captured.training_state_dict())
    for update in updates:
        case.assertIsNone(update.graph)
        case.assertEqual(update.warmup, 3)
    for _ in range(4):
        for name, batch in inputs().items():
            getattr(captured, name)(batch)
    for update in updates:
        case.assertIsNotNone(update.graph)


def assert_compiled_loss_matches_eager(compiled, eager, batch):
    """A PPO learner's compiled minibatch loss gives its eager twin's metrics and gradients."""
    outputs = []
    for learner in (compiled, eager):
        loss, metrics = learner._loss_fn(batch)
        loss.backward()
        outputs.append((loss.detach(), metrics, [p.grad for p in learner.parameters()]))
    torch.testing.assert_close(*outputs, atol=1e-5, rtol=1e-4)


def assert_sensor_refresh_cycle(case, env, key, inputs, *, update_every=3):
    """A sensor that refreshes every ``update_every`` steps holds its reading between
    refreshes, keeps unselected worlds across a partial reset, and replays identically.

    ``key`` is a physical-state field of the sensor, read from a stateless ``env``
    that has not been stepped yet.
    """
    sim, mdp, initial = env.reset()
    for _ in range(update_every - 1):
        sim, mdp, held = env.step(sim, mdp, inputs)
        torch.testing.assert_close(held[key], initial[key], atol=0, rtol=0)

    sim, mdp, partial = env.reset(sim, mdp, env_ids=torch.tensor([0], device=env.device))
    torch.testing.assert_close(partial[key][1], held[key][1], atol=0, rtol=0)

    later_sim, later_mdp, refreshed = env.step(sim, mdp, inputs)
    torch.testing.assert_close(refreshed[key][0], partial[key][0], atol=0, rtol=0)
    case.assertFalse(torch.equal(refreshed[key][1], held[key][1]))

    env.step(later_sim, later_mdp, inputs)
    _, _, replayed = env.step(sim, mdp, inputs)
    torch.testing.assert_close(replayed[key], refreshed[key], atol=0, rtol=0)
    return initial
