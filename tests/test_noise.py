"""Colored exploration noise and its use in the SAC family's ``act``."""

import unittest

import torch
from tensordict import TensorDict

from newrl.algos.common.noise import ColoredNoise, ColoredNoiseConfig, colored_noise
from newrl.algos.qflex import Qflex, QflexConfig
from newrl.algos.sac import SAC, SACConfig
from newrl.utils.config import resolve


def power_slope(signal: torch.Tensor) -> float:
    """Log-log slope of the mean power spectrum between 4 / length and 0.25 cycles per step."""
    power = torch.fft.rfft(signal, dim=-1).abs().square().mean((0, 1))
    frequency = torch.fft.rfftfreq(signal.shape[-1])
    band = (frequency >= 4 / signal.shape[-1]) & (frequency <= 0.25)
    x, y = frequency[band].log(), power[band].log()
    return float(((x - x.mean()) * (y - y.mean())).sum() / (x - x.mean()).square().sum())


def lag_one(signal: torch.Tensor) -> float:
    return float((signal[..., 1:] * signal[..., :-1]).mean() / signal.square().mean())


class ColoredNoiseSignalTests(unittest.TestCase):
    def test_exponent_sets_spectral_slope_and_unit_variance(self):
        torch.manual_seed(0)
        for beta in (0.0, 1.0, 2.0):
            signal = colored_noise(torch.full((512,), beta), 512, 4)
            self.assertAlmostEqual(power_slope(signal), -beta, delta=0.15, msg=f"beta={beta}")
            self.assertAlmostEqual(float(signal.var()), 1.0, delta=0.05, msg=f"beta={beta}")

    def test_rows_take_their_own_exponent(self):
        torch.manual_seed(0)
        beta = torch.cat([torch.zeros(256), torch.full((256,), 2.0)])
        signal = colored_noise(beta, 256, 4)
        self.assertLess(abs(lag_one(signal[:256])), 0.05)
        self.assertGreater(lag_one(signal[256:]), 0.9)

    def test_odd_chunk_length(self):
        signal = colored_noise(torch.ones(64), 257, 2)
        self.assertEqual(signal.shape, (64, 2, 257))
        self.assertTrue(bool(signal.isfinite().all()))


class ColoredNoiseConfigTests(unittest.TestCase):
    def test_validation(self):
        for kwargs in ({"beta": (2.0, 1.0)}, {"beta": (float("nan"), 1.0)}, {"scale": (0.0, 1.0)},
                       {"scale": (2.0, 1.0)}, {"chunk_steps": 4}, {"chunk_steps": 16.0}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                ColoredNoiseConfig(**kwargs)

    def test_preset_and_override_through_the_config_system(self):
        for config_type in (SACConfig, QflexConfig):
            self.assertIsNone(resolve(config_type, []).noise)
            config = resolve(config_type, ["noise=pink", "noise.beta=[0.5,1.5]", "noise.chunk_steps=64"])
            self.assertEqual(config.noise, ColoredNoiseConfig(beta=(0.5, 1.5), chunk_steps=64))


class ColoredNoiseProcessTests(unittest.TestCase):
    def test_pink_noise_is_correlated_with_unit_marginal(self):
        torch.manual_seed(0)
        noise = ColoredNoise(ColoredNoiseConfig(chunk_steps=64), 3, 512, "cpu")
        series = torch.stack([noise.sample(512) for _ in range(200)], -1)
        self.assertEqual(series.shape, (512, 3, 200))
        self.assertAlmostEqual(float(series.var()), 1.0, delta=0.05)
        self.assertGreater(lag_one(series), 0.6)
        white = ColoredNoise(ColoredNoiseConfig(beta=(0.0, 0.0), chunk_steps=64), 3, 512, "cpu")
        series = torch.stack([white.sample(512) for _ in range(200)], -1)
        self.assertLess(abs(lag_one(series)), 0.05)

    def test_chunks_expire_on_a_fixed_stagger_without_host_reads(self):
        torch.manual_seed(0)
        steps, worlds = 16, 40
        noise = ColoredNoise(ColoredNoiseConfig(chunk_steps=steps), 2, worlds, "cpu")
        for step in range(3 * steps):
            before = noise._buffer.clone()
            noise.sample(worlds)
            changed = (noise._buffer != before).flatten(1).any(-1)
            expected = torch.zeros(worlds + 1, dtype=torch.bool)
            expected[:worlds] = (torch.arange(worlds) % steps) == (-step) % steps
            # The scratch row absorbs the table's padding, so it may change too.
            torch.testing.assert_close(changed[:worlds], expected[:worlds])

    def test_parameters_are_drawn_per_world_within_their_ranges(self):
        torch.manual_seed(0)
        config = ColoredNoiseConfig(beta=(0.5, 1.5), scale=(0.5, 2.0), chunk_steps=16)
        noise = ColoredNoise(config, 2, 128, "cpu")
        for _ in range(64):
            noise.sample(128)
            self.assertTrue(bool(((noise._beta >= 0.5) & (noise._beta <= 1.5)).all()))
            self.assertTrue(bool(((noise._scale >= 0.5) & (noise._scale <= 2.0)).all()))
        self.assertGreater(noise._beta.unique().numel(), 100)
        self.assertGreater(noise._scale.unique().numel(), 100)
        fixed = ColoredNoise(ColoredNoiseConfig(chunk_steps=16), 2, 8, "cpu")
        fixed.sample(8)
        self.assertEqual(fixed._beta.unique().tolist(), [1.0])
        self.assertEqual(fixed._scale.unique().tolist(), [1.0])

    def test_world_count_is_fixed_at_construction(self):
        noise = ColoredNoise(ColoredNoiseConfig(), 2, 4, "cpu")
        with self.assertRaisesRegex(ValueError, "sized for 4 worlds"):
            noise.sample(5)
        with self.assertRaises(ValueError):
            ColoredNoise(ColoredNoiseConfig(), 2, 0, "cpu")

    def test_traces_as_one_static_graph_for_a_compiled_act(self):
        import torch._dynamo as dynamo
        torch.manual_seed(0)
        dynamo.reset()
        dynamo.utils.counters.clear()
        noise = ColoredNoise(ColoredNoiseConfig(chunk_steps=16), 2, 40, "cpu")
        compiled = torch.compile(noise.sample, backend="eager", fullgraph=True)
        for _ in range(50):
            sample = compiled(40)
        self.assertEqual(sample.shape, (40, 2))
        self.assertTrue(bool(sample.isfinite().all()))
        self.assertEqual(int(noise._step), 50)
        self.assertEqual(dynamo.utils.counters["stats"]["unique_graphs"], 1)

    def test_fewer_worlds_than_chunk_steps_skips_empty_phases(self):
        torch.manual_seed(0)
        noise = ColoredNoise(ColoredNoiseConfig(chunk_steps=32), 2, 3, "cpu")
        for _ in range(100):
            sample = noise.sample(3)
        self.assertEqual(sample.shape, (3, 2))
        self.assertTrue(bool(sample.isfinite().all()))


class FixedNoise:
    """Stand-in noise source returning a given epsilon and counting calls."""

    def __init__(self, epsilon: torch.Tensor) -> None:
        self.epsilon, self.calls = epsilon, 0

    def sample(self, worlds: int) -> torch.Tensor:
        self.calls += 1
        return self.epsilon


def decision(worlds: int = 2, dim: int = 3) -> TensorDict:
    return TensorDict({"observation": {"obs": torch.randn(worlds, dim)}}, batch_size=[worlds])


class ActionTests(unittest.TestCase):
    def check(self, learner) -> None:
        epsilon = torch.randn(2, 2)
        learner.noise = FixedNoise(epsilon)
        data = decision()
        normalized = learner.policy_norm.normalize(data["observation", "obs"])
        mean, std = learner.actor(normalized)
        action = learner.act(data.clone())["action"]
        torch.testing.assert_close(action, mean + std * epsilon)
        # Deterministic play does not advance the noise.
        deterministic = learner.act(data.clone(), deterministic=True)["action"]
        torch.testing.assert_close(deterministic, mean)
        self.assertEqual(learner.noise.calls, 1)

    def test_sac_adds_correlated_noise_to_the_gaussian_sample(self):
        cfg = SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), policy_obs_keys=("obs",),
                        critic_obs_keys=("obs",), batch_size=4, n_steps=1, num_critics=1,
                        noise=ColoredNoiseConfig())
        learner = SAC(cfg, 3, 3, 2, ("reward",), 2)
        self.assertIsInstance(learner.noise, ColoredNoise)
        self.check(learner)

    def test_qflex_adds_correlated_noise_before_guided_exploration(self):
        for exploration in ("gaussian", "ascent"):
            with self.subTest(exploration=exploration):
                cfg = QflexConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), policy_obs_keys=("obs",),
                                  critic_obs_keys=("obs",), batch_size=4, n_steps=1, num_critics=1,
                                  exploration=exploration, noise=ColoredNoiseConfig())
                learner = Qflex(cfg, 3, 3, 2, ("reward",), 2)
                self.assertIsInstance(learner.noise, ColoredNoise)
                if exploration == "gaussian":
                    self.check(learner)

    def test_default_keeps_independent_gaussian_noise(self):
        learner = SAC(SACConfig(critic="scalar", actor_hidden=(8,), critic_hidden=(8,), policy_obs_keys=("obs",),
                                critic_obs_keys=("obs",), batch_size=4, n_steps=1, num_critics=1),
                      3, 3, 2, ("reward",), 2)
        self.assertIsNone(learner.noise)
        self.assertEqual(learner.act(decision())["action"].shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
