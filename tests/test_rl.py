"""Regression tests for the RL environment."""
import numpy as np

from src.rl.environment import ACTION_DO_NOTHING, BehavioralEnv
from src.simulation.behavior_profiles import BEHAVIOR_PROFILES


def test_regime_telemetry_does_not_leak_across_transitions():
    """AR(1) state must reset when the hidden regime changes.

    Without the reset, `stable` latency averages about 75 instead of 50.
    """
    env = BehavioralEnv(rng_seed=0, n_steps=20_000)
    env.reset()
    done = False
    while not done:
        done = env.step(ACTION_DO_NOTHING).done

    latency = np.array([r["latency"] for r in env.trajectory])
    regime = np.array([r["hidden_state"] for r in env.trajectory])
    for name in ("stable", "exploratory", "adaptive"):
        target = BEHAVIOR_PROFILES[name].means[0]
        assert abs(latency[regime == name].mean() - target) < 0.05 * target
