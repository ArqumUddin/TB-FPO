"""The reward ladder pays for what docs/TASKS.md says, and nothing else."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tb_fpo import envs, tasks

# Reward arithmetic is the same on either physics backend, and this one also
# runs without a GPU.
IMPL = "jax"


def walker_state(env, height, pitch, speed):
    """A walker held at a chosen height and pitch, moving forward at a set speed."""
    state = env.reset(jax.random.PRNGKey(0))
    qpos = jnp.zeros_like(state.data.qpos).at[0].set(height - 1.3).at[2].set(pitch)
    qvel = jnp.zeros_like(state.data.qvel).at[1].set(speed)
    return state.replace(data=state.data.replace(qpos=qpos, qvel=qvel))


def speed_of(env, state):
    return float(state.data.sensordata[env.mj_model.sensor("torso_subtreelinvel").adr[0]])


def test_walker_rung_1_pays_for_speed_and_ignores_posture():
    env = tasks.load("walker", rung=1, impl=IMPL)
    step = jax.jit(env.step)
    for height, pitch in [(1.3, 0.0), (0.3, 1.5), (2.0, 3.1)]:
        state = step(walker_state(env, height, pitch, speed=0.6), jnp.zeros(6))
        expected = (5 * np.clip(speed_of(env, state) / tasks.WALKER_SPEED, 0, 1) + 1) / 6
        assert float(state.reward) == pytest.approx(expected, abs=1e-5)


def test_walker_reward_is_capped_at_the_target_speed():
    env = tasks.load("walker", rung=1, impl=IMPL)
    state = jax.jit(env.step)(walker_state(env, 3.0, 0.0, speed=4.0), jnp.zeros(6))
    assert float(state.reward) == pytest.approx(1.0)


def test_walker_rung_2_penalties_cost_at_most_five_percent_each():
    plain, shaped = (tasks.load("walker", rung=r, impl=IMPL) for r in (1, 2))
    step = jax.jit(shaped.step)
    start = walker_state(shaped, 1.3, 0.0, speed=0.6)
    base = jax.jit(plain.step)

    def cost(previous, action):
        previous, action = jnp.full(6, previous), jnp.full(6, action)
        state = start.replace(info={**start.info, "last_act": previous})
        unshaped = base(walker_state(plain, 1.3, 0.0, speed=0.6), action)
        return float(unshaped.reward - step(state, action).reward)

    assert cost(0.0, 0.0) == pytest.approx(0.0, abs=1e-5)
    assert cost(1.0, 1.0) == pytest.approx(0.05, abs=1e-5)  # full effort, no change
    assert cost(-1.0, 1.0) == pytest.approx(0.10, abs=1e-5)  # full effort, largest change


def test_walker_rung_3_is_the_shipped_reward():
    ours, shipped = tasks.load("walker", rung=3, impl=IMPL), envs.load("WalkerWalk", IMPL)
    action = jnp.linspace(-1, 1, 6)
    for height, pitch in [(1.3, 0.0), (0.5, 1.0)]:
        a = jax.jit(ours.step)(walker_state(ours, height, pitch, 0.6), action)
        b = jax.jit(shipped.step)(walker_state(shipped, height, pitch, 0.6), action)
        assert float(a.reward) == pytest.approx(float(b.reward), abs=1e-6)


SPOT_TERMS = {
    1: {"tracking_lin_vel", "tracking_ang_vel"},
    2: {"tracking_lin_vel", "tracking_ang_vel", "torques", "action_rate", "energy"},
}


@pytest.mark.parametrize("rung", [1, 2, 3])
def test_spot_rungs_keep_the_shipped_coefficients_of_the_terms_they_use(rung):
    ours = tasks.load("quadruped", rung=rung, impl=IMPL)._config.reward_config.scales
    shipped = envs.load("SpotFlatTerrainJoystick", IMPL)._config.reward_config.scales
    used = SPOT_TERMS.get(rung, set(shipped.keys()))
    assert dict(ours) == {k: v if k in used else 0.0 for k, v in shipped.items()}


def test_spot_command_never_changes():
    env = tasks.load("quadruped", rung=1, impl=IMPL)
    commands = jax.vmap(env.sample_command)(jax.random.split(jax.random.PRNGKey(0), 200))
    np.testing.assert_allclose(commands, np.tile(tasks.SPOT_COMMAND, (200, 1)))
    state = env.reset(jax.random.PRNGKey(3))
    np.testing.assert_allclose(state.info["command"], tasks.SPOT_COMMAND)


def test_an_unknown_rung_is_refused():
    with pytest.raises(ValueError, match="rung"):
        tasks.load("walker", rung=4, impl=IMPL)


def test_spot_can_train_on_the_shipped_random_commands():
    env = tasks.load("quadruped", rung=3, impl=IMPL, vary_command=True)
    commands = np.array(jax.vmap(env.sample_command)(jax.random.split(jax.random.PRNGKey(0), 500)))
    forward = commands[:, 0]
    assert forward.min() < -0.8 and forward.max() > 0.8
    assert 0.03 < (np.abs(commands).sum(axis=1) == 0).mean() < 0.2  # "stand still"
    # Only the command differs from the task that is scored.
    scored = tasks.load("quadruped", rung=3, impl=IMPL)
    assert env._config.reward_config.to_dict() == scored._config.reward_config.to_dict()


def test_only_spot_has_a_command_to_vary():
    with pytest.raises(ValueError, match="command"):
        tasks.load("walker", rung=1, impl=IMPL, vary_command=True)
