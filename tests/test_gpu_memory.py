"""Peak memory is this process's own, including what it held beforehand."""

import jax
import jax.numpy as jnp

from tb_fpo.benchmark import GpuMemory

MIB = 1024 * 1024


def test_memory_the_process_already_held_is_counted():
    held = jax.block_until_ready(jnp.ones((600 * MIB // 4,), jnp.float32))
    with GpuMemory() as memory:
        pass
    assert memory.peak >= 600
    del held


def test_memory_allocated_inside_the_block_is_counted():
    with GpuMemory() as memory:
        block = jax.block_until_ready(jnp.ones((900 * MIB // 4,), jnp.float32))
    assert memory.peak >= 900
    del block
