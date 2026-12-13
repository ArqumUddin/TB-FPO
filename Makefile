# Run these with the tb-fpo conda environment active (docs/SETUP.md).
.PHONY: sync test phase0 fpopp-check

# Warp allocates GPU memory outside JAX. With JAX's default of reserving 75% of
# the card up front, the two compete, and peak memory cannot be measured either.
export XLA_PYTHON_CLIENT_PREALLOCATE := false

# --inexact: uv must leave alone what conda installed (uv itself, pip).
sync:
	@test "$$CONDA_DEFAULT_ENV" = tb-fpo || { echo "activate tb-fpo first"; exit 1; }
	UV_PROJECT_ENVIRONMENT="$$CONDA_PREFIX" uv sync --locked --inexact

test:
	python -m pytest

phase0:
	python scripts/phase_0.py --config configs/phase_0.yaml

# About as long as 50 training runs. Safe to stop and start again.
fpopp-check:
	python scripts/fpopp_check.py --config configs/fpopp_check.yaml
