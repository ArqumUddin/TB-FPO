# Run these with the tb-fpo conda environment active (docs/SETUP.md).
.PHONY: sync test phase0 fpopp-check fpo-check

# Warp allocates GPU memory outside JAX. With JAX's default of reserving 75% of
# the card up front, the two compete, and peak memory cannot be measured either.
export XLA_PYTHON_CLIENT_PREALLOCATE := false

# --inexact: uv must leave alone what conda installed (uv itself, pip).
sync:
	@test "$$CONDA_DEFAULT_ENV" = tb-fpo || { echo "activate tb-fpo first"; exit 1; }
	UV_PROJECT_ENVIRONMENT="$$CONDA_PREFIX" uv sync --locked --inexact
	# Robot models, 2 GB, at the commit Playground pins. It would otherwise fetch
	# them in the middle of the first run that needs one.
	python -c "from mujoco_playground._src import mjx_env; mjx_env.ensure_menagerie_exists()"

test:
	python -m pytest

phase0:
	python scripts/phase_0.py --config configs/phase_0.yaml

# About as long as 50 training runs. Safe to stop and start again.
fpopp-check:
	python scripts/fpopp_check.py --config configs/fpopp_check.yaml

# The same for plain FPO, to tell a trainer fault from a property of FPO++.
fpo-check:
	python scripts/fpopp_check.py --config configs/fpo_check.yaml

# Phases 3 to 6. Safe to stop and start again: finished runs are skipped, and an interrupted one goes on.
# One task alone: python scripts/phase_5.py --config configs/phase_5.yaml --task point_mass
# Phase 6 takes weeks. One of its groups alone, also together with --task:
# python scripts/phase_6.py --config configs/phase_6.yaml --group controls
.PHONY: phase3 phase4 phase5 phase6
phase3 phase4 phase5 phase6: phase%:
	python scripts/phase_$*.py --config configs/phase_$*.yaml

# Sets the numbers of the push, and so comes before phase4. The point mass first, then the walker. Its report ends with
# the setting to put into configs/rounds.yaml.
.PHONY: phase4-push
phase4-push:
	python scripts/phase_4_push.py --config configs/phase_4_push.yaml

# The short plan (docs/FULL_PLAN.md): Phases 2 to 6 on the two small tasks, about 35 hours instead of two months.
# short2 trains what is missing, one learner after the other. The owner sees its report before short3.
.PHONY: short2 short3 short4-push short4 short5 short6
short2:
	python scripts/phase_2.py --config configs/short_census.yaml --report reports/short_phase_2.md
short4-push:
	python scripts/phase_4_push.py --config configs/short_phase_4_push.yaml
short3 short4 short5 short6: short%:
	python scripts/phase_$*.py --config configs/short_phase_$*.yaml
