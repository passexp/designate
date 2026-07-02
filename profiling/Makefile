# Profiling harness for the designate notebook-style API.
#
# Why this exists separately from the workspace:
# * tachyon (`python -m profiling.sampling`) ships in Python 3.15's stdlib.
#   The workspace targets >=3.12; we don't want to bump that for profiling.
# * Python 3.15 is still pre-release, so the compiled dependencies
#   (pydantic-core, numpy, scipy, pandas, fastdigest) have no cp315 wheels
#   yet and build from source. Once 3.15 ships stable and those projects
#   publish cp315 wheels, this whole file can shrink to a plain `uv sync`.
#
# Targets:
#   make setup          install python 3.15, build deps from source, sync env
#   make assign-loop    profile the per-participant assign hotpath
#   make assign-train   profile assign → submit_outcome → train cycles
#   make replay         profile analysis.replay.replay()
#   make all            run all three modes
#   make clean          drop the venv and artifacts
#
# Outputs land in ./artifacts/ (gitignored) as both binary (.bin, replayable
# into any tachyon report) and flamegraph HTML (.html).

HERE       := $(abspath .)
PY_VERSION := 3.15
VENV       := $(HERE)/.venv
PY         := $(VENV)/bin/python
ARTIFACTS  := $(HERE)/artifacts
RATE       := 10khz

# Source-building against a pre-release Python needs two PyO3 escape hatches,
# and they conflict — hence the two separate install steps below:
# * UNSAFE_PYO3_SKIP_VERSION_CHECK lets PyO3 build against 3.15 (its version
#   table stops at 3.14). pydantic-core needs this WITHOUT ABI3, because its
#   crate uses non-ABI3 types (PyDateAccess, PyTzInfo subclassing).
# * PYO3_USE_ABI3_FORWARD_COMPATIBILITY makes onorm's `fastdigest` fall back
#   to the stable ABI. This flag BREAKS pydantic-core, so it's set only for
#   the second step, after pydantic-core is already installed.
PYDANTIC_BUILD_ENV := UNSAFE_PYO3_SKIP_VERSION_CHECK=1
REST_BUILD_ENV     := UNSAFE_PYO3_SKIP_VERSION_CHECK=1 PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

.PHONY: setup assign-loop assign-train replay all clean

setup: $(VENV)/.synced

$(VENV)/.synced: pyproject.toml
	@command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
	@command -v gfortran >/dev/null && pkg-config --exists openblas || \
	  echo "warning: numpy/scipy build from source here — needs gfortran + libopenblas-dev"
	uv python install $(PY_VERSION)
	uv venv --python $(PY_VERSION) $(VENV)
	@# pydantic-core builds from its PyPI sdist (no cp315 wheel yet). Install
	@# `pydantic` first so it pulls its own exactly-pinned pydantic-core and
	@# builds it WITHOUT the ABI3 flag (its non-ABI3 crate can't tolerate it).
	@# The editable installs below then find pydantic/-core already satisfied
	@# and don't rebuild them under the ABI3 flag.
	$(PYDANTIC_BUILD_ENV) VIRTUAL_ENV=$(VENV) uv pip install --python $(PY) pydantic
	@# The rest (numpy/scipy/pandas/fastdigest) also build from sdist.
	@# --prerelease=allow because their cp315-era releases are pre-release.
	@# scipy's build runs pythran, whose AST pass is broken on 3.15 betas
	@# (ast.Compare now requires its fields); disable pythran just for scipy
	@# — onorm only uses scipy.linalg/scipy.stats, not pythran-accelerated
	@# modules. Drop this once pythran/scipy ship a 3.15-compatible release.
	$(REST_BUILD_ENV) VIRTUAL_ENV=$(VENV) uv pip install --python $(PY) \
	  --prerelease=allow \
	  --config-settings-package "scipy:setup-args=-Duse-pythran=false" \
	  -e ../onorm -e ../designate pandas
	@# designate-analysis with --no-deps: its `[postgres]` extra pulls
	@# psycopg-binary, which has no cp315 wheel and we don't exercise it.
	VIRTUAL_ENV=$(VENV) uv pip install --python $(PY) --no-deps -e ../analysis
	touch $@

$(ARTIFACTS):
	mkdir -p $(ARTIFACTS)

define profile_mode
@$(PY) -m profiling.sampling run --mode=wall -r $(RATE) --binary \
  -o $(ARTIFACTS)/$(1)-wall.bin driver.py $(1)
@$(PY) -m profiling.sampling run --mode=cpu  -r $(RATE) --binary \
  -o $(ARTIFACTS)/$(1)-cpu.bin  driver.py $(1)
@$(PY) -m profiling.sampling replay --flamegraph \
  -o $(ARTIFACTS)/$(1)-wall.html $(ARTIFACTS)/$(1)-wall.bin
endef

assign-loop: setup | $(ARTIFACTS)
	$(call profile_mode,assign-loop)

assign-train: setup | $(ARTIFACTS)
	$(call profile_mode,assign-train-cycle)

replay: setup | $(ARTIFACTS)
	$(call profile_mode,replay)

all: assign-loop assign-train replay

clean:
	rm -rf $(VENV) $(ARTIFACTS)
