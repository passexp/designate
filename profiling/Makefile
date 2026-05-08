# Profiling harness for the designate notebook-style API.
#
# Why this exists separately from the workspace:
# * tachyon (`python -m profiling.sampling`) ships in Python 3.15's stdlib.
#   The workspace targets >=3.12; we don't want to bump that for profiling.
# * Two transitive deps need source builds against 3.15:
#     - pydantic-core (no 3.15 wheels; we build from the pydantic monorepo)
#     - scipy (no 3.15 wheels; system needs gfortran + openblas)
#
# Targets:
#   make setup          install python 3.15, build pydantic-core, sync env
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
BUILD      := $(HERE)/build
RATE       := 10khz
PYDANTIC_CORE_REF := main

# Build-env vars needed for source-builds against 3.15:
# * UNSAFE_PYO3_SKIP_VERSION_CHECK: pyo3 0.28 caps at 3.14. pydantic-core's
#   Rust crate uses non-ABI3 PyO3 types (PyDateAccess, PyTzInfo subclassing),
#   so it must build with this flag and WITHOUT ABI3 forward-compat.
# * PYO3_USE_ABI3_FORWARD_COMPATIBILITY: onorm's `fastdigest` (PyO3 0.26)
#   only builds against 3.15 if it falls back to the stable ABI. This flag
#   must NOT be set when building pydantic-core (which then loses access to
#   the non-ABI3 types).
PYDANTIC_BUILD_ENV := UNSAFE_PYO3_SKIP_VERSION_CHECK=1
SYNC_BUILD_ENV     := UNSAFE_PYO3_SKIP_VERSION_CHECK=1 PYO3_USE_ABI3_FORWARD_COMPATIBILITY=1

.PHONY: setup assign-loop assign-train replay all clean

setup: $(VENV)/.synced

$(VENV)/.synced: pyproject.toml
	@command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
	@command -v gfortran >/dev/null && pkg-config --exists openblas || \
	  echo "warning: scipy will need gfortran + libopenblas-dev to build from source"
	uv python install $(PY_VERSION)
	uv venv --python $(PY_VERSION) $(VENV)
	@# pydantic-core has no 3.15 wheels and is archived; build a 3.15
	@# wheel from the pydantic monorepo (pyo3 0.28) and install it first
	@# so the workspace resolver finds a satisfied version.
	rm -rf $(BUILD)/pydantic-core
	mkdir -p $(BUILD)
	git clone --depth 1 --branch $(PYDANTIC_CORE_REF) \
	  https://github.com/pydantic/pydantic.git $(BUILD)/pydantic-core
	@# Bump the source's `version = "x.y.z"` to whatever the target pydantic
	@# pins (`pydantic.version_short()` runtime-checks an exact match). The
	@# pydantic monorepo HEAD ships pydantic-core 2.46.0; the PyPI version
	@# pinned by pydantic 2.13.4 is 2.46.4, identical at the API surface.
	$(eval PINNED_CORE := $(shell awk '/^name = "pydantic-core"$$/{getline; print; exit}' $(HERE)/../uv.lock | grep -oP '"\K[0-9.]+'))
	@test -n "$(PINNED_CORE)" || { echo "couldn't read pydantic-core pin from uv.lock"; exit 1; }
	sed -i 's/^version = "[0-9.]*"/version = "$(PINNED_CORE)"/' \
	  $(BUILD)/pydantic-core/pydantic-core/Cargo.toml
	VIRTUAL_ENV=$(VENV) uv pip install --python $(PY) maturin
	$(PYDANTIC_BUILD_ENV) $(VENV)/bin/maturin build --release \
	  --manifest-path $(BUILD)/pydantic-core/pydantic-core/Cargo.toml \
	  --interpreter $(PY)
	VIRTUAL_ENV=$(VENV) uv pip install --python $(PY) --reinstall \
	  $(BUILD)/pydantic-core/pydantic-core/target/wheels/pydantic_core-*-cp315-*.whl
	@# Install the rest with `uv pip install` (not `uv sync`) so the
	@# already-installed pydantic-core wheel satisfies the transitive pin
	@# from pydantic; `uv sync` re-resolves and would try to rebuild
	@# pydantic-core 2.46.4 from PyPI sdist, which fails on 3.15.
	@# Prereleases enabled because numpy/pandas/scipy 3.15 wheels are still
	@# pre-release on PyPI.
	$(SYNC_BUILD_ENV) VIRTUAL_ENV=$(VENV) uv pip install --python $(PY) \
	  --prerelease=allow -e ../onorm -e ../designate pandas
	@# `designate-analysis` separately, with --no-deps, so its `[postgres]`
	@# extra (psycopg-binary, no 3.15 wheels) doesn't poison the resolution.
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
	rm -rf $(VENV) $(ARTIFACTS) $(BUILD)
