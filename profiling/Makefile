# Profiling and benchmarking harness for the designate notebook-style API.
#
# tachyon (`python -m profiling.sampling`) ships in Python 3.15's stdlib, and
# the workspace targets >=3.12, so this harness keeps its own 3.15 environment
# in ./.venv. It installs the workspace packages (editable) and their
# dependencies from the workspace lockfile, so profiles and benchmarks run
# against the same pinned versions as the tests.
#
# Targets:
#   make setup          sync the Python 3.15 environment (implied by the rest)
#   make assign-loop    profile the per-participant assign hotpath
#   make assign-train   profile assign → submit_outcome → train cycles
#   make replay         profile analysis.replay.replay()
#   make all            profile all three modes
#   make bench          time all three modes on the working tree against BASE
#   make report         profile and time all three modes, then regenerate
#                       ../PERFORMANCE.md, the checked-in baseline
#   make clean          drop the venv and artifacts
#
# Variables:
#   BASE=<git ref>      bench baseline (default: merge-base of HEAD and main)
#   ROUNDS=<n>          timing rounds per revision for bench and report (default: 5)
#   SUDO=sudo           run tachyon as root; macOS requires it to sample a
#                       process (Linux does not). Not needed for `make bench`.
#
# Profiles land in ./artifacts/ (gitignored) as binary (.bin, replayable into
# any tachyon report), flamegraph HTML (.html) and pstats (.pstats).

PY_VERSION := 3.15
VENV       := $(CURDIR)/.venv
PY         := $(VENV)/bin/python
ARTIFACTS  := artifacts
RATE       := 10khz
ROUNDS     := 5
SUDO       :=

.PHONY: setup assign-loop assign-train replay all bench report clean

# uv sync is a fast no-op when the environment is current, so run it every time
# rather than tracking a stamp file.
setup:
	@command -v uv >/dev/null || { echo "uv is required: https://docs.astral.sh/uv/"; exit 1; }
	@UV_PROJECT_ENVIRONMENT=$(VENV) uv sync --quiet --frozen --no-dev \
	  --python $(PY_VERSION) --package designate-analysis

$(ARTIFACTS):
	mkdir -p $(ARTIFACTS)

define profile_mode
@$(SUDO) $(PY) -m profiling.sampling run --mode=wall -r $(RATE) --binary \
  -o $(ARTIFACTS)/$(1)-wall.bin driver.py $(1)
@$(SUDO) $(PY) -m profiling.sampling run --mode=cpu  -r $(RATE) --binary \
  -o $(ARTIFACTS)/$(1)-cpu.bin  driver.py $(1)
@$(PY) -m profiling.sampling replay --flamegraph \
  -o $(ARTIFACTS)/$(1)-wall.html $(ARTIFACTS)/$(1)-wall.bin
@$(PY) -m profiling.sampling replay --pstats \
  -o $(ARTIFACTS)/$(1)-wall.pstats $(ARTIFACTS)/$(1)-wall.bin
endef

assign-loop: setup | $(ARTIFACTS)
	$(call profile_mode,assign-loop)

assign-train: setup | $(ARTIFACTS)
	$(call profile_mode,assign-train-cycle)

replay: setup | $(ARTIFACTS)
	$(call profile_mode,replay)

all: assign-loop assign-train replay

bench: setup
	@$(PY) bench.py --rounds $(ROUNDS) $(if $(BASE),--base $(BASE))

report: all
	@$(PY) report.py --rounds $(ROUNDS)

clean:
	rm -rf $(VENV) $(ARTIFACTS)
