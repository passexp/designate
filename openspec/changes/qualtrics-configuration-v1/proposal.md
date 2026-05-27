# Proposal: Qualtrics configuration workflow (v1)

## Why

Operators integrating a Qualtrics survey with a Designate runner currently hand-wire Survey Flow: Embedded Data pipes, two Web Service blocks (`POST /assign`, `POST /submit-response`), recode values, and response mapping. The pilot (May 2026) showed this is error-prone (matrix Likert pipes, kettle recode > YAML max, empty treatment when assign returns 500).

The advisor requested an **OpenSpec** specification for a clearer user-facing process: join `experiment.yaml` with a Qualtrics survey **without writing JSON manually**, using designate utilities (existing and planned).

## What changes

- **New spec only** (`openspec/specs/qualtrics-configuration/spec.md`) — no product code in this change.
- Documents the **target operator workflow**, requirements, and phased tooling options.
- Captures **pilot learnings** from `qualtrics-pilot`, `benchmarking`, and operator docs.

## What does NOT change

- No implementation of QSF parser, static HTML mapper, or QSF-out generator in this change.
- No change to runner API or `qualtrics_snippet.py` behavior.

## References (pilot work, May 2026)

| Artifact | Location |
|----------|----------|
| Pilot config | `qualtrics-pilot/experiment.yaml` |
| QSF export | `qualtrics-pilot/survey/Kettle_info_emphasis__pilot.qsf` |
| E2E evidence | `qualtrics-pilot/docs/E2E_MANUAL_TEST_2026-05-28.md` |
| Outcome pipes | `qualtrics-pilot/docs/QUALTRICS_SUBMIT_RESPONSE.md` |
| Snippet CLI | `designate-qualtrics-snippet` (`designate.qualtrics_snippet`) |
| Operator guide | `designate/docs/operate/common-tasks.md` |
| Live runner | `http://178.104.159.253:8000` |
