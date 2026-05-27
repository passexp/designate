# Design: Qualtrics configuration tooling (v1)

## Context

Qualtrics integration for Designate uses **server-side Web Service** calls from Survey Flow (Qualtrics infrastructure → runner). Browser `fetch` to the runner is **not** the primary path (CORS blocks direct browser calls; see `benchmarking/results/js_api_test_1778331821.json`).

The **source of truth** for covariate keys, types, validation bounds, treatment labels, and outcome bounds is `experiment.yaml`. The Qualtrics survey must collect compatible answers and map them into runner JSON via Embedded Data and piped text.

## Current state (pilot, as-built)

```
Intro → Covariates block
  → Set Embedded Data (age, spend, kettle, eco from QIDs)
  → Gender branches → Set Embedded Data (gender)
  → Web Service POST /assign
  → Get Embedded Data (participant_id, treatment, model_version)
  → Branch on treatment → Kettle_* block
  → Outcome_Likert (QID5–7 matrix Likert)
  → Set Embedded Data (purchase_intent, misleading, trustworthy)
  → Web Service POST /submit-response
  → End
```

**Existing utility:** `designate-qualtrics-snippet` reads `experiment.yaml` and prints assign Web Service JSON + JS sketch.

**Pain points observed:**

| Issue | Symptom | Root cause |
|-------|---------|------------|
| Matrix outcome pipes | Embedded `Click to write Statement 1` | `ChoiceGroup/SelectedChoices` instead of `SelectedAnswerRecode/1` |
| Kettle dropdown | assign 500, empty treatment | Q12 “5 or more” recode **6** > YAML `max: 5` |
| QID drift | Wrong embedded values | Manual `${q://QID…}` without QSF cross-check |
| Gender | Missing covariate | Branch not taken / field unset |
| Test vs Preview | Web Service “Test” misleading | Empty pipes in test mode; full Preview + logs required |

## Options considered (advisor meeting, May 2026)

| ID | Approach | Pros | Cons | Recommendation |
|----|----------|------|------|----------------|
| **A** | CLI: QSF + YAML → mapping report + paste snippets | Simple, git-friendly, builds on `designate-qualtrics-snippet` | Operator still pastes into Qualtrics UI | **Phase 1** (extend CLI) |
| **B** | Static HTML on design-ate.dev: upload YAML + QSF, click-map questions, copy output | Best UX, no server secrets, advisor-favored | Requires front-end build; maintenance | **Phase 2** |
| **C** | YAML + QSF → **new QSF file** upload | Zero manual Survey Flow editing after export | QSF mutation complexity, Qualtrics version drift | **Phase 3** (optional) |
| **D** | Qualtrics API automation | Fully automated push | Auth, org policy, high complexity | **Out of scope** |

## Recommended phased delivery

1. **Now:** Spec + `designate-qualtrics-snippet` + operator docs (`common-tasks.md`, qualtrics-pilot docs).
2. **Phase 1 tool:** `designate-qualtrics-map` (name TBD) — validate QSF recodes against YAML bounds; emit Survey Flow checklist + assign/submit JSON fragments + pipe recipes per question type.
3. **Phase 2 tool:** Static “Qualtrics Wiring Assistant” page (client-side only).
4. **Phase 3 (optional):** QSF-out generator after Phase 2 mapping model stabilizes.

## API shapes (informational — not hand-written by user)

**POST /assign**

```json
{
  "participant_id": "<ResponseID>",
  "covariates": { "<yaml_key>": <value>, ... }
}
```

**POST /submit-response**

```json
{
  "participant_id": "<ResponseID>",
  "response": { "purchase_intent": 1, "misleading": 1, "trustworthy": 1 }
}
```

`/assign` must succeed for the same `participant_id` before `/submit-response` (else 404).

## Non-goals (v1 spec)

- Qualtrics API write access
- In-survey JavaScript as primary assign path
- Auto-deploy to Hetzner from Qualtrics tooling
- Conjoint / multi-experiment mapping (deferred per advisor)
