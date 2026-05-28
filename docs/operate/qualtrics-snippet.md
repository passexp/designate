# Qualtrics assign snippet generator

Generate copy-paste-ready `POST /assign` JSON for Qualtrics Survey Flow Web
Services from your `experiment.yaml`.

## Prerequisites

- An `experiment.yaml` whose **covariate keys** match Qualtrics Embedded Data
  field names (set in Survey Flow before the assign Web Service).
- A deployed runner URL (e.g. `https://your-host:8000/assign`).

## Run the CLI

From the workspace root:

```bash
uv run designate-qualtrics-snippet path/to/experiment.yaml \
  --assign-url 'http://YOUR_RUNNER:8000/assign'
```

Optional warm-up shim (remove when production YAML no longer needs it):

```bash
uv run designate-qualtrics-snippet path/to/experiment.yaml \
  --profile-label-shim p1
```

## Paste into Qualtrics

1. Open **Survey Flow** → add **Web Service** → **POST** to your runner
   `/assign` endpoint.
2. Set **Content-Type** to `application/json`.
3. Copy the **Web Service JSON template** section from CLI output into the
   request body.
4. Map the assign response fields (`participant_id`, `treatment`,
   `model_version`) with **Get Embedded Data** on the next flow step.
5. Branch on `treatment` to show treatment-specific blocks, then collect
   outcomes and call `POST /submit-response` (see pilot docs or operator
   guides for outcome piping).

Numeric and integer covariates use unquoted `${e://Field/...}` placeholders
(Qualtrics substitutes numbers). Categorical covariates are quoted strings.

## Example output (kettle pilot covariates)

```json
{
  "participant_id": "${e://Field/ResponseID}",
  "covariates": {
    "age": ${e://Field/age},
    "annual_appliance_spend_eur": ${e://Field/annual_appliance_spend_eur},
    "eco_concern_likert": ${e://Field/eco_concern_likert},
    "gender": "${e://Field/gender}",
    "kettle_purchases_last_5y": ${e://Field/kettle_purchases_last_5y}
  }
}
```

The CLI also prints a minimal **JavaScript fetch sketch** for in-survey use.
Prefer **Web Service** (server-side POST) for production integrations; browser
`fetch` to the runner is blocked by CORS in typical deployments.

## Tests

Golden output for the kettle pilot fixture is checked in
`designate/tests/test_qualtrics_snippet.py` against
`designate/tests/fixtures/kettle_pilot_assign_web_service.txt`.

Run:

```bash
uv run pytest designate/tests/test_qualtrics_snippet.py -q
```

## See also

- Module: `designate.qualtrics_snippet`
- Pilot walkthrough: [qualtrics-pilot](https://github.com/gasyakoc/qualtrics-pilot)
  docs (Survey Flow, outcome pipes, E2E checklist)
