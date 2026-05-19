# Common operator tasks

Short procedures for tasks you repeat when running a live experiment with the **runner** Docker Compose stack. These complement the [Deployment Guide](deployment.md) and [API Reference](api-reference.md).

There is **no** `POST /reset` or “delete all data” API — resetting state is done at the **storage / database** layer (see [Full reset](#full-reset-pilot-or-new-experimentyaml) below).

---

## Swap the live `experiment.yaml`

The runner reads the path in `DESIGNATE_CONFIG` (default in Compose: `/app/config/experiment.yaml`, host path `runner/config/experiment.yaml`).

### 1. Backup

On the server, in the directory that contains `docker-compose.yml`:

```bash
cp config/experiment.yaml "config/experiment.yaml.bak.$(date +%Y%m%d)"
```

### 2. Install the new file

Copy your approved YAML into `config/experiment.yaml` (`scp`, editor, or CI artifact).

Validate locally before deploy:

```bash
uv run python -c "from designate.config import load_config; load_config('path/to/experiment.yaml'); print('OK')"
```

### 3. Restart the runner

```bash
docker compose restart runner
# or: docker restart runner-runner-1
docker logs runner-runner-1 --tail 40
```

Startup should not show config load errors.

### 4. Smoke test (no legacy covariates)

Replace `<HOST>` with your public runner host:

```bash
curl -sS -w "\nHTTP %{http_code}\n" -X POST "http://<HOST>:8000/assign" \
  -H "Content-Type: application/json" \
  -d '{"participant_id":"deploy-smoke-1","covariates":{"age":25,"annual_appliance_spend_eur":150,"kettle_purchases_last_5y":2,"gender":"female","eco_concern_likert":5}}'
```

Expect **HTTP 200** and JSON with `treatment` and `model_version`.

If you still get **500**, the server YAML may still list old required covariates (e.g. `profile_label`) — compare with `GET /schema` or inspect `config/experiment.yaml` on the host.

### 5. Qualtrics

After a successful smoke test, remove temporary fields (such as `profile_label`) from the Survey Flow **POST /assign** Web Service body, save, and preview the full survey.

**`covariates` JSON (five fields only — no `profile_label`):**

```json
{"age":"${e://Field/age}","annual_appliance_spend_eur":"${e://Field/annual_appliance_spend_eur}","kettle_purchases_last_5y":"${e://Field/kettle_purchases_last_5y}","gender":"${e://Field/gender}","eco_concern_likert":"${e://Field/eco_concern_likert}"}
```

In **Data & Analysis**, a successful preview shows populated **`treatment`** and **`model_version`**.

### Automated deploy (qualtrics-pilot repo)

If you maintain the pilot survey in [qualtrics-pilot](https://github.com/gasyakoc/qualtrics-pilot), use:

```bash
cd qualtrics-pilot
bash scripts/deploy_experiment_to_hetzner.sh
```

Defaults: `root@178.104.159.253`, auto-discovers `runner/docker-compose.yml` on the host, uploads `experiment.yaml`, restarts, and runs the smoke `curl` above. Set `RESET_VOLUMES=1` only with advisor approval.

---

## Check what the runner thinks the experiment is

```bash
curl -sS "http://<HOST>:8000/schema" | head -c 2000
curl -sS "http://<HOST>:8000/health"
```

`/schema` returns the loaded config as JSON; `/health` includes the active `model_version`.

---

## Collect logs (evidence)

```bash
docker logs runner-runner-1 --tail 200
```

From your laptop (if SSH works):

```bash
ssh <user>@<host> "docker logs --tail 400 runner-runner-1" > runner_logs.txt
```

---

## Full reset (pilot or new `experiment.yaml`)

Use when covariate dimensionality or model type changes and the saved model/normalizer no longer matches the config. **Coordinate with your advisor** before wiping production data.

### Is there a reset API?

**No.** The runner exposes assignment, outcomes, training, health, schema, and metrics — see [API Reference](api-reference.md). There is no `POST /reset`, `DELETE /participants`, or similar. That is intentional: a single HTTP call that wipes experiment data would be dangerous on a public host.

All reset work is **operator-side** (stop containers, remove volumes, restart).

### When you need a reset vs a config swap only

| Situation | Usually enough |
|-----------|----------------|
| Same covariate keys; only YAML metadata / model hyperparameters changed | [Swap YAML](#swap-the-live-experimentyaml) + restart |
| Covariate set changed (e.g. removed `profile_label`, added five survey fields) and `/assign` returns **500** after swap | Full reset **or** advisor-approved storage migration |
| Covariate set changed but `/assign` already returns **200** after swap (pilot redeploy) | **No reset required** — document and continue |

### What persists (Docker Compose default)

| Volume (example names) | Contents |
|------------------------|----------|
| `<project>_model_storage` | Serialized models + normalizer state (`STORAGE_PATH`) |
| `<project>_doltdata` | Participant rows, checkpoints, outcomes (DoltgreSQL) |

On a host where `docker compose` runs from `runner/` with project name **`runner`**, volumes are often:

- `runner_model_storage`
- `runner_doltdata`

Confirm with:

```bash
cd /root/designate/runner   # or your REMOTE_COMPOSE_DIR
docker compose ls
docker volume ls | grep runner
```

### Pilot reset procedure (destructive)

1. **Backup** (optional but recommended):

   ```bash
   docker compose exec doltgresql pg_dump -U postgres designate > designate_backup.sql
   docker compose cp runner:/data/model_storage ./model_storage_backup
   ```

2. Stop and remove volumes:

   ```bash
   cd /root/designate/runner
   docker compose down -v
   ```

   `-v` deletes the named volumes listed in `docker-compose.yml`.

3. Ensure `config/experiment.yaml` is the approved file, then start fresh:

   ```bash
   docker compose up -d --build
   docker logs runner-runner-1 --tail 40
   ```

4. Run the [smoke test](#4-smoke-test-no-legacy-covariates) and a Qualtrics **Preview**.

**From your laptop** (same as deploy script):

```bash
cd qualtrics-pilot
RESET_VOLUMES=1 bash scripts/deploy_experiment_to_hetzner.sh
```

Only use `RESET_VOLUMES=1` with advisor sign-off. It runs `docker compose down -v` on the server before bringing the stack back up.

After reset, assignment seeds from a new model compatible with the current config.

---

## Troubleshooting quick reference

| Symptom | Likely cause | What to do |
|---------|----------------|------------|
| `POST /assign` **500**, works with old shim field | Server YAML still requires legacy covariates | [Swap YAML](#swap-the-live-experimentyaml), restart |
| **500** after YAML change, logs mention model/normalizer | Stale `model_storage` | [Full reset](#full-reset-pilot-or-new-experimentyaml) with advisor OK |
| **200** but wrong treatments | Old model still loaded | Check `/health` `model_version`; consider reset |
| Qualtrics assign OK, outcome missing | Wrong URL (`/assign` vs `/submit-response`) | Fix Web Service URL; expect **204** on submit-response |
| Outcome Embedded Data shows placeholders | Pipes from Likert blocks not set before submit Web Service | Add **Set Embedded Data** for `purchase_intent` / etc. before `POST /submit-response` |
| Web Service “Test” fails but Preview works | Empty pipes in test mode | Use full **Survey Preview** + `docker logs` |

---

## Related docs

- [Deployment Guide](deployment.md) — provisioning and volumes
- [Environment variables](../configure/environment-variables.md) — `DESIGNATE_CONFIG`, `STORAGE_PATH`, `DATABASE_URL`
- Qualtrics pilot repo: `docs/DEPLOY_RUNNER_EXPERIMENT.md`, `docs/PROFILE_LABEL_RESOLUTION_WORKFLOW.md`
