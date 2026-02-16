# Full Test Guide for FastAPI + MinMaxScaler Backend

This guide walks you through testing the FastAPI backend with MinMaxScaler logic using Docker and PostgreSQL.

---

## Prerequisites

- Docker is running
- If using a Docker-created PostgreSQL database, make sure the container is running and the tables are set up correctly as described in `database/README.md`.
- If using a database created another way (e.g., PostgreSQL installed locally on Ubuntu, or hosted online on services like Heroku), make sure:
  - The database is accepting external connections from your machine
  - You have created the required tables
  - You have the correct connection URL in your `.env` file
- `.env` file should contain something like:
  ```env
  DATABASE_URL=postgresql://postgres:mypass@host.docker.internal:5432/postgres
  ```

---

## Step 0: Clear Previous Test Data

In the database console, run this to clear previous rows:

```cmd
DELETE FROM participants;
```

---

## Step 1: Build and Run FastAPI Server

From the **server folder**:

### Build Docker Image

```cmd
docker build -t fastapi-exp-backend .
```

### Run Docker Container (Windows CMD style)

```cmd
docker run --name fastapi-test ^
 -p 8000:8000 ^
 --env-file .env ^
 fastapi-exp-backend
```

Note: `^` is the line break for Windows CMD. Use `\` for MacOS/Linux or `` ` `` for PowerShell.

---

## Step 2: Submit Covariates in another terminal (Only `age`)

Send 3 participants:

```cmd
curl -X POST http://localhost:8000/submit-covariates ^
 -H "Content-Type: application/json" ^
 -d "{\"participant_id\": \"p1\", \"age\": \"20\"}"
```

```cmd
curl -X POST http://localhost:8000/submit-covariates ^
 -H "Content-Type: application/json" ^
 -d "{\"participant_id\": \"p2\", \"age\": \"30\"}"
```

```cmd
curl -X POST http://localhost:8000/submit-covariates ^
 -H "Content-Type: application/json" ^
 -d "{\"participant_id\": \"p3\", \"age\": \"25\"}"
```

---

## Step 3: Manually Simulate Inference (for Testing)

Log into your database container or use `psql`:

```sql
UPDATE participants
SET treatment = 'A',
    assignment_probs = '{"A": 0.7, "B": 0.3}',
    model_version = 'v1'
WHERE participant_id = 'p2';
```

---

## Step 4: Get Treatment via API

```cmd
curl "http://localhost:8000/get-treatment?participant_id=p1"
```

```cmd
curl "http://localhost:8000/get-treatment?participant_id=p2"
```

```cmd
curl "http://localhost:8000/get-treatment?participant_id=p3"
```

### Expected Output:

- `p1` and `p3` → `{"treatment": "Not Found"}`
- `p2` → `{"treatment": "A"}`

---

## Step 5: Submit Final Response for `p2`

```cmd
curl -X POST http://localhost:8000/submit-response ^
 -H "Content-Type: application/json" ^
 -d "{\"participant_id\": \"p2\", \"treatment\": \"A\", \"response\": \"Looks good\"}"
```

---

## Step 6: (Optional) View All Participant Records

Run this SQL query:

```sql
SELECT participant_id, age, treatment, assignment_probs, response, response_time
FROM (
  SELECT 
    participant_id,
    (raw_data::json->>'age') AS age,
    treatment,
    assignment_probs,
    response,
    response_time
  FROM participants
) AS derived
ORDER BY participant_id;
```

---