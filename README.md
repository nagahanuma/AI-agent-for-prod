# Antigravity - Autonomous Self-Healing DevOps Agent

A microservice that monitors a FastAPI application, automatically detects runtime errors,
patches the source code using Gemini/Groq LLMs, validates the fix with pytest, and sends
a post-mortem notification to Discord/Slack/Telegram - all without human intervention.

---

## Table of Contents

- [How It Works](#how-it-works)
- [Architecture](#architecture)
- [Project Structure](#project-structure)
- [Prerequisites](#prerequisites)
- [Local Setup](#local-setup)
- [API Reference](#api-reference)
- [Running the Full Test Suite](#running-the-full-test-suite)
- [Troubleshooting](#troubleshooting)
- [Production Notes](#production-notes)

---

## How It Works

When the portfolio backend throws an unhandled exception:

    Recruiter visits portfolio chatbot
             |
             v
      FastAPI backend (port 8000)
             |   [500 error occurs]
             v
      Global exception handler
             |   fire-and-forget POST  (non-blocking - user gets clean 500 response)
             v
      Antigravity Agent (port 8001)
             |
        +----+---------------------------------------------+
        |  1. OBSERVE  - reads the broken file             |
        |  2. ANALYZE  - Gemini/Groq generates a fix       |
        |  3. PATCH    - applies surgical change atomically |
        |  4. TEST     - runs pytest in isolated process    |
        |  5. NOTIFY   - Discord/Slack post-mortem          |
        +---------------------------------------------------+
             |
             v
      Portfolio is healthy again  (up to 3 auto-retries with auto-revert)

---

## Architecture

    kaggle_AIagent/                       portfolio-backend/
    -------------------------------       -------------------
    healing_agent/                        main.py  <-- monitored file
      config.py     <-- env vars              |
      llm_router.py <-- Gemini->Groq          |  on 500 error
      agent.py      <-- state machine         |  POSTs traceback payload
      notifier.py   <-- Discord/Slack         |
      server.py     <-- FastAPI :8001 <-------+
      tools/
        discovery.py  <-- reads file + AST scope detection
        patcher.py    <-- atomic string/AST patch + auto-backup + revert
        validator.py  <-- async subprocess pytest runner with timeout
    tests/
      test_phase1..5.py  (59 unit tests, all mocked - no real API calls)
    main.py              <-- uvicorn entry point: python main.py

---

## Project Structure

    kaggle_AIagent/
    |-- main.py                    <-- Run this to start the agent
    |-- requirements.txt           <-- All Python dependencies
    |-- .env                       <-- Your secrets (git-ignored)
    |-- .env.example               <-- Copy to .env and fill in keys
    |-- .gitignore
    |-- README.md
    |
    |-- healing_agent/
    |   |-- __init__.py
    |   |-- config.py              <-- Typed frozen Settings dataclass
    |   |-- llm_router.py          <-- Gemini primary / Groq fallback on 429
    |   |-- agent.py               <-- OBSERVE->ANALYZE->PATCH->TEST retry loop
    |   |-- notifier.py            <-- Discord / Slack / Telegram / Generic
    |   |-- server.py              <-- FastAPI app on port 8001
    |   |-- tools/
    |       |-- discovery.py       <-- Code context reader with AST scope
    |       |-- patcher.py         <-- Atomic patcher with backup + revert
    |       |-- validator.py       <-- Async subprocess pytest runner
    |
    |-- tests/
        |-- test_phase1.py         <-- Config + LLM router (5 tests)
        |-- test_phase2.py         <-- Discovery + Patcher (13 tests)
        |-- test_phase3.py         <-- Subprocess validator (14 tests)
        |-- test_phase4.py         <-- State machine (10 scenarios)
        |-- test_phase5.py         <-- Server + Notifier (17 scenarios)

---

## Prerequisites

| Requirement | Version | How to check       |
|-------------|---------|-------------------|
| Python      | 3.10+   | python --version  |
| pip         | latest  | pip --version     |

You also need FREE API keys from:

- Google AI Studio  https://aistudio.google.com/apikey   (Gemini - primary LLM)
- Groq Console      https://console.groq.com/keys        (Llama-3.3 - fallback LLM)

---

## Local Setup

### Step 1 - Get API Keys

1. Go to https://aistudio.google.com/apikey -> click Create API Key -> copy it
2. Go to https://console.groq.com/keys      -> click Create API Key -> copy it

WARNING: NEVER paste API keys into chat messages, GitHub commits, or any public
interface. Store them ONLY in .env files. Both files are already in .gitignore.

---

### Step 2 - Configure Environment Files

#### Healing Agent  (E:\2026\Projects_Home\kaggle_AIagent\.env)

```powershell
cd E:\2026\Projects_Home\kaggle_AIagent
copy .env.example .env
notepad .env
```

Fill in your two keys (paths are already pre-configured, leave them as-is):

```
GEMINI_API_KEY=your_new_gemini_key_here
GROQ_API_KEY=your_new_groq_key_here

# Pre-configured portfolio paths:
PORTFOLIO_PROJECT_ROOT=E:/2026/Projects_Home/portfolio_project/portfolio-backend
PORTFOLIO_MAIN_FILE=E:/2026/Projects_Home/portfolio_project/portfolio-backend/main.py
PORTFOLIO_TEST_PATHS=tests/test_smoke.py
AGENT_PORT=8001
```

#### Portfolio Backend  (E:\2026\Projects_Home\portfolio_project\portfolio-backend\.env)

```powershell
notepad E:\2026\Projects_Home\portfolio_project\portfolio-backend\.env
```

Fill in the same two keys:

```
GEMINI_API_KEY=your_new_gemini_key_here
GROQ_API_KEY=your_new_groq_key_here

# Pre-configured:
HEALING_AGENT_URL=http://localhost:8001/trigger-heal
PORTFOLIO_PROJECT_ROOT=E:/2026/Projects_Home/portfolio_project/portfolio-backend
```

---

### Step 3 - Install Dependencies

Open TWO PowerShell terminals and keep them open for the rest of the guide.

Terminal A - Portfolio Backend:

```powershell
cd E:\2026\Projects_Home\portfolio_project\portfolio-backend
.\venv\Scripts\Activate.ps1
pip install httpx>=0.27.0 pytest>=8.2 pytest-asyncio>=0.23
```

Terminal B - Healing Agent:

```powershell
cd E:\2026\Projects_Home\kaggle_AIagent
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

### Step 4 - Verify Smoke Tests Pass

Confirm the portfolio baseline is green BEFORE starting the servers.
This is what the agent compares against after applying a patch.

In Terminal A:

```powershell
cd E:\2026\Projects_Home\portfolio_project\portfolio-backend
pytest tests/test_smoke.py -v
```

Expected output:

```
PASSED tests/test_smoke.py::TestHealthEndpoint::test_health_returns_200
PASSED tests/test_smoke.py::TestHealthEndpoint::test_health_has_status_key
PASSED tests/test_smoke.py::TestChatInputValidation::test_empty_message_rejected
PASSED tests/test_smoke.py::TestChatInputValidation::test_missing_message_field_rejected
PASSED tests/test_smoke.py::TestChatInputValidation::test_valid_message_field_accepted
PASSED tests/test_smoke.py::TestAppStructure::test_app_has_title
PASSED tests/test_smoke.py::TestAppStructure::test_openapi_schema_loads

========== 7 passed in 0.XX s ==========
```

If any test fails, fix it before proceeding.

---

### Step 5 - Start Both Servers

Terminal A - Portfolio Backend on port 8000:

```powershell
cd E:\2026\Projects_Home\portfolio_project\portfolio-backend
.\venv\Scripts\Activate.ps1
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Ready when you see:
    INFO:     Uvicorn running on http://0.0.0.0:8000
    INFO:     Application startup complete.

Terminal B - Healing Agent on port 8001:

```powershell
cd E:\2026\Projects_Home\kaggle_AIagent
.\.venv\Scripts\Activate.ps1
python main.py
```

Ready when you see:
    INFO  healing_agent.server - Antigravity Self-Healing Agent running on port 8001
    INFO  healing_agent.server - Monitoring portfolio app at: http://localhost:8000

Verify both are healthy (3rd terminal or browser):

```powershell
curl http://localhost:8000/health
curl http://localhost:8001/health
```

---

### Step 6 - Trigger a Test Error

```powershell
curl http://localhost:8000/error-test
```

This endpoint deliberately runs 1/0 to trigger the full healing cycle.

Terminal A (portfolio) shows:
    ERROR:    ZeroDivisionError: division by zero
    INFO:     Healing agent notified - job_id: xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx

Terminal B (agent) immediately shows:
    INFO  Healing cycle started - file: main.py | error: ZeroDivisionError
    INFO  OBSERVE  - reading main.py
    INFO  ANALYZE  - calling LLM (attempt 1 of 3)
    INFO  Gemini responded in 1847 ms
    INFO  PATCH    - applying fix to main.py
    INFO  TEST     - running validation suite
    INFO  Tests pass on attempt 1 - healing successful.

---

### Step 7 - Watch the 5 States

| State | What happens |
|-------|-------------|
| OBSERVE | Reads broken file, detects enclosing function via AST |
| ANALYZE | Sends traceback + code context to Gemini or Groq |
| PATCH | Applies atomic fix, creates timestamped .bak backup |
| TEST | Runs pytest in an isolated subprocess with timeout |
| SUCCESS | All tests green - done! (or RETRY up to 3x, then REVERT) |

Automatic Groq fallback when Gemini quota exceeded:
    WARNING  Gemini fallback [ResourceExhausted] - switching to Groq.
    INFO     Groq responded in 823 ms

Auto-retry when first patch fails tests:
    WARNING  Tests still failing after attempt 1
    INFO     Patch reverted - re-reading file for attempt 2

---

### Step 8 - Check the Job Result

```powershell
# See all recent jobs
curl http://localhost:8001/jobs

# Get full details (copy the job_id from Terminal A logs)
curl http://localhost:8001/jobs/PASTE_JOB_ID_HERE
```

Successful job response:

```json
{
  "job_id":           "xxxxxxxx-xxxx-xxxx-xxxx-xxxxxxxxxxxx",
  "status":           "success",
  "file_path":        ".../portfolio-backend/main.py",
  "error_type":       "ZeroDivisionError",
  "attempts":         1,
  "duration_seconds": 6.42,
  "post_mortem":      "## Self-Healing Report - SUCCESS ..."
}
```

View interactive Swagger UI in your browser:
    Portfolio API:  http://localhost:8000/docs
    Agent API:      http://localhost:8001/docs

---

## API Reference

### Healing Agent Endpoints (Port 8001)

| Method | Endpoint | Description | Code |
|--------|----------|-------------|------|
| POST | /trigger-heal | Submit an error payload | 202 |
| GET | /jobs/{job_id} | Get job status and result | 200/404 |
| GET | /jobs | List recent jobs (?limit=N) | 200 |
| DELETE | /jobs/{job_id} | Remove a job record | 200/404 |
| GET | /health | Liveness probe | 200 |
| GET | /docs | Swagger UI | HTML |

### POST /trigger-heal - Request Body

| Field | Type | Required | Description |
|-------|------|----------|-------------|
| file_path | string | YES | Absolute path to the buggy source file |
| line_number | int >= 1 | YES | Line number from the traceback |
| traceback | string | YES | Full Python traceback string |
| project_root | string | YES | Project root (pytest runs here) |
| test_paths | list[str] | no | Specific tests (empty = full suite) |
| error_type | string | no | Short label e.g. ZeroDivisionError |

### Manual Trigger (PowerShell)

```powershell
curl -X POST http://localhost:8001/trigger-heal `
  -H "Content-Type: application/json" `
  -d '{"file_path": "E:/2026/Projects_Home/portfolio_project/portfolio-backend/main.py", "line_number": 388, "traceback": "ZeroDivisionError: division by zero", "project_root": "E:/2026/Projects_Home/portfolio_project/portfolio-backend", "test_paths": ["tests/test_smoke.py"], "error_type": "ZeroDivisionError"}'
```

### Job Status Lifecycle

    queued -> running -> success    patch applied, tests pass
                      -> failed     3 retries exhausted, no fix found
                      -> reverted   patch caused issues, automatically rolled back
                      -> error      unexpected internal crash

---

## Running the Full Test Suite

All 59 agent tests run WITHOUT any real API calls (fully mocked):

```powershell
cd E:\2026\Projects_Home\kaggle_AIagent
.\.venv\Scripts\Activate.ps1
pytest tests/ -v
```

Run by phase:

```powershell
pytest tests/test_phase1.py -v    # Phase 1: Config + LLM Router   (5 tests)
pytest tests/test_phase2.py -v    # Phase 2: Discovery + Patcher   (13 tests)
pytest tests/test_phase3.py -v    # Phase 3: Subprocess Validator  (14 tests)
pytest tests/test_phase4.py -v    # Phase 4: State Machine         (10 tests)
pytest tests/test_phase5.py -v    # Phase 5: Server + Notifier     (17 tests)
```

---

## Troubleshooting

| Problem | Fix |
|---------|-----|
| ConfigurationError: GEMINI_API_KEY missing | Fill in both keys in .env |
| ModuleNotFoundError: healing_agent | Run from kaggle_AIagent/ root directory |
| status: failed after 3 attempts | Check attempt_log in job response for LLM reasoning |
| Port 8000 or 8001 already in use | netstat -ano then findstr :8000, then taskkill /PID x /F |
| pytest exit code 5 (no tests) | Verify PORTFOLIO_PROJECT_ROOT uses forward slashes in .env |
| Gemini 429 quota error in logs | Agent auto-switches to Groq - no action needed |
| ConnectionRefusedError to port 8001 | Start python main.py in Terminal B first |
| Patch reverted with syntax_error | LLM wrote invalid Python - inspect attempt_log diff |
| curl not recognized in PowerShell | Use Invoke-RestMethod or install curl for Windows |

---

## Production Notes

### Remove the /error-test endpoint before deploying

The GET /error-test endpoint in portfolio-backend/main.py is FOR LOCAL TESTING ONLY.
Delete these lines before pushing to Render:

```python
# DELETE BEFORE DEPLOYING TO RENDER:
@app.get("/error-test")
async def error_test():
    result = 1 / 0
    return {"result": result}
```

### Enable token authentication

```
# Add to BOTH .env files:
AGENT_SECRET_TOKEN=use-a-long-random-string-here
```

Then include the header in all requests to the agent:
    X-Agent-Token: use-a-long-random-string-here

### Enable notifications

```
# Discord:
NOTIFICATION_WEBHOOK_URL=https://discord.com/api/webhooks/YOUR_ID/YOUR_TOKEN

# Slack:
NOTIFICATION_WEBHOOK_URL=https://hooks.slack.com/services/T00/B00/TOKEN

# Telegram:
NOTIFICATION_WEBHOOK_URL=https://api.telegram.org/bot<TOKEN>/sendMessage
```

### Full environment reset

```powershell
cd E:\2026\Projects_Home\kaggle_AIagent
Remove-Item -Recurse -Force .venv
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

Built with: FastAPI | Google Gemini | Groq Llama-3.3-70B | asyncio | pytest


-------------telegram set up-------
How to set up YOUR Telegram notification (3 steps)

Step 1 — Create a Telegram Bot (30 seconds)
Open Telegram → search @BotFather
Send: /newbot
Give it a name (e.g. AntigravityAgent)
BotFather replies with a token like:

7123456789:AAFxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx

Copy this — this is your BOT_TOKEN

Step 2 — Get your Chat ID
Send any message to your new bot in Telegram
Open this URL in your browser (paste your token):

https://api.telegram.org/bot<YOUR_BOT_TOKEN>/getUpdates

Look for "chat" → "id". It looks like:

"chat": {
    "id": 1234567890,
    "first_name": "YourName",
    "username": "YourBot"
  },

Copy that number — this is your CHAT_ID

Step 3 — Update healing_agent/.env

NOTIFICATION_TYPE=telegram
TELEGRAM_BOT_TOKEN=7123456789:AAFxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx
TELEGRAM_CHAT_ID=1234567890

That's it!
The agent will now send healing reports directly to your Telegram.

NOTIFICATION_WEBHOOK_URL=https://api.telegram.org/bot7123456789:AAFxxxxxx/sendMessage?chat_id=123456789



