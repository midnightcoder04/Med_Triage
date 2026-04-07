# Med Triage — Project Summary

## Overview

**Med Triage** is an OpenEnv-compatible reinforcement learning environment built on top of Meta's [OpenEnv](https://github.com/meta-pytorch/OpenEnv) framework. It implements a simple echo server environment: agents send messages, the server echoes them back with metadata and a reward signal. The primary purpose is to serve as a testbed for the OpenEnv infrastructure (HTTP server, WebSocket sessions, Docker packaging, Hugging Face deployment) rather than solving a real medical triage problem.

- **Package name:** `openenv-med_triage` (v0.1.0)
- **License:** BSD (Meta Platforms, Inc.)
- **Python:** ≥ 3.10
- **Deployment target:** Docker / Hugging Face Spaces (via `openenv push`)

---

## Repository Structure

```
Med_Triage/
├── __init__.py                      # Package exports: MedTriageAction, MedTriageObservation, MedTriageEnv
├── client.py                        # MedTriageEnv — WebSocket-based client
├── models.py                        # Pydantic models for Action and Observation
├── openenv.yaml                     # OpenEnv manifest (name, runtime, port)
├── pyproject.toml                   # Project metadata and dependencies
├── uv.lock                          # Locked dependency tree
├── Dockerfile                       # Multi-stage Docker build
├── README.md                        # Usage documentation
└── server/
    ├── __init__.py                  # Exports MedTriageEnvironment
    ├── app.py                       # FastAPI application entry point
    ├── med_triage_environment.py    # Core environment logic
    └── requirements.txt             # Server-only pip requirements
```

---

## Core Components

### 1. Data Models ([models.py](models.py))

Built on `openenv.core.env_server.types` (Action/Observation base classes from OpenEnv):

| Class | Fields | Description |
|---|---|---|
| `MedTriageAction` | `message: str` | Input to the environment — a string to echo |
| `MedTriageObservation` | `echoed_message: str`, `message_length: int` | Output from the environment — the echoed string and its length |

Both inherit from OpenEnv's Pydantic-based `Action`/`Observation` base classes, which also include `done: bool`, `reward: float`, and `metadata: dict`.

### 2. Environment Logic ([server/med_triage_environment.py](server/med_triage_environment.py))

`MedTriageEnvironment` implements OpenEnv's `Environment` interface:

- **`reset()`** — Generates a new UUID episode ID, resets step count, returns a ready message.
- **`step(action)`** — Echoes the action message back, computes reward as `len(message) × 0.1`, increments step count.
- **`state`** — Property returning the current `State` (episode_id + step_count).
- **`SUPPORTS_CONCURRENT_SESSIONS = True`** — Signals to the server that multiple WebSocket clients can each get their own isolated environment instance.

**Reward function:** `reward = message_length × 0.1`
- `"Hi"` → 0.2
- `"Hello, World!"` → 1.3
- `""` → 0.0

Episode never terminates (`done` is always `False`).

### 3. FastAPI Server ([server/app.py](server/app.py))

Uses OpenEnv's `create_app()` factory to expose the environment over HTTP and WebSocket:

```python
app = create_app(
    MedTriageEnvironment,
    MedTriageAction,
    MedTriageObservation,
    env_name="med_triage",
    max_concurrent_envs=1,
)
```

**Endpoints (provided by OpenEnv's `http_server`):**

| Endpoint | Method | Description |
|---|---|---|
| `/reset` | POST | Reset the environment, returns initial observation |
| `/step` | POST | Execute an action, returns observation + reward |
| `/state` | GET | Get current episode ID and step count |
| `/schema` | GET | OpenAPI-compatible action/observation schemas |
| `/ws` | WebSocket | Persistent session endpoint (lower latency) |
| `/health` | GET | Health check |
| `/web` | GET | Web UI for interactive exploration |
| `/docs` | GET | Swagger/OpenAPI documentation |

`max_concurrent_envs=1` by default — increase to allow parallel WebSocket sessions (each gets its own `MedTriageEnvironment` instance).

**Running the server:**
```bash
uvicorn server.app:app --reload          # development
uv run --project . server                # via pyproject entry point
python -m med_triage.server.app          # direct execution
```

### 4. Client ([client.py](client.py))

`MedTriageEnv` extends OpenEnv's `EnvClient[MedTriageAction, MedTriageObservation, State]`:

- Maintains a **persistent WebSocket connection** for low-latency multi-step interactions.
- `_step_payload(action)` — Serializes `MedTriageAction` to JSON dict.
- `_parse_result(payload)` — Deserializes server JSON into `StepResult[MedTriageObservation]`.
- `_parse_state(payload)` — Deserializes state JSON into `State`.
- Supports context manager (`with MedTriageEnv(...) as env`) for automatic connection management.
- `MedTriageEnv.from_docker_image("med_triage-env:latest")` — Starts a Docker container, waits for readiness, and connects automatically.

---

## Dependencies

### Runtime (pyproject.toml)
- `openenv-core[core] >= 0.2.2` — Core OpenEnv framework (FastAPI server + client types)

### Server only (server/requirements.txt)
- `openenv[core] >= 0.2.0`
- `fastapi >= 0.115.0`
- `uvicorn >= 0.24.0`

### Dev
- `pytest >= 8.0.0`
- `pytest-cov >= 4.0.0`

---

## Docker & Deployment

### Build
```bash
docker build -t med_triage-env:latest -f Dockerfile .
```

**Dockerfile details:**
- Multi-stage build: builder stage installs dependencies via `uv sync`, runtime stage copies `.venv` and app code.
- Base image: `ghcr.io/meta-pytorch/openenv-base:latest` (parameterizable via `ARG BASE_IMAGE`).
- Supports both in-repo (vendored OpenEnv) and standalone (PyPI) build modes via `ARG BUILD_MODE`.
- Runs: `uvicorn server.app:app --host 0.0.0.0 --port 8000`
- Exposes port `8000`, health check at `/health`.
- `ENABLE_WEB_INTERFACE=true` enables the `/web` UI.

### Deploy to Hugging Face Spaces
```bash
openenv push                          # push to username/med_triage
openenv push --repo-id my-org/my-env  # custom repo
openenv push --private                # private space
```

Deployed space exposes: `/web` (UI), `/docs` (Swagger), `/health`, `/ws` (WebSocket).

---

## OpenEnv Manifest ([openenv.yaml](openenv.yaml))

```yaml
spec_version: 1
name: med_triage
type: space
runtime: fastapi
app: server.app:app
port: 8000
```

---

## Key Design Patterns

1. **OpenEnv framework adherence** — All classes extend OpenEnv base types (`Environment`, `EnvClient`, `Action`, `Observation`), making this a drop-in example for the framework.
2. **WebSocket-first client** — The client uses persistent WebSocket connections rather than per-request HTTP, reducing latency for multi-step episodes.
3. **Concurrent session support** — `SUPPORTS_CONCURRENT_SESSIONS = True` + factory mode in `create_app` allows `max_concurrent_envs` simultaneous independent clients.
4. **Docker-native packaging** — First-class Docker support with `from_docker_image()` for automatic container lifecycle management in client code.
5. **Minimal state** — Environment holds only episode UUID and step count; all episode logic is stateless beyond that.
