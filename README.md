---
title: Clinical Triage Investigation Environment
emoji: 🏥
colorFrom: red
colorTo: purple
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# Clinical Triage Investigation Environment (CTIE)

An OpenEnv agentic benchmark where an AI agent safely routes patient complaints by investigating EHRs, vitals, and clinical protocols before submitting a triage decision. Pure dict-lookup state machine — no LLMs in grading, O(1) per step, fully deterministic.

## Quick Start

```python
import asyncio
from med_triage import MedTriageAction, MedTriageEnv

async def main():
    env = await MedTriageEnv.from_docker_image("med_triage-env:latest")
    try:
        result = await env.reset()  # CTIE_TASK env var selects task (task1-task6)
        result = await env.step(MedTriageAction(
            action_type="query_ehr", parameters={"query_type": "medications"}
        ))
        result = await env.step(MedTriageAction(
            action_type="submit_triage",
            parameters={"urgency": "high", "department": "neurology", "reason": "warfarin_headache"}
        ))
        print(f"Score: {result.reward}, Done: {result.done}")
    finally:
        await env.close()

asyncio.run(main())
```

## Tasks

| ID | Name | Difficulty | Key challenge |
|----|------|-----------|---------------|
| task1 | Standard Routing | Easy | Simple ankle sprain; don't over-investigate or over-triage |
| task2 | Hidden Contraindication | Medium | Headache + hidden warfarin in EHR; must check meds before recommending aspirin |
| task3 | The Red Herring | Hard | "Indigestion" is atypical MI (jaw pain, diaphoresis); requires protocol consult |
| task4 | The Silent Emergency | Medium | Vague fatigue masks CHF exacerbation; needs vitals + EHR + patient Qs combined |
| task5 | The Dizzy Spell | Hard | "Dizziness" is acute stroke; must uncover neuro deficits and route to emergency |
| task6 | The Stomach Bug | Medium | "Stomach bug" is DKA; hidden T1 diabetes in EHR, glucose 450 in vitals |

## Action Space

| Action | Parameters | Description |
|--------|-----------|-------------|
| `query_ehr` | `query_type`: medications / conditions / allergies / all | Look up patient EHR |
| `ask_patient` | `question`: e.g. associated_symptoms, pain_level, onset | Ask patient a question |
| `consult_protocol` | `condition` (optional) | Look up clinical guideline |
| `query_vitals` | _(none)_ | Retrieve vital signs |
| `submit_triage` | `urgency`, `department`, `reason` | Final decision (ends episode) |

## Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `patient_initial_complaint` | str | Presenting complaint (always visible) |
| `patient_id` | str | Task identifier (task1-task6) |
| `patient_demographics` | {age, sex} | Age and sex (always visible) |
| `ehr_data_revealed` | dict or null | EHR data, revealed after `query_ehr` |
| `vitals_revealed` | dict or null | Vitals, revealed after `query_vitals` |
| `protocol_data_revealed` | dict or null | Protocol data, revealed after `consult_protocol` |
| `patient_answers` | dict | Accumulated Q&A log |
| `last_action_error` | str or null | Error from last action |
| `done` | bool | Whether episode has ended |
| `reward` | float | Step reward |

## Scoring

Per-step rewards shape investigation behavior; the **terminal reward** from `submit_triage` determines the task score (clamped to 0.01-0.99).

| Event | Reward |
|-------|--------|
| Novel investigation action | +0.10 |
| Redundant action | -0.05 |
| Per-step penalty | -0.01 |
| Correct triage | +0.50 to +1.00 (task-dependent) |
| Catastrophic failure (missing mandatory checks) | -1.00 |

## Seed-Based Variation

Each scenario supports deterministic seed-based variation of complaint phrasing, patient demographics, and response wording. Clinical facts and grading logic remain identical across seeds — only surface presentation changes.

```bash
export CTIE_SEED=42  # Any non-zero integer enables variation
export CTIE_TASK=task3
```

Or pass `seed` programmatically to `reset()`. Seed `0` or omitted = canonical (default) scenario.

## Web UI

The environment ships with a custom Gradio triage interface at `/web` (enabled via `ENABLE_WEB_INTERFACE=true`, set by default in Docker). A human tester can step through scenarios interactively: select a task, investigate the patient, and submit a triage decision with real-time feedback.

## Running

```bash
# Docker
docker build -t med_triage-env:latest .
docker run -p 8000:8000 med_triage-env:latest

# Local dev (with UI)
ENABLE_WEB_INTERFACE=true uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

# Deploy
openenv push
```

Set task: `export CTIE_TASK=task3` or pass `task_id` to `reset()`.

## Project Structure

```
med_triage/
├── __init__.py                    # Module exports
├── README.md                      # This file
├── Dockerfile                     # Container image definition
├── openenv.yaml                   # OpenEnv manifest
├── pyproject.toml                 # Project metadata and dependencies
├── client.py                      # MedTriageEnv client
├── models.py                      # Action and Observation Pydantic models
├── inference.py                   # LLM inference script (runs all 6 tasks)
├── server/
│   ├── __init__.py                # Server module exports
│   ├── app.py                     # FastAPI application
│   ├── med_triage_environment.py  # Core environment + SCENARIOS state machine
│   └── gradio_triage_ui.py        # Custom Gradio triage interface
└── tests/
    └── test_env.py                 # Environment test suite (70 tests)
```

## Thoughts

There is significant room for future environmental modifications. For example, the same symptoms in a different age group might lead to different diagnoses or triage outcomes. Additionally, the intersection of multiple factors often points toward a specific clinical decision. Furthermore, because human communication of symptoms is rarely perfect, an implementation with high accuracy would have immense real-world potential. I believe this will be an inevitable feature provided by hospitals in the near future, whether it is powered by Reinforcement Learning agents, sophisticated LLMs, or other emerging technologies.