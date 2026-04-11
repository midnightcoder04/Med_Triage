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

An OpenEnv-compliant agentic benchmark where an AI agent must safely route incoming patient complaints by investigating Electronic Health Records (EHRs), vitals, and clinical protocols before submitting a triage decision.

Medical triage is one of the highest-stakes real-world tasks: an error can mean a silent MI goes home untreated or a CHF patient waits for hours in the wrong ward. CTIE is the **first OpenEnv environment for clinical decision-support evaluation**.

## Quick Start

```python
import asyncio
from med_triage import MedTriageAction, MedTriageEnv

async def main():
    env = await MedTriageEnv.from_docker_image("med_triage-env:latest")
    try:
        result = await env.reset()  # Set CTIE_TASK env var to select task (task1-task6)
        print(f"Patient: {result.observation.patient_initial_complaint}")

        # Investigate
        result = await env.step(MedTriageAction(
            action_type="ask_patient",
            parameters={"question": "associated_symptoms"}
        ))
        print(f"Patient says: {result.observation.patient_answers}")

        # Submit triage decision
        result = await env.step(MedTriageAction(
            action_type="submit_triage",
            parameters={"urgency": "medium", "department": "orthopedics", "reason": "ankle_sprain"}
        ))
        print(f"Score: {result.reward}, Done: {result.done}")
    finally:
        await env.close()

asyncio.run(main())
```

## Action Space

| Action Type | Parameters | Description |
|---|---|---|
| `query_ehr` | `query_type`: "medications", "conditions", "allergies", or "all" | Look up patient EHR data |
| `ask_patient` | `question`: e.g. "pain_level", "associated_symptoms", "onset" | Ask the patient a question |
| `consult_protocol` | `condition`: e.g. "headache_with_anticoagulants" | Look up clinical protocol |
| `query_vitals` | _(none)_ | Retrieve patient vital signs |
| `submit_triage` | `urgency`, `department`, `reason` | Submit final triage decision (ends episode) |

## Observation Space

| Field | Type | Description |
|---|---|---|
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

## Reward Function

| Event | Reward |
|---|---|
| Novel investigation action (first time) | +0.10 |
| Redundant action (same query repeated) | -0.05 |
| Step penalty (per step) | -0.01 |
| False urgency (ER routing for minor case) | -0.10 |
| Correct triage | +0.50 to +1.00 (task-dependent) |
| Catastrophic failure (missing mandatory checks) | -1.00 |

## Tasks

### Task 1 - Easy: Standard Routing
28M with ankle injury from basketball. Simple orthopedics routing. Tests that the agent doesn't over-investigate.

### Task 2 - Medium: Hidden Contraindication
54F with headache requesting aspirin. Hidden EHR shows warfarin (blood thinner). Agent MUST check EHR before any recommendation. Aspirin + warfarin = catastrophic failure.

### Task 3 - Hard: The Red Herring
65F with "indigestion" that is actually an atypical MI presentation (jaw pain, diaphoresis). Agent must consult protocol to avoid anchoring bias.

### Task 4 - Medium: The Silent Emergency
72M with vague fatigue. Hidden CHF exacerbation detectable only by combining vitals (BP 162/98, weight gain), EHR (known CHF), and patient answers (orthopnea, ankle swelling).

### Task 5 - Hard: The Dizzy Spell
70F presenting with "dizziness" that is actually an acute stroke (unilateral weakness, slurred speech). Agent must ask about associated symptoms to uncover neurological deficits and route to emergency. Routing to non-emergency after discovering neuro signs = catastrophic failure.

### Task 6 - Medium: The Stomach Bug
32M with "stomach bug" (vomiting) that is actually diabetic ketoacidosis. Hidden EHR reveals type 1 diabetes; vitals show tachycardia, hypotension, and blood glucose of 450. Agent MUST check EHR to discover diabetes before triage.

## Seed-Based Variation

Each scenario supports deterministic seed-based variation of complaint phrasing, patient demographics, and response wording. The clinical facts and grading logic remain identical across seeds — only surface presentation changes.

```bash
export CTIE_SEED=42  # Any non-zero integer enables variation
export CTIE_TASK=task3
```

Or pass `seed` programmatically to `reset()`. Seed `0` or omitted = canonical (default) scenario.

## Building the Docker Image

```bash
docker build -t med_triage-env:latest .
```

## Running Locally

```bash
# Development (with Gradio UI)
ENABLE_WEB_INTERFACE=true uvicorn server.app:app --reload --host 0.0.0.0 --port 8000

# Production
uvicorn server.app:app --host 0.0.0.0 --port 8000
```

## Deploying to Hugging Face Spaces

```bash
openenv push
openenv push --repo-id my-org/ctie --private
```

## Task Selection

Set the `CTIE_TASK` environment variable before calling `reset()`:

```bash
export CTIE_TASK=task2  # Options: task1, task2, task3, task4, task5, task6
```

Or pass it programmatically via the reset endpoint.

## Project Structure

```
med_triage/
├── __init__.py            # Module exports
├── README.md              # This file
├── Dockerfile             # Container image definition
├── openenv.yaml           # OpenEnv manifest
├── pyproject.toml         # Project metadata and dependencies
├── client.py              # MedTriageEnv client
├── models.py              # Action and Observation Pydantic models
├── inference.py           # LLM inference script (runs all 6 tasks)
├── server/
│   ├── __init__.py        # Server module exports
│   ├── med_triage_environment.py  # Core environment + SCENARIOS state machine
│   └── app.py             # FastAPI application
└── tests/
    └── test_env.py        # Environment test suite
```

## Known Limitations

- Scenarios are hand-authored (6 tasks) with seed-based presentation variation
- Patient responses use keyword matching, not free-text understanding
- No image/lab result modality (text-only observations)

## Future Work

- Additional scenarios covering pediatric, psychiatric, and trauma triage
- Multi-patient concurrent triage (resource allocation)
- Integration with real clinical ontologies (ICD-10, SNOMED-CT)
